"""Deterministic multi-language AST + NetworkX dependency Knowledge Graph.

Uses Python's built-in `ast` module for `.py` files and Tree-sitter for
JavaScript/TypeScript (`.js`, `.jsx`, `.ts`, `.tsx`) via `LanguageAnalyzer`
plugins—with zero LLM calls. Handles literal `importlib.import_module`,
`__import__`, `getattr`, and HTTP route string literals, while emitting manual
review warnings for dynamic expressions and unreadable/invalid files.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
import posixpath
import re
from pathlib import Path

import networkx as nx

from patchpilot.models import DEFAULT_EXCLUDE_DIRS, ImpactReport
from patchpilot.protocols import LanguageAnalyzer, ParsedFileFacts

logger = logging.getLogger(__name__)

_HTTP_METHOD_PREFIXES = ("GET ", "POST ", "PUT ", "DELETE ", "PATCH ", "HEAD ", "OPTIONS ")


def _is_excluded(rel_path: Path, exclude_set: set[str]) -> bool:
    """Return True if any directory segment of `rel_path` is excluded."""
    return any(part in exclude_set for part in rel_path.parts[:-1])


def is_test_file(rel_path: str) -> bool:
    """Return True if a relative path represents a Python or JS/TS test file."""
    path = Path(rel_path)
    name = path.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    if any(
        name.endswith(suffix)
        for suffix in (
            ".test.js",
            ".spec.js",
            ".test.jsx",
            ".spec.jsx",
            ".test.ts",
            ".spec.ts",
            ".test.tsx",
            ".spec.tsx",
        )
    ):
        return True
    return any(part in {"tests", "test", "__tests__"} for part in path.parts[:-1])


def _module_candidates(rel_path: Path) -> list[str]:
    """Generate possible import target keys for a Python or JS/TS file."""
    rel_posix = rel_path.as_posix()
    without_suffix = rel_path.with_suffix("")
    candidates = [rel_posix, without_suffix.as_posix()]

    parts = list(without_suffix.parts)
    if parts:
        py_parts = parts[:-1] if parts[-1] == "__init__" else parts
        if py_parts:
            candidates.append(".".join(py_parts))
            if py_parts[0] == "src" and len(py_parts) > 1:
                candidates.append(".".join(py_parts[1:]))

        # Support JS/TS barrel imports (`./utils` -> `utils/index.ts`).
        if parts[-1] == "index" and len(parts) > 1:
            candidates.append("/".join(parts[:-1]))

    return list(dict.fromkeys(candidates))


def _build_module_index(source_files: list[Path]) -> dict[str, str]:
    """Map module/path lookup keys to normalized relative file paths."""
    index: dict[str, str] = {}
    for rel_path in source_files:
        rel_posix = rel_path.as_posix()
        for key in _module_candidates(rel_path):
            index.setdefault(key, rel_posix)
    return index


def _resolve_relative_python_module(
    current_rel_path: Path, module: str | None, level: int
) -> str | None:
    """Resolve a Python relative import (`level > 0`) into a dotted module name."""
    package_parts = list(current_rel_path.parent.parts)
    if package_parts and package_parts[0] == "src":
        package_parts = package_parts[1:]

    steps_up = level - 1
    if steps_up > len(package_parts):
        return module
    base_parts = package_parts[: len(package_parts) - steps_up]
    if module:
        return ".".join([*base_parts, module]) if base_parts else module
    return ".".join(base_parts) if base_parts else None


def _resolve_relative_js_import(current_rel_path: Path, specifier: str) -> str:
    """Resolve a JS/TS relative import (`./foo`, `../bar`) to a repo-relative key."""
    if not specifier.startswith("."):
        return specifier
    base_dir = current_rel_path.parent.as_posix()
    joined = specifier if base_dir in {"", "."} else f"{base_dir}/{specifier}"
    return posixpath.normpath(joined)


def _extract_python_attr_chain(node: ast.AST) -> list[str]:
    """Extract dotted attribute names from a Python AST expression."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        prefix = _extract_python_attr_chain(node.value)
        return [*prefix, node.attr] if prefix else [node.attr]
    return []


class _PythonModuleVisitor(ast.NodeVisitor):
    """Collects Python imports, aliases, calls, dynamic imports/getattr, and route strings."""

    def __init__(self, rel_path: Path) -> None:
        self.rel_path = rel_path
        self.symbol_aliases: dict[str, str] = {}
        self.facts = ParsedFileFacts(rel_path=rel_path.as_posix())

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.facts.imported_targets.add(alias.name)
            local_name = alias.asname or alias.name.split(".")[0]
            self.symbol_aliases[local_name] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved_mod = (
            _resolve_relative_python_module(self.rel_path, node.module, node.level)
            if node.level > 0
            else node.module
        )
        if resolved_mod:
            self.facts.imported_targets.add(resolved_mod)
        for alias in node.names:
            if alias.name == "*":
                continue
            if resolved_mod:
                self.facts.imported_targets.add(f"{resolved_mod}.{alias.name}")
            local_name = alias.asname or alias.name
            original_name = alias.name
            if resolved_mod == "importlib" and alias.name == "import_module":
                original_name = "importlib.import_module"
            elif resolved_mod == "builtins" and alias.name in {"getattr", "__import__"}:
                original_name = alias.name
            self.symbol_aliases[local_name] = original_name
        self.generic_visit(node)

    def _resolved_call_names(self, func: ast.AST) -> set[str]:
        """Return direct and imported-alias names for a called function."""
        names: set[str] = set()
        if isinstance(func, ast.Name):
            names.add(func.id)
            if func.id in self.symbol_aliases:
                names.add(self.symbol_aliases[func.id])
        elif isinstance(func, ast.Attribute):
            chain = _extract_python_attr_chain(func)
            if chain:
                names.add(".".join(chain))
                names.add(chain[-1])
                original_root = self.symbol_aliases.get(chain[0])
                if original_root:
                    names.add(".".join([original_root, *chain[1:]]))
        return names

    def _warn_dynamic_target(self, kind: str, node: ast.Call, argument: ast.AST | None) -> None:
        """Report unresolved dynamic import/reflection targets for manual review."""
        target_text = ast.unparse(argument) if argument is not None else "<missing argument>"
        self.facts.warnings.append(
            f"{self.facts.rel_path}:{node.lineno}: dynamic {kind} target "
            f"{target_text!r} cannot be resolved statically; review this usage manually."
        )

    def _record_dynamic_import(self, node: ast.Call) -> None:
        """Resolve a constant string import target as a dependency edge if local."""
        name_node = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg == "name"),
            None,
        )
        if not isinstance(name_node, ast.Constant) or not isinstance(name_node.value, str):
            self._warn_dynamic_target("import", node, name_node)
            return

        module_name = name_node.value
        if module_name.startswith("."):
            package_node = node.args[1] if len(node.args) > 1 else next(
                (kw.value for kw in node.keywords if kw.arg == "package"),
                None,
            )
            if not isinstance(package_node, ast.Constant) or not isinstance(
                package_node.value, str
            ):
                self._warn_dynamic_target("relative import", node, package_node)
                return
            try:
                module_name = importlib.util.resolve_name(module_name, package_node.value)
            except (ImportError, ValueError):
                self._warn_dynamic_target("relative import", node, name_node)
                return

        self.facts.imported_targets.add(module_name)
        self.facts.dynamic_import_reasons[module_name] = (
            f"Dynamically imports local module {module_name!r} at line {node.lineno} "
            "using a constant string target."
        )

    def visit_Call(self, node: ast.Call) -> None:
        line_calls = self.facts.calls_by_line.setdefault(node.lineno, set())
        if isinstance(node.func, ast.Name):
            raw_name = node.func.id
            line_calls.add(raw_name)
            aliased = self.symbol_aliases.get(raw_name)
            if aliased:
                line_calls.add(aliased)
        elif isinstance(node.func, ast.Attribute):
            line_calls.add(node.func.attr)
            chain = _extract_python_attr_chain(node.func)
            if chain:
                line_calls.add(".".join(chain))
                root_alias = self.symbol_aliases.get(chain[0])
                if root_alias:
                    line_calls.add(".".join([root_alias, *chain[1:]]))

        call_names = self._resolved_call_names(node.func)
        if "importlib.import_module" in call_names or "__import__" in call_names:
            self._record_dynamic_import(node)
        elif "getattr" in call_names:
            attribute_node = node.args[1] if len(node.args) > 1 else None
            if isinstance(attribute_node, ast.Constant) and isinstance(
                attribute_node.value, str
            ):
                line_calls.add(attribute_node.value)
                self.facts.call_reasons_by_line[node.lineno] = (
                    f"Resolves attribute {attribute_node.value!r} with getattr() "
                    f"at line {node.lineno}."
                )
            else:
                self._warn_dynamic_target("getattr attribute", node, attribute_node)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        # Also detect HTTP endpoint strings such as "/v1/charges" inside Python code.
        if isinstance(node.value, str) and node.value.startswith("/"):
            line_calls = self.facts.calls_by_line.setdefault(node.lineno, set())
            line_calls.add(node.value.strip())


class PythonAnalyzer:
    """`LanguageAnalyzer` for `.py` files powered by Python's built-in `ast`."""

    extensions: tuple[str, ...] = (".py",)

    def is_test_file(self, rel_path: str) -> bool:
        return is_test_file(rel_path)

    def parse_file(self, full_path: Path, rel_path: Path) -> ParsedFileFacts | None:
        try:
            source = full_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path.as_posix())
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            line = f":{exc.lineno}" if isinstance(exc, SyntaxError) and exc.lineno else ""
            warning = (
                f"{rel_path.as_posix()}{line}: skipped during AST scan because it could "
                f"not be read or parsed ({exc})."
            )
            logger.warning("%s", warning)
            return ParsedFileFacts(
                rel_path=rel_path.as_posix(),
                warnings=[warning],
                skipped=True,
            )
        visitor = _PythonModuleVisitor(rel_path)
        visitor.visit(tree)
        return visitor.facts


class JsTsAnalyzer:
    """`LanguageAnalyzer` for `.js`, `.jsx`, `.ts`, and `.tsx` using Tree-sitter."""

    extensions: tuple[str, ...] = (".js", ".jsx", ".ts", ".tsx")

    def __init__(self) -> None:
        self._parsers: dict[str, object] = {}

    def _get_parser(self, suffix: str):
        if suffix in self._parsers:
            return self._parsers[suffix]

        import tree_sitter
        import tree_sitter_javascript as tsjs
        import tree_sitter_typescript as tsts

        if suffix in {".js", ".jsx"}:
            lang = tree_sitter.Language(tsjs.language())
        elif suffix == ".tsx":
            lang = tree_sitter.Language(tsts.language_tsx())
        else:
            lang = tree_sitter.Language(tsts.language_typescript())

        parser = tree_sitter.Parser(lang)
        self._parsers[suffix] = parser
        return parser

    def is_test_file(self, rel_path: str) -> bool:
        return is_test_file(rel_path)

    @staticmethod
    def _node_text(node, source_bytes: bytes) -> str:
        return source_bytes[node.start_byte : node.end_byte].decode("utf-8", errors="replace")

    @staticmethod
    def _strip_quotes(raw: str) -> str:
        cleaned = raw.strip()
        if len(cleaned) >= 2 and cleaned[0] == cleaned[-1] and cleaned[0] in {"'", '"', "`"}:
            return cleaned[1:-1]
        return cleaned

    def _collect_js_imports(
        self,
        node,
        source_bytes: bytes,
        rel_path: Path,
        facts: ParsedFileFacts,
        aliases: dict[str, str],
    ) -> None:
        source_node = node.child_by_field_name("source")
        if source_node is not None:
            specifier = self._strip_quotes(self._node_text(source_node, source_bytes))
            facts.imported_targets.add(_resolve_relative_js_import(rel_path, specifier))

        stack = list(node.children)
        while stack:
            curr = stack.pop()
            if curr.type == "import_specifier":
                name_node = curr.child_by_field_name("name")
                alias_node = curr.child_by_field_name("alias")
                if name_node is not None and alias_node is not None:
                    aliases[self._node_text(alias_node, source_bytes)] = self._node_text(
                        name_node, source_bytes
                    )
            else:
                stack.extend(curr.children)

    def _extract_member_parts(self, node, source_bytes: bytes) -> list[str]:
        if node.type == "identifier":
            return [self._node_text(node, source_bytes)]
        if node.type == "member_expression":
            obj = node.child_by_field_name("object")
            prop = node.child_by_field_name("property")
            if obj is not None and prop is not None:
                prefix = self._extract_member_parts(obj, source_bytes)
                return [*prefix, self._node_text(prop, source_bytes)]
        return []

    def parse_file(self, full_path: Path, rel_path: Path) -> ParsedFileFacts | None:
        try:
            source_bytes = full_path.read_bytes()
            parser = self._get_parser(rel_path.suffix.lower())
            tree = parser.parse(source_bytes)
        except (OSError, ImportError, RuntimeError) as exc:
            warning = (
                f"{rel_path.as_posix()}: skipped during JS/TS Tree-sitter scan because it "
                f"could not be read or parsed ({exc})."
            )
            logger.warning("%s", warning)
            return ParsedFileFacts(
                rel_path=rel_path.as_posix(),
                warnings=[warning],
                skipped=True,
            )

        facts = ParsedFileFacts(rel_path=rel_path.as_posix())
        aliases: dict[str, str] = {}

        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            if node.type == "import_statement":
                self._collect_js_imports(node, source_bytes, rel_path, facts, aliases)
            elif node.type == "call_expression":
                lineno = node.start_point[0] + 1
                fn_node = node.child_by_field_name("function")
                if fn_node is not None:
                    if fn_node.type == "identifier":
                        fn_name = self._node_text(fn_node, source_bytes)
                        line_calls = facts.calls_by_line.setdefault(lineno, set())
                        line_calls.add(fn_name)
                        if fn_name in aliases:
                            line_calls.add(aliases[fn_name])

                        if fn_name in {"require", "import"}:
                            args_node = node.child_by_field_name("arguments")
                            if args_node is not None:
                                for arg in args_node.named_children:
                                    if arg.type == "string":
                                        spec = self._strip_quotes(
                                            self._node_text(arg, source_bytes)
                                        )
                                        facts.imported_targets.add(
                                            _resolve_relative_js_import(rel_path, spec)
                                        )
                                    elif arg.type != "comment":
                                        facts.warnings.append(
                                            f"{facts.rel_path}:{lineno}: dynamic import target "
                                            f"{self._node_text(arg, source_bytes)!r} cannot be "
                                            "resolved statically; review this usage manually."
                                        )
                    elif fn_node.type == "member_expression":
                        parts = self._extract_member_parts(fn_node, source_bytes)
                        if parts:
                            line_calls = facts.calls_by_line.setdefault(lineno, set())
                            line_calls.add(parts[-1])
                            line_calls.add(".".join(parts))
                            if parts[0] in aliases:
                                line_calls.add(".".join([aliases[parts[0]], *parts[1:]]))
            elif node.type == "string":
                literal = self._strip_quotes(self._node_text(node, source_bytes))
                if literal.startswith("/"):
                    lineno = node.start_point[0] + 1
                    facts.calls_by_line.setdefault(lineno, set()).add(literal)

            stack.extend(reversed(node.children))

        return facts


def default_analyzers() -> list[LanguageAnalyzer]:
    """Return built-in language analyzers for Python and JS/TS."""
    return [PythonAnalyzer(), JsTsAnalyzer()]


def _discover_source_files(
    root: Path,
    exclude_set: set[str],
    analyzer_map: dict[str, LanguageAnalyzer],
) -> list[Path]:
    """Return sorted relative Paths for all supported source files not in `exclude_set`."""
    discovered: list[Path] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        if path.suffix.lower() not in analyzer_map:
            continue
        rel_path = path.relative_to(root)
        if not _is_excluded(rel_path, exclude_set):
            discovered.append(rel_path)
    return discovered


def _parse_repo_files(
    root: Path,
    source_files: list[Path],
    analyzer_map: dict[str, LanguageAnalyzer],
    warnings: list[str] | None = None,
) -> dict[str, ParsedFileFacts]:
    """Parse each supported file via its registered `LanguageAnalyzer`."""
    analyses: dict[str, ParsedFileFacts] = {}
    for rel_path in source_files:
        analyzer = analyzer_map[rel_path.suffix.lower()]
        facts = analyzer.parse_file(root / rel_path, rel_path)
        if facts is None:
            continue
        if warnings is not None and facts.warnings:
            warnings.extend(facts.warnings)
        if facts.skipped:
            continue
        analyses[facts.rel_path] = facts
    return analyses


def _build_graph(
    analyses: dict[str, ParsedFileFacts],
    module_index: dict[str, str],
) -> nx.DiGraph:
    """Build a directed `caller -> callee` graph over repository files."""
    graph = nx.DiGraph()
    for rel_posix in analyses:
        graph.add_node(rel_posix)

    for caller_path, facts in analyses.items():
        for target_key in facts.imported_targets:
            callee_path = module_index.get(target_key)
            if callee_path and callee_path != caller_path and callee_path in analyses:
                reason = facts.dynamic_import_reasons.get(
                    target_key, f"Imports local module {target_key!r}."
                )
                graph.add_edge(caller_path, callee_path, reason=reason)
    return graph


def build_dependency_graph(
    repo_path: str,
    exclude_dirs: list[str] | None = None,
    analyzers: list[LanguageAnalyzer] | None = None,
) -> nx.DiGraph:
    """Build and return the repository's `caller -> callee` Knowledge Graph."""
    root = Path(repo_path).resolve()
    exclude_set = set(DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs)
    active_analyzers = analyzers or default_analyzers()
    analyzer_map = {
        ext.lower(): analyzer
        for analyzer in active_analyzers
        for ext in analyzer.extensions
    }
    source_files = _discover_source_files(root, exclude_set, analyzer_map)
    module_index = _build_module_index(source_files)
    analyses = _parse_repo_files(root, source_files, analyzer_map)
    return _build_graph(analyses, module_index)


def _expand_target_symbols(target_symbols: list[str]) -> set[str]:
    """Normalize target symbols, stripping call parentheses or HTTP method prefixes."""
    expanded: set[str] = set()
    for raw in target_symbols:
        cleaned = raw.strip()
        if not cleaned:
            continue
        expanded.add(cleaned)
        no_parens = re.sub(r"\([^)]*\)\s*$", "", cleaned).strip()
        if no_parens:
            expanded.add(no_parens)
        upper = cleaned.upper()
        for prefix in _HTTP_METHOD_PREFIXES:
            if upper.startswith(prefix):
                route = cleaned[len(prefix) :].strip()
                if route:
                    expanded.add(route)
    return expanded


def _match_target_lines(
    facts: ParsedFileFacts,
    normalized_targets: set[str],
) -> list[int]:
    """Return sorted 1-based line numbers where `facts` calls or hits a target symbol."""
    matched_lines: list[int] = []
    for lineno, calls in sorted(facts.calls_by_line.items()):
        leaf_calls = {c.split(".")[-1] if not c.startswith("/") else c for c in calls}
        if calls & normalized_targets or leaf_calls & normalized_targets:
            matched_lines.append(lineno)
    return matched_lines


def _build_reasons(
    analyses: dict[str, ParsedFileFacts],
    graph: nx.DiGraph,
    symbol_locations: dict[str, list[int]],
    normalized_targets: set[str],
    direct_set: set[str],
    downstream_set: set[str],
    test_set: set[str],
) -> dict[str, str]:
    """Build human-readable impact selection reasons for direct, downstream, and test files."""
    reasons: dict[str, str] = {}
    for path in sorted(symbol_locations):
        facts = analyses[path]
        target_lines = _match_target_lines(facts, normalized_targets)
        line_reasons: list[str] = []
        for lineno in target_lines:
            specific = facts.call_reasons_by_line.get(lineno)
            if specific:
                line_reasons.append(specific)
                continue
            calls = facts.calls_by_line.get(lineno, set())
            matched = sorted(
                call
                for call in calls
                if call in normalized_targets
                or (not call.startswith("/") and call.split(".")[-1] in normalized_targets)
            )
            line_reasons.append(
                f"Calls deprecated symbol(s) {', '.join(matched)} at line {lineno}."
            )
        reasons[path] = " ".join(line_reasons)

    def dependency_reason(path: str) -> str:
        reachable = [
            target
            for target in sorted(direct_set)
            if path in graph and target in graph and nx.has_path(graph, path, target)
        ]
        if not reachable:
            return "Connected to the migration impact graph."
        target = min(reachable, key=lambda item: len(nx.shortest_path(graph, path, item)))
        chain = nx.shortest_path(graph, path, target)
        edge_reasons = [
            graph[source][destination].get("reason", "Imports a local dependency.")
            for source, destination in zip(chain, chain[1:])
        ]
        return (
            f"Depends on direct file {target!r} via dependency path "
            f"{' -> '.join(chain)}. Evidence: {'; '.join(edge_reasons)}"
        )

    for path in sorted(downstream_set):
        reasons[path] = dependency_reason(path)
    for path in sorted(test_set):
        if path not in reasons:
            reasons[path] = dependency_reason(path)
    return dict(sorted(reasons.items()))


def analyze_impact(
    repo_path: str,
    target_symbols: list[str],
    exclude_dirs: list[str] | None = None,
    analyzers: list[LanguageAnalyzer] | None = None,
) -> ImpactReport:
    """Analyze repository ASTs to locate direct, downstream, and test blast radius.

    Supports Python (`.py`) and JavaScript/TypeScript (`.js`, `.jsx`, `.ts`, `.tsx`),
    literal `importlib.import_module`/`__import__`/`getattr`, and HTTP route string literals,
    while recording manual-review warnings for dynamic expressions and skipped files.
    """
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

    exclude_set = set(DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs)
    active_analyzers = analyzers or default_analyzers()
    analyzer_map = {
        ext.lower(): analyzer
        for analyzer in active_analyzers
        for ext in analyzer.extensions
    }

    source_files = _discover_source_files(root, exclude_set, analyzer_map)
    module_index = _build_module_index(source_files)
    warnings: list[str] = []
    analyses = _parse_repo_files(root, source_files, analyzer_map, warnings=warnings)
    graph = _build_graph(analyses, module_index)

    normalized_targets = _expand_target_symbols(target_symbols)
    symbol_locations: dict[str, list[int]] = {}

    if normalized_targets:
        for rel_posix, facts in analyses.items():
            lines = _match_target_lines(facts, normalized_targets)
            if lines:
                symbol_locations[rel_posix] = lines

    def _check_test(rel_posix: str) -> bool:
        ext = Path(rel_posix).suffix.lower()
        analyzer = analyzer_map.get(ext)
        return analyzer.is_test_file(rel_posix) if analyzer else is_test_file(rel_posix)

    direct_set = {path for path in symbol_locations if not _check_test(path)}
    direct_call_tests = {path for path in symbol_locations if _check_test(path)}

    dependent_nodes: set[str] = set()
    for target_file in direct_set:
        if target_file in graph:
            dependent_nodes.update(nx.ancestors(graph, target_file))

    downstream_set = {
        path
        for path in dependent_nodes
        if path not in direct_set and not _check_test(path)
    }
    test_set = direct_call_tests | {
        path for path in dependent_nodes if _check_test(path)
    }

    reasons = _build_reasons(
        analyses=analyses,
        graph=graph,
        symbol_locations=symbol_locations,
        normalized_targets=normalized_targets,
        direct_set=direct_set,
        downstream_set=downstream_set,
        test_set=test_set,
    )

    return ImpactReport(
        direct_files=sorted(direct_set),
        downstream_files=sorted(downstream_set),
        test_files=sorted(test_set),
        graph_edges=sorted((str(u), str(v)) for u, v in graph.edges()),
        symbol_locations=dict(sorted(symbol_locations.items())),
        warnings=warnings,
        reasons=reasons,
    )
