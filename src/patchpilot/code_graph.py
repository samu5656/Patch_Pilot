"""Deterministic AST + NetworkX dependency Knowledge Graph for PatchPilot.

This module uses Python's built-in `ast` parser and `networkx.DiGraph` (with zero
LLM calls) to map file imports and locate direct and downstream call sites.
"""

from __future__ import annotations

import ast
import importlib.util
import logging
from dataclasses import dataclass, field
from pathlib import Path

import networkx as nx

from patchpilot.models import DEFAULT_EXCLUDE_DIRS, ImpactReport

logger = logging.getLogger(__name__)


@dataclass
class _FileAnalysis:
    """Parsed AST facts for a single Python file."""

    rel_path: str
    imported_modules: set[str] = field(default_factory=set)
    # Maps local alias -> original imported symbol name (e.g. "cc" -> "charge_card").
    symbol_aliases: dict[str, str] = field(default_factory=dict)
    # Maps 1-based line number -> set of called symbol names on that line.
    calls_by_line: dict[int, set[str]] = field(default_factory=dict)
    call_reasons_by_line: dict[int, str] = field(default_factory=dict)
    dynamic_import_reasons: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)


def _is_excluded(rel_path: Path, exclude_set: set[str]) -> bool:
    """Return True if any directory segment of `rel_path` is excluded."""
    return any(part in exclude_set for part in rel_path.parts[:-1])


def is_test_file(rel_path: str) -> bool:
    """Return True if a relative path represents a Python test file."""
    path = Path(rel_path)
    name = path.name
    if name.startswith("test_") or name.endswith("_test.py"):
        return True
    return any(part in {"tests", "test"} for part in path.parts[:-1])


def _module_candidates(rel_path: Path) -> list[str]:
    """Generate possible Python import module names for a relative file path."""
    parts = list(rel_path.with_suffix("").parts)
    if not parts:
        return []
    if parts[-1] == "__init__":
        parts = parts[:-1]
    if not parts:
        return []

    candidates = [".".join(parts)]
    # Also support `src/`-layout packages imported without the leading `src.` prefix.
    if parts[0] == "src" and len(parts) > 1:
        candidates.append(".".join(parts[1:]))
    return candidates


def _build_module_index(py_files: list[Path]) -> dict[str, str]:
    """Map dotted module names to normalized relative file paths."""
    index: dict[str, str] = {}
    for rel_path in py_files:
        rel_posix = rel_path.as_posix()
        for mod_name in _module_candidates(rel_path):
            index.setdefault(mod_name, rel_posix)
    return index


def _resolve_relative_module(
    current_rel_path: Path, module: str | None, level: int
) -> str | None:
    """Resolve a relative import (level > 0) into an absolute dotted module name."""
    package_parts = list(current_rel_path.parent.parts)
    if package_parts and package_parts[0] == "src":
        package_parts = package_parts[1:]

    # `level == 1` means current package; `level == 2` goes up one parent, etc.
    steps_up = level - 1
    if steps_up > len(package_parts):
        return module
    base_parts = package_parts[: len(package_parts) - steps_up]
    if module:
        return ".".join([*base_parts, module]) if base_parts else module
    return ".".join(base_parts) if base_parts else None


def _extract_attr_chain(node: ast.AST) -> list[str]:
    """Extract dotted attribute names from an expression, e.g. `sdk.charge_card`."""
    if isinstance(node, ast.Name):
        return [node.id]
    if isinstance(node, ast.Attribute):
        prefix = _extract_attr_chain(node.value)
        return [*prefix, node.attr] if prefix else [node.attr]
    return []


class _ModuleVisitor(ast.NodeVisitor):
    """Collects imports, symbol aliases, and call sites from a Python AST."""

    def __init__(self, rel_path: Path) -> None:
        self.rel_path = rel_path
        self.analysis = _FileAnalysis(rel_path=rel_path.as_posix())

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            self.analysis.imported_modules.add(alias.name)
            local_name = alias.asname or alias.name.split(".")[0]
            self.analysis.symbol_aliases[local_name] = alias.name
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        resolved_mod = (
            _resolve_relative_module(self.rel_path, node.module, node.level)
            if node.level > 0
            else node.module
        )
        if resolved_mod:
            self.analysis.imported_modules.add(resolved_mod)
        for alias in node.names:
            if alias.name == "*":
                continue
            if resolved_mod:
                # Handle `from pkg import submodule` where `pkg.submodule` is a file.
                self.analysis.imported_modules.add(f"{resolved_mod}.{alias.name}")
            local_name = alias.asname or alias.name
            original_name = alias.name
            if resolved_mod == "importlib" and alias.name == "import_module":
                original_name = "importlib.import_module"
            elif resolved_mod == "builtins" and alias.name in {"getattr", "__import__"}:
                original_name = alias.name
            self.analysis.symbol_aliases[local_name] = original_name
        self.generic_visit(node)

    def _resolved_call_names(self, func: ast.AST) -> set[str]:
        """Return the direct and imported-alias names for a called function."""
        names: set[str] = set()
        if isinstance(func, ast.Name):
            names.add(func.id)
            if func.id in self.analysis.symbol_aliases:
                names.add(self.analysis.symbol_aliases[func.id])
        elif isinstance(func, ast.Attribute):
            chain = _extract_attr_chain(func)
            if chain:
                names.add(".".join(chain))
                names.add(chain[-1])
                original_root = self.analysis.symbol_aliases.get(chain[0])
                if original_root:
                    names.add(".".join([original_root, *chain[1:]]))
        return names

    def _warn_dynamic_target(self, kind: str, node: ast.Call, argument: ast.AST | None) -> None:
        """Report unresolved import/reflection targets without inferring their values."""
        target_text = ast.unparse(argument) if argument is not None else "<missing argument>"
        self.analysis.warnings.append(
            f"{self.analysis.rel_path}:{node.lineno}: dynamic {kind} target "
            f"{target_text!r} cannot be resolved statically; review this usage manually."
        )

    def _record_dynamic_import(self, node: ast.Call) -> None:
        """Resolve a literal import target as a module dependency, if it is local."""
        name_node = node.args[0] if node.args else next(
            (keyword.value for keyword in node.keywords if keyword.arg == "name"),
            None,
        )
        if not isinstance(name_node, ast.Constant) or not isinstance(name_node.value, str):
            self._warn_dynamic_target("import", node, name_node)
            return

        module_name = name_node.value
        if module_name.startswith("."):
            package_node = node.args[1] if len(node.args) > 1 else next(
                (keyword.value for keyword in node.keywords if keyword.arg == "package"),
                None,
            )
            if not isinstance(package_node, ast.Constant) or not isinstance(package_node.value, str):
                self._warn_dynamic_target("relative import", node, package_node)
                return
            try:
                module_name = importlib.util.resolve_name(module_name, package_node.value)
            except (ImportError, ValueError):
                self._warn_dynamic_target("relative import", node, name_node)
                return

        self.analysis.imported_modules.add(module_name)
        self.analysis.dynamic_import_reasons[module_name] = (
            f"Dynamically imports local module {module_name!r} at line {node.lineno} "
            "using a constant string target."
        )

    def visit_Call(self, node: ast.Call) -> None:
        line_calls = self.analysis.calls_by_line.setdefault(node.lineno, set())
        if isinstance(node.func, ast.Name):
            raw_name = node.func.id
            line_calls.add(raw_name)
            aliased = self.analysis.symbol_aliases.get(raw_name)
            if aliased:
                line_calls.add(aliased)
        elif isinstance(node.func, ast.Attribute):
            line_calls.add(node.func.attr)
            chain = _extract_attr_chain(node.func)
            if chain:
                line_calls.add(".".join(chain))
                root_alias = self.analysis.symbol_aliases.get(chain[0])
                if root_alias:
                    line_calls.add(".".join([root_alias, *chain[1:]]))

        call_names = self._resolved_call_names(node.func)
        if "importlib.import_module" in call_names:
            self._record_dynamic_import(node)
        elif "__import__" in call_names:
            self._record_dynamic_import(node)
        elif "getattr" in call_names:
            attribute_node = node.args[1] if len(node.args) > 1 else None
            if isinstance(attribute_node, ast.Constant) and isinstance(attribute_node.value, str):
                line_calls.add(attribute_node.value)
                self.analysis.call_reasons_by_line[node.lineno] = (
                    f"Resolves attribute {attribute_node.value!r} with getattr() "
                    f"at line {node.lineno}."
                )
            else:
                self._warn_dynamic_target("getattr attribute", node, attribute_node)
        self.generic_visit(node)


def _discover_python_files(root: Path, exclude_set: set[str]) -> list[Path]:
    """Return sorted relative Paths for all non-excluded `.py` files in `root`."""
    discovered: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        rel_path = path.relative_to(root)
        if not _is_excluded(rel_path, exclude_set):
            discovered.append(rel_path)
    return discovered


def _parse_repo_files(
    root: Path, py_files: list[Path], warnings: list[str] | None = None
) -> dict[str, _FileAnalysis]:
    """Parse each Python file safely, skipping unreadable or invalid-syntax files."""
    analyses: dict[str, _FileAnalysis] = {}
    for rel_path in py_files:
        full_path = root / rel_path
        try:
            source = full_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path.as_posix())
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            line = f":{exc.lineno}" if isinstance(exc, SyntaxError) and exc.lineno else ""
            warning = (
                f"{rel_path.as_posix()}{line}: skipped during AST scan because it could "
                f"not be read or parsed ({exc})."
            )
            if warnings is not None:
                warnings.append(warning)
            logger.warning("%s", warning)
            continue
        visitor = _ModuleVisitor(rel_path)
        visitor.visit(tree)
        analyses[rel_path.as_posix()] = visitor.analysis
    return analyses


def _build_graph(
    analyses: dict[str, _FileAnalysis],
    module_index: dict[str, str],
) -> nx.DiGraph:
    """Build a directed `caller -> callee` graph over repository Python files."""
    graph = nx.DiGraph()
    for rel_posix in analyses:
        graph.add_node(rel_posix)

    for caller_path, analysis in analyses.items():
        for mod_name in analysis.imported_modules:
            callee_path = module_index.get(mod_name)
            if callee_path and callee_path != caller_path and callee_path in analyses:
                reason = analysis.dynamic_import_reasons.get(
                    mod_name, f"Imports local module {mod_name!r}."
                )
                graph.add_edge(caller_path, callee_path, reason=reason)
    return graph


def build_dependency_graph(
    repo_path: str,
    exclude_dirs: list[str] | None = None,
) -> nx.DiGraph:
    """Build and return the repository's `caller -> callee` Knowledge Graph."""
    root = Path(repo_path).resolve()
    exclude_set = set(DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs)
    py_files = _discover_python_files(root, exclude_set)
    module_index = _build_module_index(py_files)
    analyses = _parse_repo_files(root, py_files)
    return _build_graph(analyses, module_index)


def _match_target_lines(
    analysis: _FileAnalysis,
    normalized_targets: set[str],
) -> list[int]:
    """Return sorted 1-based line numbers where `analysis` calls a target symbol."""
    matched_lines: list[int] = []
    for lineno, calls in sorted(analysis.calls_by_line.items()):
        # Match either exact symbol (`charge_card`, `sdk.charge_card`) or leaf name.
        leaf_calls = {c.split(".")[-1] for c in calls}
        if calls & normalized_targets or leaf_calls & normalized_targets:
            matched_lines.append(lineno)
    return matched_lines


def analyze_impact(
    repo_path: str,
    target_symbols: list[str],
    exclude_dirs: list[str] | None = None,
) -> ImpactReport:
    """Analyze a repository AST to locate direct, downstream, and test blast radius.

    Args:
        repo_path: Path to the target Python repository.
        target_symbols: Deprecated symbol names (e.g. `["charge_card"]`).
        exclude_dirs: Optional directory names to skip; defaults to `DEFAULT_EXCLUDE_DIRS`.

    Returns:
        An `ImpactReport` with direct targets, downstream dependents, related tests,
        graph edges, and 1-based line numbers of call sites.
    """
    root = Path(repo_path).resolve()
    if not root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

    exclude_set = set(DEFAULT_EXCLUDE_DIRS if exclude_dirs is None else exclude_dirs)
    py_files = _discover_python_files(root, exclude_set)
    module_index = _build_module_index(py_files)
    warnings: list[str] = []
    analyses = _parse_repo_files(root, py_files, warnings)
    graph = _build_graph(analyses, module_index)

    for analysis in analyses.values():
        warnings.extend(analysis.warnings)

    normalized_targets = {sym.strip() for sym in target_symbols if sym.strip()}
    symbol_locations: dict[str, list[int]] = {}

    if normalized_targets:
        for rel_posix, analysis in analyses.items():
            lines = _match_target_lines(analysis, normalized_targets)
            if lines:
                symbol_locations[rel_posix] = lines

    direct_set = {path for path in symbol_locations if not is_test_file(path)}
    direct_call_tests = {path for path in symbol_locations if is_test_file(path)}

    # Ancestors of a callee are all callers that transitively depend on it.
    dependent_nodes: set[str] = set()
    for target_file in direct_set:
        if target_file in graph:
            dependent_nodes.update(nx.ancestors(graph, target_file))

    downstream_set = {
        path
        for path in dependent_nodes
        if path not in direct_set and not is_test_file(path)
    }
    test_set = direct_call_tests | {
        path for path in dependent_nodes if is_test_file(path)
    }

    reasons: dict[str, str] = {}
    for path in sorted(symbol_locations):
        analysis = analyses[path]
        target_lines = _match_target_lines(analysis, normalized_targets)
        line_reasons: list[str] = []
        for lineno in target_lines:
            specific = analysis.call_reasons_by_line.get(lineno)
            if specific:
                line_reasons.append(specific)
                continue
            calls = analysis.calls_by_line.get(lineno, set())
            matched = sorted(
                call
                for call in calls
                if call in normalized_targets or call.split(".")[-1] in normalized_targets
            )
            line_reasons.append(
                f"Calls deprecated symbol(s) {', '.join(matched)} at line {lineno}."
            )
        reasons[path] = " ".join(line_reasons)

    def dependency_reason(path: str) -> str:
        reachable = [
            target for target in sorted(direct_set)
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

    return ImpactReport(
        direct_files=sorted(direct_set),
        downstream_files=sorted(downstream_set),
        test_files=sorted(test_set),
        graph_edges=sorted((str(u), str(v)) for u, v in graph.edges()),
        symbol_locations=dict(sorted(symbol_locations.items())),
        warnings=warnings,
        reasons=dict(sorted(reasons.items())),
    )
