"""Deterministic AST + NetworkX dependency Knowledge Graph for PatchPilot.

This module uses Python's built-in `ast` parser and `networkx.DiGraph` (with zero
LLM calls) to map file imports and locate direct and downstream call sites.
"""

from __future__ import annotations

import ast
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
            self.analysis.symbol_aliases[local_name] = alias.name
        self.generic_visit(node)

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
    root: Path, py_files: list[Path]
) -> dict[str, _FileAnalysis]:
    """Parse each Python file safely, skipping unreadable or invalid-syntax files."""
    analyses: dict[str, _FileAnalysis] = {}
    for rel_path in py_files:
        full_path = root / rel_path
        try:
            source = full_path.read_text(encoding="utf-8")
            tree = ast.parse(source, filename=rel_path.as_posix())
        except (OSError, UnicodeDecodeError, SyntaxError) as exc:
            logger.warning("Skipping %s during AST scan: %s", rel_path, exc)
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
                graph.add_edge(caller_path, callee_path)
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
    analyses = _parse_repo_files(root, py_files)
    graph = _build_graph(analyses, module_index)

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

    return ImpactReport(
        direct_files=sorted(direct_set),
        downstream_files=sorted(downstream_set),
        test_files=sorted(test_set),
        graph_edges=sorted((str(u), str(v)) for u, v in graph.edges()),
        symbol_locations=dict(sorted(symbol_locations.items())),
    )
