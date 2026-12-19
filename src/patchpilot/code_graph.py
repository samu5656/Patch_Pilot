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
from dataclasses import dataclass, field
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


@dataclass
class _FunctionMeta:
    """Signature and default string values for one Python function or method."""

    name: str
    class_name: str | None
    params: list[str]
    defaults: dict[str, list[str]] = field(default_factory=dict)
    is_method: bool = False
    is_staticmethod: bool = False


@dataclass
class _ClassMeta:
    """Class hierarchy and static class/instance attribute string bindings."""

    name: str
    bases: list[str] = field(default_factory=list)
    attrs: dict[str, set[str]] = field(default_factory=dict)
    param_links: list[tuple[str, str, str]] = field(default_factory=list)  # (attr, method, param)


@dataclass
class _CallSiteMeta:
    """Call site with statically resolved positional and keyword string arguments."""

    callee_names: set[str]
    pos_args: list[list[str]] = field(default_factory=list)
    kw_args: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class _DeferredDynamicOp:
    """Dynamic import or getattr deferred for repo-wide Pass 2 resolution."""

    kind: str  # "import" | "relative_import" | "getattr"
    lineno: int
    expr_text: str
    lookup_keys: list[str]
    scope_class: str | None
    scope_func: str | None
    prefix: str = ""
    suffix: str = ""
    replace_args: tuple[str, str] | None = None
    package_candidates: list[str] = field(default_factory=list)


@dataclass
class _PythonModuleMeta:
    """Pass 1 metadata extracted from one Python source file for cross-file resolution."""

    rel_path: str
    functions: list[_FunctionMeta] = field(default_factory=list)
    classes: list[_ClassMeta] = field(default_factory=list)
    call_sites: list[_CallSiteMeta] = field(default_factory=list)
    deferred_ops: list[_DeferredDynamicOp] = field(default_factory=list)


class _PythonModuleVisitor(ast.NodeVisitor):
    """Collects Python imports, aliases, calls, dynamic imports/getattr, and route strings."""

    def __init__(self, rel_path: Path) -> None:
        self.rel_path = rel_path
        self.symbol_aliases: dict[str, str] = {}
        self.string_bindings: dict[str, set[str]] = {}
        self.collection_bindings: dict[str, dict[str, str] | list[str]] = {}
        self.argparse_choices: dict[str, set[str]] = {}
        self._class_stack: list[str] = []
        self._func_stack: list[str] = []
        self._classes_by_name: dict[str, _ClassMeta] = {}
        self.meta = _PythonModuleMeta(rel_path=rel_path.as_posix())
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

    @staticmethod
    def _target_key(target: ast.AST) -> str | None:
        if isinstance(target, ast.Name):
            return target.id
        if isinstance(target, ast.Attribute):
            chain = _extract_python_attr_chain(target)
            return ".".join(chain) if chain else None
        return None

    def _resolve_string_candidates(self, node: ast.AST | None) -> list[str]:
        """Resolve constant strings, local variable bindings, f-strings, and bounded collections."""
        if node is None:
            return []
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return [node.value]
        if isinstance(node, ast.Name):
            return sorted(self.string_bindings.get(node.id, set()))
        if isinstance(node, ast.Attribute):
            chain = _extract_python_attr_chain(node)
            if chain:
                full_key = ".".join(chain)
                if full_key in self.string_bindings:
                    return sorted(self.string_bindings[full_key])
                # Defer `self.<attr>` to Pass 2 so subclass overrides across files are merged.
                if chain[0] != "self" and chain[-1] in self.argparse_choices:
                    return sorted(self.argparse_choices[chain[-1]])
            return []
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            method = node.func.attr
            base_vals = self._resolve_string_candidates(node.func.value)
            if not base_vals:
                return []
            if method == "strip" and not node.args:
                return sorted({v.strip() for v in base_vals})
            if method == "replace" and len(node.args) >= 2:
                old_vals = self._resolve_string_candidates(node.args[0])
                new_vals = self._resolve_string_candidates(node.args[1])
                if len(old_vals) == 1 and len(new_vals) == 1:
                    return sorted({v.replace(old_vals[0], new_vals[0]) for v in base_vals})
            if method == "format" and node.args:
                arg_lists = [self._resolve_string_candidates(a) for a in node.args]
                if all(arg_lists):
                    formatted: set[str] = set()
                    for tmpl in base_vals[:4]:
                        combos = [[]]
                        for opts in arg_lists:
                            combos = [[*c, o] for c in combos[:8] for o in opts[:8]]
                        for combo in combos[:16]:
                            try:
                                formatted.add(tmpl.format(*combo))
                            except (IndexError, KeyError, ValueError):
                                pass
                    return sorted(formatted)
            return []
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = self._resolve_string_candidates(node.left)
            right = self._resolve_string_candidates(node.right)
            if not left or not right:
                return []
            combined = [f"{a}{b}" for a in left[:8] for b in right[:8]]
            return sorted(set(combined))
        if isinstance(node, ast.JoinedStr):
            parts_options: list[list[str]] = []
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    parts_options.append([part.value])
                elif isinstance(part, ast.FormattedValue):
                    opts = self._resolve_string_candidates(part.value)
                    if not opts:
                        return []
                    parts_options.append(opts[:8])
                else:
                    return []
            results = [""]
            for opts in parts_options:
                results = [prefix + opt for prefix in results[:8] for opt in opts]
            return sorted(set(results))
        if isinstance(node, ast.Subscript):
            coll_key = self._target_key(node.value)
            coll = self.collection_bindings.get(coll_key) if coll_key else None
            if coll is None:
                return []
            if isinstance(coll, dict):
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                    exact = coll.get(node.slice.value)
                    return [exact] if exact is not None else []
                return sorted(set(coll.values()))
            if isinstance(coll, list):
                if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int):
                    idx = node.slice.value
                    if -len(coll) <= idx < len(coll):
                        return [coll[idx]]
                    return []
                return sorted(set(coll))
        return []

    def _decompose_deferred_expr(
        self, node: ast.AST | None
    ) -> tuple[list[str], str, str, tuple[str, str] | None] | None:
        """Extract `(lookup_keys, prefix, suffix, replace_args)` for cross-file resolution."""
        if node is None:
            return None
        if isinstance(node, ast.Name):
            return ([node.id], "", "", None)
        if isinstance(node, ast.Attribute):
            chain = _extract_python_attr_chain(node)
            if chain:
                keys = [".".join(chain), chain[-1]]
                return (list(dict.fromkeys(keys)), "", "", None)
            return None
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr == "replace" and len(node.args) >= 2:
                old_vals = self._resolve_string_candidates(node.args[0])
                new_vals = self._resolve_string_candidates(node.args[1])
                inner = self._decompose_deferred_expr(node.func.value)
                if inner and len(old_vals) == 1 and len(new_vals) == 1:
                    keys, pre, suf, _ = inner
                    return (keys, pre, suf, (old_vals[0], new_vals[0]))
            return None
        if isinstance(node, ast.JoinedStr):
            prefix_parts: list[str] = []
            suffix_parts: list[str] = []
            target_keys: list[str] | None = None
            for part in node.values:
                if isinstance(part, ast.Constant) and isinstance(part.value, str):
                    if target_keys is None:
                        prefix_parts.append(part.value)
                    else:
                        suffix_parts.append(part.value)
                elif isinstance(part, ast.FormattedValue):
                    resolved = self._resolve_string_candidates(part.value)
                    if resolved and len(resolved) == 1:
                        if target_keys is None:
                            prefix_parts.append(resolved[0])
                        else:
                            suffix_parts.append(resolved[0])
                    elif target_keys is None:
                        inner = self._decompose_deferred_expr(part.value)
                        if inner is None:
                            return None
                        target_keys = inner[0]
                    else:
                        return None
                else:
                    return None
            if target_keys:
                return (target_keys, "".join(prefix_parts), "".join(suffix_parts), None)
        return None

    def _extract_iter_strings(self, node: ast.AST) -> list[str]:
        """Extract static string elements from a loop iterable or collection."""
        if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
            items: list[str] = []
            for elt in node.elts:
                items.extend(self._resolve_string_candidates(elt))
            return sorted(set(items))
        if isinstance(node, ast.Name):
            coll = self.collection_bindings.get(node.id)
            if isinstance(coll, list):
                return sorted(set(coll))
            if isinstance(coll, dict):
                return sorted(set(coll.keys()))
            return sorted(self.string_bindings.get(node.id, set()))
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
            if node.func.attr in {"values", "keys"}:
                coll_key = self._target_key(node.func.value)
                coll = self.collection_bindings.get(coll_key) if coll_key else None
                if isinstance(coll, dict):
                    return sorted(set(coll.values() if node.func.attr == "values" else coll.keys()))
        return []

    def _record_value_binding(self, target: ast.AST, value: ast.AST | None) -> None:
        """Record static string or collection assignments for downstream resolution."""
        key = self._target_key(target)
        if not key or value is None:
            return
        if isinstance(value, ast.Dict):
            mapping: dict[str, str] = {}
            for k_node, v_node in zip(value.keys, value.values):
                if (
                    isinstance(k_node, ast.Constant)
                    and isinstance(k_node.value, str)
                    and isinstance(v_node, ast.Constant)
                    and isinstance(v_node.value, str)
                ):
                    mapping[k_node.value] = v_node.value
            if mapping:
                self.collection_bindings[key] = mapping
                self.string_bindings[key] = set(mapping.values())
            return
        if isinstance(value, (ast.List, ast.Tuple, ast.Set)):
            items = self._extract_iter_strings(value)
            if items:
                self.collection_bindings[key] = items
                self.string_bindings[key] = set(items)
            return
        resolved = self._resolve_string_candidates(value)
        if resolved:
            self.string_bindings[key] = set(resolved)

    def _record_argparse_choices(self, node: ast.Call) -> None:
        """Capture bounded `choices=[...]` from `argparse.add_argument(...)` calls."""
        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"):
            return
        choices_node = next(
            (kw.value for kw in node.keywords if kw.arg == "choices"),
            None,
        )
        if choices_node is None:
            return
        choices = self._extract_iter_strings(choices_node)
        if not choices:
            return
        dest_node = next((kw.value for kw in node.keywords if kw.arg == "dest"), None)
        dest: str | None = None
        if isinstance(dest_node, ast.Constant) and isinstance(dest_node.value, str):
            dest = dest_node.value
        else:
            option_names = [
                arg.value
                for arg in node.args
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str)
            ]
            long_opts = [opt for opt in option_names if opt.startswith("--")]
            raw_opt = long_opts[0] if long_opts else (option_names[0] if option_names else "")
            if raw_opt:
                dest = raw_opt.lstrip("-").replace("-", "_")
        if dest:
            self.argparse_choices.setdefault(dest, set()).update(choices)

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        base_names: list[str] = []
        for base in node.bases:
            chain = _extract_python_attr_chain(base)
            if chain:
                base_names.append(chain[-1])
        cls_meta = _ClassMeta(name=node.name, bases=base_names)
        self.meta.classes.append(cls_meta)
        self._classes_by_name[node.name] = cls_meta
        self._class_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._class_stack.pop()

    def _visit_function_def(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        pos_args = [arg.arg for arg in (*node.args.posonlyargs, *node.args.args)]
        defaults_map: dict[str, list[str]] = {}
        num_pos_defaults = len(node.args.defaults)
        if num_pos_defaults:
            for arg_name, def_node in zip(pos_args[-num_pos_defaults:], node.args.defaults):
                vals = self._resolve_string_candidates(def_node)
                if vals:
                    defaults_map[arg_name] = vals
        for kw_arg, kw_def in zip(node.args.kwonlyargs, node.args.kw_defaults):
            if kw_def is not None:
                vals = self._resolve_string_candidates(kw_def)
                if vals:
                    defaults_map[kw_arg.arg] = vals

        decorator_names = {
            ".".join(_extract_python_attr_chain(d)) for d in node.decorator_list
        }
        is_method = bool(self._class_stack)
        is_static = "staticmethod" in decorator_names
        scope_cls = self._class_stack[-1] if self._class_stack else None

        self.meta.functions.append(
            _FunctionMeta(
                name=node.name,
                class_name=scope_cls,
                params=pos_args,
                defaults=defaults_map,
                is_method=is_method,
                is_staticmethod=is_static,
            )
        )

        # Seed parameter default strings while visiting the function body.
        saved_bindings: dict[str, set[str] | None] = {}
        for pname, pvals in defaults_map.items():
            saved_bindings[pname] = (
                set(self.string_bindings[pname]) if pname in self.string_bindings else None
            )
            self.string_bindings[pname] = set(pvals)

        self._func_stack.append(node.name)
        try:
            self.generic_visit(node)
        finally:
            self._func_stack.pop()
            for pname, old_val in saved_bindings.items():
                if old_val is None:
                    self.string_bindings.pop(pname, None)
                else:
                    self.string_bindings[pname] = old_val

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self._visit_function_def(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self._visit_function_def(node)

    def visit_Assign(self, node: ast.Assign) -> None:
        self.generic_visit(node)
        for target in node.targets:
            self._record_value_binding(target, node.value)
            self._record_class_or_param_link(target, node.value)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        self.generic_visit(node)
        self._record_value_binding(node.target, node.value)
        self._record_class_or_param_link(node.target, node.value)

    def _record_class_or_param_link(self, target: ast.AST, value: ast.AST | None) -> None:
        """Record class-level attributes and `self.attr = param` bindings for Pass 2."""
        if not self._class_stack or value is None:
            return
        cls_meta = self._classes_by_name.get(self._class_stack[-1])
        if cls_meta is None:
            return
        resolved = [v for v in self._resolve_string_candidates(value) if v.strip()]
        if isinstance(target, ast.Name) and not self._func_stack and resolved:
            cls_meta.attrs.setdefault(target.id, set()).update(resolved)
        elif isinstance(target, ast.Attribute):
            chain = _extract_python_attr_chain(target)
            if chain == ["self", target.attr]:
                if resolved:
                    cls_meta.attrs.setdefault(target.attr, set()).update(resolved)
                elif isinstance(value, ast.Name) and self._func_stack:
                    cls_meta.param_links.append(
                        (target.attr, self._func_stack[-1], value.id)
                    )

    def visit_For(self, node: ast.For) -> None:
        iter_items = self._extract_iter_strings(node.iter)
        target_key = self._target_key(node.target)
        had_prev = False
        prev_val: set[str] = set()
        if target_key and iter_items:
            had_prev = target_key in self.string_bindings
            prev_val = set(self.string_bindings.get(target_key, set()))
            self.string_bindings[target_key] = set(iter_items)
        try:
            self.generic_visit(node)
        finally:
            if target_key and iter_items:
                if had_prev:
                    self.string_bindings[target_key] = prev_val
                else:
                    self.string_bindings.pop(target_key, None)

    def _apply_resolved_import(
        self,
        module_name: str,
        lineno: int,
        package_candidates: list[str],
        *,
        reason_text: str,
    ) -> bool:
        """Record a resolved dynamic import target onto `self.facts`."""
        if module_name.startswith("."):
            if not package_candidates:
                return False
            resolved_any = False
            for pkg_name in package_candidates:
                try:
                    resolved_mod = importlib.util.resolve_name(module_name, pkg_name)
                except (ImportError, ValueError):
                    continue
                self.facts.imported_targets.add(resolved_mod)
                self.facts.dynamic_import_reasons[resolved_mod] = (
                    f"Dynamically imports local module {resolved_mod!r} at line {lineno} {reason_text}"
                )
                resolved_any = True
            return resolved_any

        self.facts.imported_targets.add(module_name)
        self.facts.dynamic_import_reasons[module_name] = (
            f"Dynamically imports local module {module_name!r} at line {lineno} {reason_text}"
        )
        return True

    def _record_dynamic_import(self, node: ast.Call) -> None:
        """Resolve static/bounded dynamic import targets or defer for Pass 2."""
        name_node = node.args[0] if node.args else next(
            (kw.value for kw in node.keywords if kw.arg == "name"),
            None,
        )
        package_node = node.args[1] if len(node.args) > 1 else next(
            (kw.value for kw in node.keywords if kw.arg == "package"),
            None,
        )
        pkg_candidates = self._resolve_string_candidates(package_node)
        candidates = self._resolve_string_candidates(name_node)
        if candidates:
            is_literal = isinstance(name_node, ast.Constant) and isinstance(name_node.value, str)
            reason_text = (
                "using a constant string target."
                if is_literal
                else "resolved statically from local bindings."
            )
            for raw_module in candidates:
                ok = self._apply_resolved_import(
                    raw_module,
                    node.lineno,
                    pkg_candidates,
                    reason_text=reason_text,
                )
                if not ok:
                    self._warn_dynamic_target("relative import", node, package_node or name_node)
            return

        decomposed = self._decompose_deferred_expr(name_node)
        if decomposed is not None:
            keys, prefix, suffix, replace_args = decomposed
            self.meta.deferred_ops.append(
                _DeferredDynamicOp(
                    kind="relative_import" if prefix.startswith(".") else "import",
                    lineno=node.lineno,
                    expr_text=ast.unparse(name_node) if name_node is not None else "<missing argument>",
                    lookup_keys=keys,
                    scope_class=self._class_stack[-1] if self._class_stack else None,
                    scope_func=self._func_stack[-1] if self._func_stack else None,
                    prefix=prefix,
                    suffix=suffix,
                    replace_args=replace_args,
                    package_candidates=pkg_candidates,
                )
            )
            return

        self._warn_dynamic_target("import", node, name_node)

    def _record_call_site(self, node: ast.Call, call_names: set[str]) -> None:
        """Capture constant string arguments passed to repo functions/constructors."""
        pos_args = [self._resolve_string_candidates(arg) for arg in node.args]
        kw_args: dict[str, list[str]] = {}
        for kw in node.keywords:
            if kw.arg:
                vals = self._resolve_string_candidates(kw.value)
                if vals:
                    kw_args[kw.arg] = vals
        if any(pos_args) or kw_args:
            self.meta.call_sites.append(
                _CallSiteMeta(callee_names=call_names, pos_args=pos_args, kw_args=kw_args)
            )

    def visit_Call(self, node: ast.Call) -> None:
        self._record_argparse_choices(node)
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
            attr_candidates = self._resolve_string_candidates(attribute_node)
            if attr_candidates:
                for attr_name in attr_candidates:
                    line_calls.add(attr_name)
                self.facts.call_reasons_by_line[node.lineno] = (
                    f"Resolves attribute {', '.join(repr(a) for a in attr_candidates)} with getattr() "
                    f"at line {node.lineno}."
                )
            else:
                decomposed = self._decompose_deferred_expr(attribute_node)
                if decomposed is not None:
                    keys, prefix, suffix, replace_args = decomposed
                    self.meta.deferred_ops.append(
                        _DeferredDynamicOp(
                            kind="getattr",
                            lineno=node.lineno,
                            expr_text=ast.unparse(attribute_node) if attribute_node is not None else "",
                            lookup_keys=keys,
                            scope_class=self._class_stack[-1] if self._class_stack else None,
                            scope_func=self._func_stack[-1] if self._func_stack else None,
                            prefix=prefix,
                            suffix=suffix,
                            replace_args=replace_args,
                        )
                    )
                else:
                    logger.debug(
                        "%s:%d: skipping non-static getattr target %r",
                        self.facts.rel_path,
                        node.lineno,
                        ast.unparse(attribute_node) if attribute_node is not None else "",
                    )
        else:
            self._record_call_site(node, call_names)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        # Also detect HTTP endpoint strings such as "/v1/charges" inside Python code.
        if isinstance(node.value, str) and node.value.startswith("/"):
            line_calls = self.facts.calls_by_line.setdefault(node.lineno, set())
            line_calls.add(node.value.strip())


class PythonAnalyzer:
    """`LanguageAnalyzer` for `.py` files powered by Python's built-in `ast`."""

    extensions: tuple[str, ...] = (".py",)

    def __init__(self) -> None:
        self._last_meta: _PythonModuleMeta | None = None

    def is_test_file(self, rel_path: str) -> bool:
        return is_test_file(rel_path)

    def parse_file(self, full_path: Path, rel_path: Path) -> ParsedFileFacts | None:
        self._last_meta = None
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
        self._last_meta = visitor.meta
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
        string_vars: dict[str, str] = {}

        stack = [tree.root_node]
        while stack:
            node = stack.pop()
            if node.type == "import_statement":
                self._collect_js_imports(node, source_bytes, rel_path, facts, aliases)
            elif node.type == "variable_declarator":
                var_name_node = node.child_by_field_name("name")
                var_val_node = node.child_by_field_name("value")
                if (
                    var_name_node is not None
                    and var_val_node is not None
                    and var_name_node.type == "identifier"
                    and var_val_node.type == "string"
                ):
                    string_vars[self._node_text(var_name_node, source_bytes)] = (
                        self._strip_quotes(self._node_text(var_val_node, source_bytes))
                    )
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
                                    elif (
                                        arg.type == "identifier"
                                        and self._node_text(arg, source_bytes) in string_vars
                                    ):
                                        spec = string_vars[self._node_text(arg, source_bytes)]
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


def _resolve_cross_file_dynamic_ops(
    analyses: dict[str, ParsedFileFacts],
    module_metas: list[_PythonModuleMeta],
    warnings: list[str] | None = None,
) -> None:
    """Pass 2: Resolve deferred dynamic imports/getattr via repo-wide calls and subclasses."""
    if not module_metas:
        return

    # 1. Index classes, subclass relationships, and class attributes across the repo.
    classes_by_name: dict[str, list[_ClassMeta]] = {}
    subclasses_by_base: dict[str, set[str]] = {}
    for meta in module_metas:
        for cls in meta.classes:
            classes_by_name.setdefault(cls.name, []).append(cls)
            for base in cls.bases:
                subclasses_by_base.setdefault(base, set()).add(cls.name)

    def _collect_inherited_and_subclass_attrs(class_name: str) -> dict[str, set[str]]:
        collected: dict[str, set[str]] = {}
        visited: set[str] = set()
        queue = [class_name]
        while queue:
            curr = queue.pop(0)
            if curr in visited:
                continue
            visited.add(curr)
            for cls in classes_by_name.get(curr, []):
                for attr, vals in cls.attrs.items():
                    collected.setdefault(attr, set()).update(vals)
            for sub in subclasses_by_base.get(curr, set()):
                queue.append(sub)
        return collected

    # 2. Index function/method parameter values from defaults and cross-file call sites.
    all_calls: list[_CallSiteMeta] = [
        cs for meta in module_metas for cs in meta.call_sites
    ]
    param_values: dict[tuple[str | None, str, str], set[str]] = {}

    for meta in module_metas:
        for fn in meta.functions:
            for pname, dvals in fn.defaults.items():
                param_values.setdefault((fn.class_name, fn.name, pname), set()).update(dvals)

            match_names = {fn.name}
            if fn.class_name:
                match_names.add(f"{fn.class_name}.{fn.name}")
                if fn.name == "__init__":
                    match_names.add(fn.class_name)

            effective_params = (
                fn.params[1:]
                if fn.is_method and not fn.is_staticmethod and fn.params and fn.params[0] in {"self", "cls"}
                else fn.params
            )

            for cs in all_calls:
                if not (cs.callee_names & match_names):
                    continue
                for idx, arg_vals in enumerate(cs.pos_args):
                    if arg_vals and idx < len(effective_params):
                        param_values.setdefault(
                            (fn.class_name, fn.name, effective_params[idx]), set()
                        ).update(arg_vals)
                for kw_name, kw_vals in cs.kw_args.items():
                    if kw_vals and kw_name in effective_params:
                        param_values.setdefault(
                            (fn.class_name, fn.name, kw_name), set()
                        ).update(kw_vals)

    # Propagate constructor/method `self.attr = param` links into class attributes.
    for meta in module_metas:
        for cls in meta.classes:
            for attr_name, method_name, param_name in cls.param_links:
                vals = param_values.get((cls.name, method_name, param_name))
                if vals:
                    cls.attrs.setdefault(attr_name, set()).update(vals)

    # 3. Resolve each deferred dynamic operation across files.
    for meta in module_metas:
        facts = analyses.get(meta.rel_path)
        if facts is None:
            continue
        for op in meta.deferred_ops:
            candidates: set[str] = set()
            for key in op.lookup_keys:
                if op.scope_func:
                    candidates.update(
                        param_values.get((op.scope_class, op.scope_func, key), set())
                    )
                    candidates.update(
                        param_values.get((None, op.scope_func, key), set())
                    )
                if op.scope_class:
                    cls_attrs = _collect_inherited_and_subclass_attrs(op.scope_class)
                    leaf_key = key.split(".")[-1]
                    candidates.update(cls_attrs.get(leaf_key, set()))

            resolved_vals: list[str] = []
            for raw_val in sorted(candidates):
                transformed = raw_val
                if op.replace_args:
                    transformed = transformed.replace(op.replace_args[0], op.replace_args[1])
                resolved_vals.append(f"{op.prefix}{transformed}{op.suffix}")

            if resolved_vals:
                if op.kind == "getattr":
                    line_calls = facts.calls_by_line.setdefault(op.lineno, set())
                    for attr_name in resolved_vals:
                        line_calls.add(attr_name)
                    facts.call_reasons_by_line[op.lineno] = (
                        f"Resolves attribute {', '.join(repr(a) for a in resolved_vals)} "
                        f"with getattr() at line {op.lineno} via cross-file call/class analysis."
                    )
                else:
                    for mod_name in resolved_vals:
                        if mod_name.startswith("."):
                            for pkg_name in op.package_candidates:
                                try:
                                    resolved_mod = importlib.util.resolve_name(mod_name, pkg_name)
                                except (ImportError, ValueError):
                                    continue
                                facts.imported_targets.add(resolved_mod)
                                facts.dynamic_import_reasons[resolved_mod] = (
                                    f"Dynamically imports local module {resolved_mod!r} at line {op.lineno} "
                                    "via cross-file call/class analysis."
                                )
                        else:
                            facts.imported_targets.add(mod_name)
                            facts.dynamic_import_reasons[mod_name] = (
                                f"Dynamically imports local module {mod_name!r} at line {op.lineno} "
                                "via cross-file call/class analysis."
                            )
                continue

            if op.kind in {"import", "relative_import"}:
                kind_label = "relative import" if op.kind == "relative_import" else "import"
                warn_msg = (
                    f"{meta.rel_path}:{op.lineno}: dynamic {kind_label} target "
                    f"{op.expr_text!r} cannot be resolved statically; review this usage manually."
                )
                facts.warnings.append(warn_msg)
                if warnings is not None:
                    warnings.append(warn_msg)
            else:
                logger.debug(
                    "%s:%d: unresolved dynamic getattr target %r",
                    meta.rel_path,
                    op.lineno,
                    op.expr_text,
                )


def _parse_repo_files(
    root: Path,
    source_files: list[Path],
    analyzer_map: dict[str, LanguageAnalyzer],
    warnings: list[str] | None = None,
) -> dict[str, ParsedFileFacts]:
    """Parse each supported file via its registered `LanguageAnalyzer`."""
    analyses: dict[str, ParsedFileFacts] = {}
    python_metas: list[_PythonModuleMeta] = []
    for rel_path in source_files:
        analyzer = analyzer_map[rel_path.suffix.lower()]
        facts = analyzer.parse_file(root / rel_path, rel_path)
        if facts is None:
            continue
        if isinstance(analyzer, PythonAnalyzer) and analyzer._last_meta is not None:
            python_metas.append(analyzer._last_meta)
        if warnings is not None and facts.warnings:
            warnings.extend(facts.warnings)
        if facts.skipped:
            continue
        analyses[facts.rel_path] = facts
    _resolve_cross_file_dynamic_ops(analyses, python_metas, warnings=warnings)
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
