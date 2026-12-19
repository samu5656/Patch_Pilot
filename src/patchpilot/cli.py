"""Typer + Rich command-line interface for PatchPilot (`patchpilot`)."""

from __future__ import annotations

import difflib
import inspect
import json
import os
import subprocess
import sys
import tomllib
from datetime import datetime, timezone
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Callable

import typer
from dotenv import load_dotenv
from rich.console import Console
from rich.panel import Panel
from rich.syntax import Syntax
from rich.table import Table
from rich.text import Text
from rich.tree import Tree

from patchpilot import __version__
from patchpilot.benchmark import (
    BenchmarkSummary,
    load_custom_benchmark_cases,
    run_benchmark_suite,
    save_benchmark_report,
)
from patchpilot.code_graph import analyze_impact, build_dependency_graph
from patchpilot.dependency_scanner import (
    DependencyDiscoveryReport,
    discover_dependency_changelog,
    generate_manifest_patches,
)
from patchpilot.env_manager import isolated_test_env
from patchpilot.git_pr import (
    GitPRError,
    build_pr_body,
    commit_changes,
    create_migration_branch,
    has_uncommitted_changes,
    is_git_repo,
    open_pull_request,
)
from patchpilot.models import (
    DEFAULT_EXCLUDE_DIRS,
    ImpactReport,
    MigrationRule,
    PatchResult,
    ProjectConfig,
    TestResult,
)
from patchpilot.protocols import ImpactAnalyzerFn, PatchFileFn, RuleExtractorFn
from patchpilot.repo_resolver import (
    RepoResolutionError,
    ResolvedRepo,
    resolve_repo,
)
from patchpilot.test_runner import run_and_heal

app = typer.Typer(
    name="patchpilot",
    help="Autonomous API migration & test-verified code patching CLI.",
    no_args_is_help=True,
    add_completion=False,
)
console = Console()


def _version_callback(value: bool) -> None:
    """Print PatchPilot version and exit."""
    if value:
        typer.echo(f"PatchPilot {__version__}")
        raise typer.Exit()


@app.callback()
def main_callback(
    version: bool = typer.Option(
        False,
        "--version",
        "-V",
        callback=_version_callback,
        is_eager=True,
        help="Show PatchPilot version and exit.",
    ),
) -> None:
    """PatchPilot CLI options."""


def _load_dotenv_if_present(repo_path: Path) -> None:
    """Load `<repo_path>/.env` and `<cwd>/.env` without walking into source directories."""
    repo_env = repo_path.resolve() / ".env"
    if repo_env.is_file():
        load_dotenv(dotenv_path=repo_env, override=False)
    cwd_env = Path.cwd() / ".env"
    if cwd_env.is_file():
        load_dotenv(dotenv_path=cwd_env, override=False)


def _load_project_config(repo_path: Path) -> ProjectConfig:
    """Load `.patchpilot.toml` (delegating to Track A's `config.py` when present)."""
    _load_dotenv_if_present(repo_path)

    if find_spec("patchpilot.config") is not None:
        from patchpilot import config as config_mod

        if hasattr(config_mod, "load_config"):
            return config_mod.load_config(repo_path)

    toml_path = repo_path / ".patchpilot.toml"
    if not toml_path.is_file():
        return ProjectConfig()

    with toml_path.open("rb") as fh:
        raw = tomllib.load(fh)
    section = raw.get("patchpilot", raw)
    return ProjectConfig.model_validate(section)


def _write_config_file(repo_path: Path, cfg: ProjectConfig, force: bool) -> Path:
    """Write `.patchpilot.toml` inside `repo_path` (delegating to `config.py` when present)."""
    if find_spec("patchpilot.config") is not None:
        from patchpilot import config as config_mod

        if hasattr(config_mod, "write_default_config"):
            return config_mod.write_default_config(repo_path, config=cfg, force=force)

    target = repo_path / ".patchpilot.toml"
    if target.exists() and not force:
        raise FileExistsError(f"{target} already exists (pass --force to overwrite).")

    excludes = ", ".join(f'"{d}"' for d in cfg.exclude_dirs)
    content = (
        "[patchpilot]\n"
        f'llm_provider = "{cfg.llm_provider}"\n'
        f'model_name = "{cfg.model_name}"\n'
        f'test_command = "{cfg.test_command}"\n'
        f"max_retries = {cfg.max_retries}\n"
        f'sandbox_mode = "{cfg.sandbox_mode}"\n'
        f'sandbox_image = "{cfg.sandbox_image}"\n'
        f"exclude_dirs = [{excludes}]\n"
    )
    target.write_text(content, encoding="utf-8")
    return target


def _invoke_extractor(
    extract_fn: RuleExtractorFn,
    changelog: str,
    cfg: ProjectConfig,
    root: Path,
) -> list[MigrationRule]:
    """Call `extract_fn`, forwarding `repo_path=root` when supported."""
    params = inspect.signature(extract_fn).parameters
    if "repo_path" in params:
        return extract_fn(changelog, config=cfg, repo_path=root)  # type: ignore[call-arg]
    return extract_fn(changelog, config=cfg)


def _normalize_repo_rel(file_path: str, root: Path) -> str:
    """Normalize a file path to a repo-relative POSIX string when inside `root`."""
    path = Path(file_path)
    if path.is_absolute():
        try:
            return path.resolve().relative_to(root.resolve()).as_posix()
        except ValueError:
            return path.as_posix()
    return path.as_posix()


def _resolve_rule_extractor() -> RuleExtractorFn:
    """Lazily import Track A's rule extractor so CLI stays decoupled."""
    try:
        from patchpilot.rule_extractor import extract_rules
    except ImportError as exc:
        raise RuntimeError(
            "Rule extractor (`patchpilot.rule_extractor`) is not available yet. "
            "Merge Track A or pass a custom extractor."
        ) from exc
    return extract_rules


def _resolve_patch_file() -> PatchFileFn:
    """Lazily import Track A's surgical code editor so CLI stays decoupled."""
    try:
        from patchpilot.code_editor import patch_file
    except ImportError as exc:
        raise RuntimeError(
            "Code editor (`patchpilot.code_editor`) is not available yet. "
            "Merge Track A or pass a custom patcher."
        ) from exc
    return patch_file


def _render_rules_table(rules: list[MigrationRule]) -> None:
    """Display extracted migration rules in a Rich table."""
    table = Table(title="Extracted Migration Rules", show_lines=True)
    table.add_column("Rule ID", style="cyan", no_wrap=True)
    table.add_column("Old -> New", style="yellow")
    table.add_column("Transformation Logic", style="white")
    for rule in rules:
        table.add_row(
            rule.rule_id,
            f"{rule.old_symbol} -> {rule.new_symbol}",
            rule.transformation_logic,
        )
    console.print(table)


def _render_impact_summary(impact: ImpactReport) -> None:
    """Display Knowledge Graph blast-radius results as a Rich tree."""
    tree = Tree("[bold]Knowledge Graph Blast Radius[/bold]")

    direct_branch = tree.add("[yellow]Direct Targets (Calling Deprecated API)[/yellow]")
    if impact.direct_files:
        for path in impact.direct_files:
            lines = impact.symbol_locations.get(path, [])
            loc = f" (lines {', '.join(map(str, lines))})" if lines else ""
            direct_branch.add(f"{path}{loc}")
    else:
        direct_branch.add("[dim]None[/dim]")

    downstream_branch = tree.add("[cyan]Downstream Blast Radius (Callers of Direct Targets)[/cyan]")
    if impact.downstream_files:
        for path in impact.downstream_files:
            downstream_branch.add(path)
    else:
        downstream_branch.add("[dim]None[/dim]")

    test_branch = tree.add("[green]Related Test Files[/green]")
    if impact.test_files:
        for path in impact.test_files:
            test_branch.add(path)
    else:
        test_branch.add("[dim]None[/dim]")

    console.print(tree)


def _render_impact_warnings(impact: ImpactReport) -> None:
    """Show unresolved static-analysis cases that need manual review."""
    if not impact.warnings:
        return
    warning_text = Text("\n".join(f"- {warning}" for warning in impact.warnings))
    console.print(
        Panel(
            warning_text,
            title="Static-analysis warnings (manual review required)",
            border_style="yellow",
        )
    )


def _compute_diff_text(patch: PatchResult) -> str:
    """Return `patch.unified_diff` or generate a unified diff on the fly."""
    if patch.unified_diff.strip():
        return patch.unified_diff
    return "".join(
        difflib.unified_diff(
            patch.original_code.splitlines(keepends=True),
            patch.updated_code.splitlines(keepends=True),
            fromfile=f"a/{patch.file_path}",
            tofile=f"b/{patch.file_path}",
        )
    )


def _diff_stats(diff_text: str) -> tuple[int, int]:
    """Count added and removed lines in a unified diff string."""
    added = 0
    removed = 0
    for line in diff_text.splitlines():
        if line.startswith("+") and not line.startswith("+++"):
            added += 1
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
    return added, removed


def _render_patch_preview(patches: list[PatchResult]) -> None:
    """Render unified diffs and rule citations for proposed patches."""
    for patch in patches:
        diff_text = _compute_diff_text(patch)
        if not diff_text.strip():
            console.print(f"[dim]{patch.file_path}: no changes needed.[/dim]")
            continue
        added, removed = _diff_stats(diff_text)
        cited = ", ".join(patch.rule_ids_cited) or "N/A"
        header = f"{patch.file_path} | Rules: {cited} | +{added}/-{removed}"
        console.print(Panel(Syntax(diff_text, "diff", theme="ansi_dark"), title=header))
        if patch.explanation:
            console.print(f"  [dim]Why:[/dim] {patch.explanation}")


def _restore_snapshots(root: Path, snapshots: dict[str, str]) -> None:
    """Restore original file contents on disk."""
    for rel_path, content in snapshots.items():
        (root / rel_path).write_text(content, encoding="utf-8")


@app.command()
def init(
    repo: Path = typer.Option(Path("."), "--repo", help="Target repository directory."),
    provider: str = typer.Option(
        "gemini", "--provider", help="LLM provider: gemini, openai, or local."
    ),
    model: str = typer.Option(
        "",
        "--model",
        help="Default model name (or set GEMINI_MODEL / OPENAI_MODEL / LOCAL_LLM_MODEL).",
    ),
    test_cmd: str = typer.Option("", "--test-cmd", help="Custom test command (default: pytest)."),
    force: bool = typer.Option(False, "--force", help="Overwrite existing .patchpilot.toml."),
) -> None:
    """Initialize `.patchpilot.toml` and verify API keys and Git readiness."""
    root = repo.resolve()
    if not root.exists():
        console.print(f"[red]Repository path not found:[/red] {root}")
        raise typer.Exit(code=1)

    _load_dotenv_if_present(root)

    normalized_provider = provider.strip().lower()
    resolved_model = model.strip()
    if not resolved_model:
        if normalized_provider == "gemini":
            resolved_model = os.getenv("GEMINI_MODEL", "").strip() or "gemini-3.5-flash-lite"
        elif normalized_provider == "local":
            resolved_model = (
                os.getenv("LOCAL_LLM_MODEL") or os.getenv("OPENAI_MODEL") or ""
            ).strip() or "qwen2.5-coder:7b"
        else:
            resolved_model = os.getenv("OPENAI_MODEL", "").strip() or "gpt-4o-mini"

    cfg = ProjectConfig(
        llm_provider=provider,
        model_name=resolved_model,
        test_command=test_cmd,
        exclude_dirs=list(DEFAULT_EXCLUDE_DIRS),
    )
    try:
        written = _write_config_file(root, cfg, force=force)
        config_status = f"Created {written.name}"
    except FileExistsError as exc:
        config_status = f"Kept existing .patchpilot.toml ({exc})"

    git_status = "Not a Git repo"
    if is_git_repo(str(root)):
        git_status = "Dirty (uncommitted edits)" if has_uncommitted_changes(str(root)) else "Clean"

    table = Table(title="PatchPilot Initialization Summary")
    table.add_column("Check", style="cyan")
    table.add_column("Status", style="white")
    table.add_row("Config File", config_status)
    local_url = (os.getenv("LOCAL_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL") or "").strip()
    table.add_row("GEMINI_API_KEY", "Set" if os.getenv("GEMINI_API_KEY") else "Not set")
    table.add_row("OPENAI_API_KEY", "Set" if os.getenv("OPENAI_API_KEY") else "Not set")
    table.add_row("LOCAL_LLM_BASE_URL", local_url or "Not set")
    table.add_row("GITHUB_TOKEN", "Set" if os.getenv("GITHUB_TOKEN") else "Not set")
    table.add_row("Git Working Tree", git_status)
    console.print(table)


def _resolve_changelog_input(changelog: str, root: Path, is_temporary: bool) -> str:
    """Resolve a repo-relative changelog file inside a cloned temporary repo."""
    stripped = changelog.strip()
    if (
        is_temporary
        and stripped
        and not stripped.startswith(("http://", "https://"))
        and not Path(stripped).is_file()
    ):
        repo_candidate = root / stripped
        if repo_candidate.is_file():
            return str(repo_candidate)
    return changelog


def _print_repo_profile(resolved: ResolvedRepo) -> None:
    """Print detected languages and test runner for remote or non-trivial repos."""
    langs = ", ".join(resolved.profile.languages) or "unknown"
    manifests = ", ".join(resolved.profile.manifests) or "none"
    runner = resolved.profile.suggested_test_command or "pytest"
    source_note = f" (cloned from {resolved.source})" if resolved.is_temporary else ""
    console.print(
        f"[dim]Repository{source_note}: languages={langs} | manifests={manifests} | test={runner}[/dim]"
    )


def _render_dependency_report(report: DependencyDiscoveryReport) -> None:
    """Render manifest dependencies, upstream version gaps, and discovery warnings."""
    if report.advisories:
        table = Table(title="Dependency Intelligence (Stage 0)", show_lines=True)
        table.add_column("Package", style="cyan", no_wrap=True)
        table.add_column("Ecosystem", style="dim", no_wrap=True)
        table.add_column("Declared -> Latest", style="yellow")
        table.add_column("Update", style="magenta", no_wrap=True)
        table.add_column("Used", style="green", no_wrap=True)
        table.add_column("Release Notes", style="white")
        for adv in report.advisories:
            cur = adv.current_spec or adv.current_version or "unpinned"
            lat = adv.latest_version or "?"
            notes_col = adv.changelog_url or ("fetched" if adv.release_notes else "none")
            table.add_row(
                adv.package,
                adv.ecosystem,
                f"{cur} -> {lat}",
                adv.update_type,
                "yes" if adv.is_imported else "no",
                notes_col,
            )
        console.print(table)
    elif report.dependencies:
        console.print(
            f"[dim]Found {len(report.dependencies)} manifest dependencies; none inspected.[/dim]"
        )

    if report.warnings:
        warning_text = Text("\n".join(f"- {w}" for w in report.warnings))
        console.print(
            Panel(
                warning_text,
                title="Dependency discovery notices",
                border_style="yellow",
            )
        )


def _resolve_changelog_or_discover(
    *,
    changelog: str | None,
    root: Path,
    is_temporary: bool,
    silent: bool = False,
) -> tuple[str | None, DependencyDiscoveryReport | None]:
    """Return changelog input from CLI flag or auto-discover from manifests."""
    if changelog and changelog.strip():
        return _resolve_changelog_input(changelog, root, is_temporary), None

    if not silent:
        console.print(
            "[bold cyan][Stage 0: Dependency Intelligence][/bold cyan] "
            "No --changelog provided; scanning manifests and upstream release notes..."
        )
    report = discover_dependency_changelog(root)
    if not silent:
        _render_dependency_report(report)
    synthetic = report.synthetic_changelog.strip()
    return (synthetic or None), report


@app.command()
def graph(
    repo: str = typer.Option(".", "--repo", help="Local repository directory or remote Git URL."),
    symbol: list[str] | None = typer.Option(
        None, "--symbol", help="Symbol(s) to trace blast radius for (repeatable)."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print output as JSON."),
) -> None:
    """Inspect the AST dependency Knowledge Graph in the terminal."""
    try:
        with resolve_repo(repo, shallow=True) as resolved:
            root = resolved.path
            cfg = _load_project_config(root)

            if symbol:
                impact = analyze_impact(
                    str(root), target_symbols=symbol, exclude_dirs=cfg.exclude_dirs
                )
                if json_output:
                    typer.echo(impact.model_dump_json(indent=2))
                    return
                _render_impact_summary(impact)
                _render_impact_warnings(impact)
                return

            dep_graph = build_dependency_graph(str(root), exclude_dirs=cfg.exclude_dirs)
            edges = sorted((str(u), str(v)) for u, v in dep_graph.edges())
            if json_output:
                typer.echo(
                    json.dumps(
                        {"nodes": sorted(str(n) for n in dep_graph.nodes()), "edges": edges},
                        indent=2,
                    )
                )
                return

            tree = Tree(
                f"[bold]Repository Dependency Graph ({len(dep_graph.nodes())} files)[/bold]"
            )
            if edges:
                for caller, callee in edges:
                    tree.add(f"[cyan]{caller}[/cyan] -> [yellow]{callee}[/yellow]")
            else:
                tree.add("[dim]No local import edges found.[/dim]")
            console.print(tree)
            impact = analyze_impact(str(root), target_symbols=[], exclude_dirs=cfg.exclude_dirs)
            _render_impact_warnings(impact)
    except RepoResolutionError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def deps(
    repo: str = typer.Option(".", "--repo", help="Local repository directory or remote Git URL."),
    include_dev: bool = typer.Option(
        False, "--include-dev", help="Also inspect dev/optional dependencies."
    ),
    json_output: bool = typer.Option(False, "--json", help="Print output as JSON."),
) -> None:
    """Inspect dependency manifests and check PyPI/npm for potential breaking updates."""
    try:
        with resolve_repo(repo, shallow=True) as resolved:
            report = discover_dependency_changelog(
                resolved.path, include_dev=include_dev
            )
            if json_output:
                typer.echo(report.model_dump_json(indent=2))
                return
            _print_repo_profile(resolved)
            _render_dependency_report(report)
    except RepoResolutionError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


@app.command()
def scan(
    changelog: str | None = typer.Option(
        None,
        "--changelog",
        help="Changelog path, URL, or raw text. Omit to auto-discover from manifests.",
    ),
    repo: str = typer.Option(".", "--repo", help="Local repository directory or remote Git URL."),
    provider: str | None = typer.Option(
        None, "--provider", help="Override LLM provider (gemini, openai, or local)."
    ),
    model: str | None = typer.Option(None, "--model", help="Override model name."),
    json_output: bool = typer.Option(False, "--json", help="Print output as JSON."),
) -> None:
    """Dry-run Stage 1 & 2: extract rules and map blast radius without editing files."""
    try:
        with resolve_repo(repo, shallow=True) as resolved:
            root = resolved.path
            cfg = _load_project_config(root)
            if provider and provider.strip():
                cfg = cfg.model_copy(update={"llm_provider": provider.strip().lower()})
            if model and model.strip():
                cfg = cfg.model_copy(update={"model_name": model.strip()})

            resolved_changelog, dep_report = _resolve_changelog_or_discover(
                changelog=changelog,
                root=root,
                is_temporary=resolved.is_temporary,
                silent=json_output,
            )
            if resolved_changelog is None:
                if json_output:
                    payload = {
                        "rules": [],
                        "impact": ImpactReport().model_dump(),
                        "profile": {
                            "languages": resolved.profile.languages,
                            "manifests": resolved.profile.manifests,
                            "suggested_test_command": resolved.profile.suggested_test_command,
                        },
                        "dependencies": dep_report.model_dump() if dep_report else None,
                    }
                    typer.echo(json.dumps(payload, indent=2))
                    return
                _print_repo_profile(resolved)
                console.print(
                    "[green]No outdated dependencies or upstream release notes found to analyze.[/green]"
                )
                return

            try:
                extract_fn = _resolve_rule_extractor()
                rules = _invoke_extractor(extract_fn, resolved_changelog, cfg, root)
            except Exception as exc:
                console.print(f"[red]Scan failed:[/red] {exc}")
                raise typer.Exit(code=1) from exc

            symbols = [rule.old_symbol for rule in rules]
            impact = analyze_impact(
                str(root), target_symbols=symbols, exclude_dirs=cfg.exclude_dirs
            )

            if json_output:
                payload = {
                    "rules": [r.model_dump() for r in rules],
                    "impact": impact.model_dump(),
                    "profile": {
                        "languages": resolved.profile.languages,
                        "manifests": resolved.profile.manifests,
                        "suggested_test_command": resolved.profile.suggested_test_command,
                    },
                }
                if dep_report is not None:
                    payload["dependencies"] = dep_report.model_dump()
                typer.echo(json.dumps(payload, indent=2))
                return

            _print_repo_profile(resolved)
            _render_rules_table(rules)
            _render_impact_summary(impact)
            _render_impact_warnings(impact)
    except RepoResolutionError as exc:
        console.print(f"[red]{exc}[/red]")
        raise typer.Exit(code=1) from exc


def execute_migration(
    *,
    repo: Path | str,
    changelog: str | None = None,
    dry_run: bool = False,
    yes: bool = False,
    provider: str | None = None,
    model: str | None = None,
    test_cmd: str | None = None,
    no_test: bool = False,
    create_pr: bool = False,
    base_branch: str | None = None,
    allow_dirty: bool = False,
    sandbox: str | None = None,
    sandbox_image: str | None = None,
    install_deps: bool = False,
    update_manifests: bool = True,
    extract_fn: RuleExtractorFn | None = None,
    analyze_fn: ImpactAnalyzerFn = analyze_impact,
    patch_fn: PatchFileFn | None = None,
    heal_fn: Callable[..., tuple[TestResult, list[PatchResult]]] | None = None,
) -> int:
    """Orchestrate Stages 1-5 on a local folder or remote Git URL."""
    try:
        with resolve_repo(repo, shallow=dry_run) as resolved:
            return _execute_migration_in_resolved_repo(
                resolved=resolved,
                changelog=changelog,
                dry_run=dry_run,
                yes=yes,
                provider=provider,
                model=model,
                test_cmd=test_cmd,
                no_test=no_test,
                create_pr=create_pr,
                base_branch=base_branch,
                allow_dirty=allow_dirty,
                sandbox=sandbox,
                sandbox_image=sandbox_image,
                install_deps=install_deps,
                update_manifests=update_manifests,
                extract_fn=extract_fn,
                analyze_fn=analyze_fn,
                patch_fn=patch_fn,
                heal_fn=heal_fn,
            )
    except RepoResolutionError as exc:
        console.print(f"[red]{exc}[/red]")
        return 1


def _execute_migration_in_resolved_repo(
    *,
    resolved: ResolvedRepo,
    changelog: str | None,
    dry_run: bool = False,
    yes: bool = False,
    provider: str | None = None,
    model: str | None = None,
    test_cmd: str | None = None,
    no_test: bool = False,
    create_pr: bool = False,
    base_branch: str | None = None,
    allow_dirty: bool = False,
    sandbox: str | None = None,
    sandbox_image: str | None = None,
    install_deps: bool = False,
    update_manifests: bool = True,
    extract_fn: RuleExtractorFn | None = None,
    analyze_fn: ImpactAnalyzerFn = analyze_impact,
    patch_fn: PatchFileFn | None = None,
    heal_fn: Callable[..., tuple[TestResult, list[PatchResult]]] | None = None,
) -> int:
    """Run Stages 1-5 inside an already resolved local or cloned repository."""
    root = resolved.path
    if resolved.is_temporary:
        _print_repo_profile(resolved)
        if not dry_run and not create_pr:
            console.print(
                "[yellow]Note: migrating a remote URL without --pr will remove the "
                "temporary clone when finished; pass --pr to publish a Pull Request.[/yellow]"
            )

    cfg = _load_project_config(root)
    if provider and provider.strip():
        cfg = cfg.model_copy(update={"llm_provider": provider.strip().lower()})
    if model and model.strip():
        cfg = cfg.model_copy(update={"model_name": model.strip()})
    effective_test_cmd = test_cmd if test_cmd is not None else (cfg.test_command or None)
    effective_sandbox = sandbox or cfg.sandbox_mode
    effective_sandbox_image = (sandbox_image or cfg.sandbox_image).strip() or cfg.sandbox_image

    if not dry_run and not allow_dirty and is_git_repo(str(root)):
        if has_uncommitted_changes(str(root)):
            console.print(
                "[red]Git working tree has uncommitted changes.[/red] "
                "Commit/stash your work, use --dry-run, or pass --allow-dirty."
            )
            return 1

    resolved_changelog, _dep_report = _resolve_changelog_or_discover(
        changelog=changelog,
        root=root,
        is_temporary=resolved.is_temporary,
    )
    if resolved_changelog is None:
        console.print(
            "[green]No outdated dependencies or upstream release notes found to migrate.[/green]"
        )
        return 0

    extractor = extract_fn or _resolve_rule_extractor()
    patcher = patch_fn or _resolve_patch_file()

    console.print("[bold cyan][Stage 1: Extractor][/bold cyan] Extracting migration rules...")
    rules = _invoke_extractor(extractor, resolved_changelog, cfg, root)
    if not rules:
        console.print("[yellow]No breaking migration rules extracted. Nothing to do.[/yellow]")
        return 0
    _render_rules_table(rules)

    console.print("[bold cyan][Stage 2: Knowledge Graph][/bold cyan] Mapping blast radius...")
    impact = analyze_fn(
        str(root),
        target_symbols=[r.old_symbol for r in rules],
        exclude_dirs=cfg.exclude_dirs,
    )
    _render_impact_summary(impact)

    if not impact.direct_files:
        console.print("[green]No direct calls to deprecated symbols found in repository.[/green]")
        return 0

    console.print("[bold cyan][Stage 3: Editor][/bold cyan] Generating surgical patches...")
    direct_patches: list[PatchResult] = []
    for rel_file in impact.direct_files:
        full_file = root / rel_file
        patch = patcher(str(full_file), rules, error_context=None, config=cfg)
        direct_patches.append(
            PatchResult(
                file_path=rel_file,
                original_code=patch.original_code,
                updated_code=patch.updated_code,
                unified_diff=patch.unified_diff,
                rule_ids_cited=patch.rule_ids_cited,
                explanation=patch.explanation,
            )
        )

    _render_patch_preview(direct_patches)
    manifest_patches: list[PatchResult] = []
    if _dep_report is not None and update_manifests:
        manifest_patches = generate_manifest_patches(root, _dep_report.advisories)
        if manifest_patches:
            _render_patch_preview(manifest_patches)

    changed_direct_patches = [
        p for p in [*direct_patches, *manifest_patches] if p.updated_code != p.original_code
    ]
    if not changed_direct_patches:
        console.print("[green]All flagged files already match the target API.[/green]")
        return 0

    if dry_run:
        console.print("[yellow]Dry run complete. Zero files were modified.[/yellow]")
        return 0

    if not yes and not typer.confirm("Apply these patches and continue?", default=False):
        console.print("[yellow]Aborted by user. Zero files were modified.[/yellow]")
        return 0

    # Snapshot Stage 3 direct targets before touching disk so we can roll back cleanly.
    stage3_snapshots: dict[str, str] = {}
    for patch in changed_direct_patches:
        target = root / patch.file_path
        stage3_snapshots[patch.file_path] = target.read_text(encoding="utf-8")
        target.write_text(patch.updated_code, encoding="utf-8")

    healed_patches: list[PatchResult] = []
    test_result = TestResult(passed=True, exit_code=0)

    if not no_test:
        console.print(
            "[bold cyan][Stage 4: Verifier][/bold cyan] Running test suite & self-healing loop..."
        )

        def patch_with_config(
            file_path: str,
            patch_rules: list[MigrationRule],
            error_context: str | None = None,
            config: ProjectConfig | None = None,
        ) -> PatchResult:
            return patcher(
                file_path,
                patch_rules,
                error_context=error_context,
                config=config or cfg,
            )

        try:
            active_heal_fn = heal_fn or run_and_heal
            with isolated_test_env(
                root, enabled=install_deps and effective_sandbox == "local"
            ) as env_setup:
                if env_setup.installed_steps:
                    console.print(
                        "[dim]Isolated test env ready: "
                        + ", ".join(env_setup.installed_steps)
                        + "[/dim]"
                    )
                for env_warn in env_setup.warnings:
                    console.print(f"[yellow]{env_warn}[/yellow]")

                heal_kwargs: dict[str, Any] = {
                    "impact": impact,
                    "rules": rules,
                    "patch_fn": patch_with_config,
                    "test_command": effective_test_cmd,
                    "max_retries": cfg.max_retries,
                    "sandbox_mode": effective_sandbox,
                }
                sig_params = inspect.signature(active_heal_fn).parameters
                accepts_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig_params.values()
                )
                if "sandbox_image" in sig_params or accepts_kwargs:
                    heal_kwargs["sandbox_image"] = effective_sandbox_image
                if (
                    "python_executable" in sig_params or accepts_kwargs
                ) and env_setup.python_executable is not None:
                    heal_kwargs["python_executable"] = env_setup.python_executable
                test_result, raw_healed = active_heal_fn(str(root), **heal_kwargs)
            healed_patches = [
                PatchResult(
                    file_path=_normalize_repo_rel(p.file_path, root),
                    original_code=p.original_code,
                    updated_code=p.updated_code,
                    unified_diff=p.unified_diff,
                    rule_ids_cited=p.rule_ids_cited,
                    explanation=p.explanation,
                )
                for p in raw_healed
            ]
        except Exception as exc:
            _restore_snapshots(root, stage3_snapshots)
            console.print(f"[red]Verification crashed; rolled back Stage 3 edits:[/red] {exc}")
            return 1

        if not test_result.passed:
            _restore_snapshots(root, stage3_snapshots)
            if test_result.exit_code == 5:
                console.print(
                    "[red]Pytest found no tests in repository (exit code 5). "
                    "Rolled back edits. Add tests or re-run with --no-test.[/red]"
                )
                return 1
            console.print(
                "[red]Tests failed after max retries. Rolled back all edits.[/red]\n"
                f"{test_result.stdout}\n{test_result.stderr}"
            )
            return 1

    all_patches = [*changed_direct_patches, *healed_patches]
    summary = Table(title="Migration Complete")
    summary.add_column("File", style="cyan")
    summary.add_column("Phase", style="yellow")
    summary.add_column("Citations", style="green")
    for p in changed_direct_patches:
        summary.add_row(p.file_path, "Direct Patch", ", ".join(p.rule_ids_cited) or "-")
    for p in healed_patches:
        summary.add_row(p.file_path, "Self-Healed", ", ".join(p.rule_ids_cited) or "traceback")
    console.print(summary)
    console.print("[bold green]Verified: All checks passed.[/bold green]")

    if create_pr:
        console.print("[bold cyan][Stage 5: Git PR][/bold cyan] Creating branch and opening PR...")
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        branch_name = f"patchpilot/migrate-{timestamp}"
        try:
            create_migration_branch(str(root), branch_name)
            changed_files = sorted({p.file_path for p in all_patches})
            sha = commit_changes(
                str(root),
                message="chore: migrate deprecated API calls via PatchPilot",
                files=changed_files,
            )
            console.print(f"  Committed [cyan]{sha}[/cyan] on branch [cyan]{branch_name}[/cyan]")
            pr_body = build_pr_body(rules, impact, all_patches, test_result)
            pr_url = open_pull_request(
                str(root),
                branch_name=branch_name,
                title="PatchPilot: Verified API Migration",
                body=pr_body,
                base_branch=base_branch,
            )
            console.print(f"[bold green]Pull Request opened:[/bold green] {pr_url}")
        except GitPRError as exc:
            console.print(f"[red]Git/PR step failed:[/red] {exc}")
            return 1

    return 0


@app.command()
def migrate(
    changelog: str | None = typer.Option(
        None,
        "--changelog",
        help="Changelog path, URL, or raw text. Omit to auto-discover from manifests.",
    ),
    repo: str = typer.Option(".", "--repo", help="Local repository directory or remote Git URL."),
    dry_run: bool = typer.Option(
        False, "--dry-run", help="Preview diffs in terminal without modifying files."
    ),
    yes: bool = typer.Option(False, "--yes", "-y", help="Skip confirmation prompt."),
    provider: str | None = typer.Option(
        None, "--provider", help="Override LLM provider (gemini, openai, or local)."
    ),
    model: str | None = typer.Option(None, "--model", help="Override model name."),
    test_cmd: str | None = typer.Option(
        None, "--test-cmd", help="Override test command from .patchpilot.toml."
    ),
    no_test: bool = typer.Option(False, "--no-test", help="Skip Stage 4 test verification."),
    pr: bool = typer.Option(False, "--pr", help="Commit and open a GitHub Pull Request."),
    base: str | None = typer.Option(
        None, "--base", help="Base branch for the Pull Request when --pr is set."
    ),
    allow_dirty: bool = typer.Option(
        False, "--allow-dirty", help="Allow running with uncommitted Git changes."
    ),
    sandbox: str | None = typer.Option(
        None, "--sandbox", help="Test sandbox mode: local or docker."
    ),
    sandbox_image: str | None = typer.Option(
        None, "--sandbox-image", help="Docker image used when --sandbox docker is active."
    ),
    install_deps: bool = typer.Option(
        False,
        "--install-deps",
        help="Install repo dependencies in an isolated temp env before running tests.",
    ),
    update_manifests: bool = typer.Option(
        True,
        "--update-manifests/--no-update-manifests",
        help="Update outdated manifest versions when running auto-discovered migrations.",
    ),
) -> None:
    """Run the full PatchPilot migration pipeline on a repository."""
    try:
        code = execute_migration(
            repo=repo,
            changelog=changelog,
            dry_run=dry_run,
            yes=yes,
            provider=provider,
            model=model,
            test_cmd=test_cmd,
            no_test=no_test,
            create_pr=pr,
            base_branch=base,
            allow_dirty=allow_dirty,
            sandbox=sandbox,
            sandbox_image=sandbox_image,
            install_deps=install_deps,
            update_manifests=update_manifests,
        )
    except Exception as exc:
        console.print(f"[red]Migration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if code != 0:
        raise typer.Exit(code=code)


def _render_benchmark_summary(summary: BenchmarkSummary) -> None:
    """Display per-case and aggregate benchmark metrics in a Rich table."""
    table = Table(
        title=f"PatchPilot Benchmark Scorecard ({summary.mode}: {summary.provider}/{summary.model_name})",
        show_lines=True,
    )
    table.add_column("Case", style="cyan", no_wrap=True)
    table.add_column("Status", style="bold", no_wrap=True)
    table.add_column("Blast Precision", justify="right")
    table.add_column("Blast Recall", justify="right")
    table.add_column("Blast F1", justify="right")
    table.add_column("Healed", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Duration (s)", justify="right")

    for res in summary.results:
        status = "[green]PASS[/green]" if res.passed else "[red]FAIL[/red]"
        table.add_row(
            res.case_id,
            status,
            f"{res.blast_radius.precision:.2f}",
            f"{res.blast_radius.recall:.2f}",
            f"{res.blast_radius.f1:.2f}",
            str(res.healed_files),
            str(res.llm_usage.total_tokens),
            f"{res.duration_seconds:.2f}",
        )
    console.print(table)
    console.print(
        f"[bold]Pass Rate:[/bold] {summary.passed_cases}/{summary.total_cases} "
        f"({summary.pass_rate * 100:.1f}%) | "
        f"[bold]Avg Blast F1:[/bold] {summary.avg_blast_radius_f1:.3f} | "
        f"[bold]Tokens:[/bold] {summary.total_tokens} | "
        f"[bold]Total Time:[/bold] {summary.total_duration_seconds:.2f}s | "
        f"[bold]Est. Cost:[/bold] ${summary.total_cost_usd:.6f}"
    )


@app.command()
def benchmark(
    case: list[str] | None = typer.Option(
        None, "--case", help="Benchmark case ID(s) to run (repeatable)."
    ),
    suite: Path | None = typer.Option(
        None, "--suite", help="Optional path to custom benchmark JSON suite."
    ),
    provider: str | None = typer.Option(
        None, "--provider", help="Override LLM provider (gemini, openai, or local)."
    ),
    model: str | None = typer.Option(None, "--model", help="Override model name."),
    simulate: bool = typer.Option(
        False,
        "--simulate",
        help="Run with deterministic offline oracle rules/patches (verifies AST, healing, and pytest without LLM calls).",
    ),
    output: Path | None = typer.Option(
        None,
        "--output",
        help="Save JSON + Markdown scorecard reports to this path (e.g. .patchpilot/benchmark.json).",
    ),
    json_output: bool = typer.Option(False, "--json", help="Print scorecard JSON."),
) -> None:
    """Run standardized migration benchmarks and report pass rate, accuracy, latency, and token cost."""
    cwd = Path.cwd()
    _load_dotenv_if_present(cwd)
    cfg = _load_project_config(cwd)
    if provider and provider.strip():
        cfg = cfg.model_copy(update={"llm_provider": provider.strip().lower()})
    if model and model.strip():
        cfg = cfg.model_copy(update={"model_name": model.strip()})

    custom_cases = None
    if suite is not None:
        if not suite.is_file():
            console.print(f"[red]Benchmark suite file not found:[/red] {suite}")
            raise typer.Exit(code=1)
        custom_cases = load_custom_benchmark_cases(suite)

    try:
        summary = run_benchmark_suite(
            cases=custom_cases,
            case_ids=case,
            config=cfg,
            simulate=simulate,
        )
    except ValueError as exc:
        console.print(f"[red]Benchmark configuration error:[/red] {exc}")
        raise typer.Exit(code=1) from exc

    if output is not None:
        json_file, md_file = save_benchmark_report(summary, output)
        if not json_output:
            console.print(f"[dim]Saved benchmark report: {json_file} and {md_file}[/dim]")

    if json_output:
        typer.echo(summary.model_dump_json(indent=2))
    else:
        _render_benchmark_summary(summary)

    if summary.passed_cases != summary.total_cases:
        raise typer.Exit(code=1)


@app.command()
def ui() -> None:
    """Launch the optional Streamlit visual dashboard."""
    ui_app = Path(__file__).resolve().parent / "ui" / "app.py"
    if not ui_app.is_file():
        console.print(
            "[yellow]Streamlit dashboard (`src/patchpilot/ui/app.py`) is not installed yet.[/yellow]"
        )
        raise typer.Exit(code=1)

    if find_spec("streamlit") is None:
        console.print(
            '[yellow]Streamlit is not installed.[/yellow] Install it with: `pip install -e ".[ui]"`'
        )
        raise typer.Exit(code=1)

    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ui_app),
            "--client.toolbarMode=minimal",
            "--theme.base=light",
            "--theme.primaryColor=#465c32",
            "--theme.backgroundColor=#f6f5ef",
            "--theme.secondaryBackgroundColor=#ffffff",
            "--theme.textColor=#1f241d",
            "--theme.borderColor=#dfe3d8",
        ],
    )
    if completed.returncode != 0:
        raise typer.Exit(code=completed.returncode)


if __name__ == "__main__":
    app()
