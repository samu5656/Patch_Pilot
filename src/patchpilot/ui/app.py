"""Streamlit dashboard for inspecting and running PatchPilot migrations.

The dashboard only coordinates the existing pipeline modules. Rule extraction,
dependency analysis, editing, and test execution remain in their backend stages.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import streamlit as st
except ImportError:  # Keep the core package importable without the optional UI extra.
    st = None  # type: ignore[assignment]


def _graphviz_source(impact: Any) -> str:
    """Build Graphviz DOT using impact results and all dependency edges."""
    direct = set(impact.direct_files)
    downstream = set(impact.downstream_files)
    nodes = set(direct) | downstream
    for source, target in impact.graph_edges:
        nodes.update((source, target))

    def quote(value: str) -> str:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = ["digraph PatchPilot {", "  rankdir=LR;", "  graph [bgcolor=\"transparent\"];"]
    lines.append('  node [shape=box, style="rounded,filled", fontname="sans-serif"];')
    for node in sorted(nodes):
        if node in direct:
            color, fill = "#b45309", "#fef3c7"  # Direct: amber/yellow.
        elif node in downstream:
            color, fill = "#1d4ed8", "#dbeafe"  # Downstream: blue.
        else:
            color, fill = "#6b7280", "#e5e7eb"  # Unchanged: gray.
        lines.append(
            f"  {quote(node)} [label={quote(node)}, color={quote(color)}, "
            f"fillcolor={quote(fill)}];"
        )
    for source, target in sorted(impact.graph_edges):
        lines.append(f"  {quote(source)} -> {quote(target)};")
    lines.append("}")
    return "\n".join(lines)


def _render_results(results: list[Any]) -> None:
    """Show generated edits as readable diffs and side-by-side file previews."""
    for index, patch in enumerate(results, start=1):
        st.subheader(f"{index}. {Path(patch.file_path).name}")
        st.caption(patch.explanation or "No explanation was provided.")
        if patch.rule_ids_cited:
            st.caption("Rules: " + ", ".join(patch.rule_ids_cited))
        left, right = st.columns(2)
        with left:
            st.markdown("**Before**")
            st.code(patch.original_code, language="python")
        with right:
            st.markdown("**After**")
            st.code(patch.updated_code, language="python")
        with st.expander("Unified diff"):
            st.code(patch.unified_diff or "No changes", language="diff")


def _render_impact(impact: Any) -> None:
    """Display blast radius summary and color-coded dependency graph."""
    direct_col, downstream_col, tests_col = st.columns(3)
    direct_col.metric("Direct files", len(impact.direct_files))
    downstream_col.metric("Downstream files", len(impact.downstream_files))
    tests_col.metric("Related test files", len(impact.test_files))
    with st.expander("Knowledge Graph", expanded=True):
        st.markdown(
            "**Direct target (yellow)** &nbsp;&nbsp; **Downstream (blue)** "
            "&nbsp;&nbsp; **Untouched (gray)**",
        )
        st.graphviz_chart(_graphviz_source(impact), use_container_width=True)
    if impact.symbol_locations:
        st.dataframe(
            [
                {"File": file_path, "Call lines": ", ".join(map(str, lines))}
                for file_path, lines in impact.symbol_locations.items()
            ],
            use_container_width=True,
            hide_index=True,
        )


def _run_pipeline(
    repo_path: str,
    changelog: str,
    *,
    update_manifests: bool = True,
) -> None:
    """Run extraction, impact analysis, and patch generation through backend APIs."""
    from patchpilot.code_editor import patch_file
    from patchpilot.code_graph import analyze_impact
    from patchpilot.config import load_config
    from patchpilot.dependency_scanner import (
        discover_dependency_changelog,
        generate_manifest_patches,
    )
    from patchpilot.repo_resolver import (
        cleanup_temp_dir,
        clone_remote_repo,
        detect_project_profile,
        is_remote_repo_url,
    )
    from patchpilot.rule_extractor import extract_rules

    previous_temp = st.session_state.pop("patchpilot_temp_dir", None)
    if previous_temp:
        cleanup_temp_dir(Path(previous_temp))

    cleaned_repo = repo_path.strip()
    if not cleaned_repo:
        raise ValueError("Enter a repository folder path or Git URL.")

    if is_remote_repo_url(cleaned_repo):
        with st.status(f"Cloning {cleaned_repo}...", expanded=True) as status:
            root = clone_remote_repo(cleaned_repo)
            st.session_state["patchpilot_temp_dir"] = str(root.parent)
            status.update(label="Repository cloned.", state="complete")
        profile = detect_project_profile(root)
    else:
        root = Path(cleaned_repo).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Repository folder does not exist: {root}")
        profile = detect_project_profile(root)

    dependency_report = None
    changelog_input = changelog.strip()
    if not changelog_input:
        with st.status(
            "Scanning dependency manifests and upstream release notes...",
            expanded=True,
        ) as status:
            dependency_report = discover_dependency_changelog(root)
            status.update(
                label=f"Scanned {len(dependency_report.advisories)} dependency(ies).",
                state="complete",
            )
        changelog_input = dependency_report.synthetic_changelog.strip()
        if not changelog_input:
            st.session_state["patchpilot_run"] = {
                "repo_path": str(root),
                "rules": [],
                "impact": None,
                "patches": [],
                "config": load_config(root),
                "profile": profile,
                "dependency_report": dependency_report,
            }
            st.info(
                "No outdated dependencies with upstream release notes were detected."
            )
            return
    elif (
        is_remote_repo_url(cleaned_repo)
        and not changelog_input.startswith(("http://", "https://"))
        and not Path(changelog_input).is_file()
        and (root / changelog_input).is_file()
    ):
        changelog_input = str(root / changelog_input)

    config = load_config(root)
    with st.status("Extracting migration rules...", expanded=True) as status:
        rules = extract_rules(changelog_input, config=config, repo_path=root)
        status.update(label=f"Extracted {len(rules)} migration rule(s).", state="complete")
    if not rules:
        st.warning("No migration rules were found in this changelog.")
        return

    with st.status("Building the Knowledge Graph...", expanded=True) as status:
        impact = analyze_impact(
            str(root),
            [rule.old_symbol for rule in rules],
            exclude_dirs=config.exclude_dirs,
        )
        status.update(label="Knowledge Graph ready.", state="complete")

    candidate_files = list(dict.fromkeys(impact.direct_files + impact.downstream_files))
    patches = []
    with st.status("Preparing patch previews...", expanded=True) as status:
        for relative_path in candidate_files:
            patches.append(
                patch_file(str(root / relative_path), rules, config=config)
            )
        if dependency_report is not None and update_manifests:
            manifest_patches = generate_manifest_patches(
                root, dependency_report.advisories
            )
            for mp in manifest_patches:
                patches.append(
                    mp.model_copy(update={"file_path": str(root / mp.file_path)})
                )
        status.update(label=f"Prepared {len(patches)} patch preview(s).", state="complete")

    st.session_state["patchpilot_run"] = {
        "repo_path": str(root),
        "rules": rules,
        "impact": impact,
        "patches": patches,
        "config": config,
        "profile": profile,
        "dependency_report": dependency_report,
    }


def _apply_and_verify(run: dict[str, Any], *, install_deps: bool = False) -> None:
    """Apply approved previews, run the healing stage, and restore on failure."""
    from patchpilot.code_editor import apply_patch, patch_file, restore_files, snapshot_files
    from patchpilot.env_manager import isolated_test_env
    from patchpilot.test_runner import run_and_heal

    root = Path(run["repo_path"])
    patches = run["patches"]
    snapshots = snapshot_files([patch.file_path for patch in patches])
    try:
        for patch in patches:
            apply_patch(patch)

        def patch_with_project_config(
            file_path: str, rules: list[Any], error_context: str | None = None
        ) -> Any:
            return patch_file(
                file_path,
                rules,
                error_context=error_context,
                config=run["config"],
            )

        with st.status("Running tests and healing connected failures...", expanded=True) as status:
            with isolated_test_env(
                root,
                enabled=install_deps and run["config"].sandbox_mode == "local",
            ) as env_setup:
                result, healed = run_and_heal(
                    repo_path=str(root),
                    impact=run["impact"],
                    rules=run["rules"],
                    patch_fn=patch_with_project_config,
                    test_command=run["config"].test_command or None,
                    max_retries=run["config"].max_retries,
                    sandbox_mode=run["config"].sandbox_mode,
                    sandbox_image=run["config"].sandbox_image,
                    python_executable=env_setup.python_executable,
                )
            status.update(
                label=("Tests passed." if result.passed else "Tests failed; restoring previewed files."),
                state="complete" if result.passed else "error",
            )
        if not result.passed:
            restore_files(snapshots)
            st.error(f"Tests failed (exit code {result.exit_code}). Changes were restored.")
            if result.stderr:
                st.code(result.stderr, language="text")
            if result.stdout:
                st.code(result.stdout, language="text")
            return

        st.success("Tests passed. The approved migration is applied.")
        if healed:
            st.info(f"The self-healing stage added {len(healed)} patch(es).")
            _render_results(healed)
        if result.stdout:
            with st.expander("Test output"):
                st.code(result.stdout, language="text")

        all_patches = [*patches, *healed]
        rel_files = sorted(
            {
                (
                    Path(p.file_path).resolve().relative_to(root).as_posix()
                    if Path(p.file_path).is_absolute()
                    else Path(p.file_path).as_posix()
                )
                for p in all_patches
            }
        )
        st.session_state["patchpilot_verified"] = {
            "repo_path": str(root),
            "rules": run["rules"],
            "impact": run["impact"],
            "patches": all_patches,
            "changed_files": rel_files,
            "test_result": result,
        }
    except Exception:
        restore_files(snapshots)
        raise


def _publish_pr(
    verified: dict[str, Any],
    pr_title: str,
    base_branch: str,
) -> str:
    """Create a migration branch, commit verified edits, and open a GitHub PR."""
    from patchpilot.config import load_env_files
    from patchpilot.git_pr import (
        build_pr_body,
        commit_changes,
        create_migration_branch,
        open_pull_request,
    )

    root = Path(verified["repo_path"])
    load_env_files(root)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    branch_name = f"patchpilot/migrate-{timestamp}"

    create_migration_branch(str(root), branch_name)
    commit_changes(
        str(root),
        message="chore: migrate deprecated API calls via PatchPilot",
        files=verified["changed_files"],
    )
    pr_body = build_pr_body(
        verified["rules"],
        verified["impact"],
        verified["patches"],
        verified["test_result"],
    )
    return open_pull_request(
        str(root),
        branch_name=branch_name,
        title=pr_title.strip() or "PatchPilot: Verified API Migration",
        body=pr_body,
        base_branch=base_branch.strip() or None,
    )


def main() -> None:
    """Render the PatchPilot dashboard."""
    if st is None:
        raise RuntimeError(
            "The dashboard requires the optional UI dependencies. Install them with: "
            "pip install 'patchpilot[ui]'"
        )

    st.set_page_config(page_title="PatchPilot", layout="wide")
    st.title("PatchPilot")
    st.caption("Review a migration's impact, inspect the proposed edits, then verify them with tests.")

    with st.form("patchpilot_inputs"):
        repo_path = st.text_input(
            "Repository folder or Git URL",
            value=str(Path.cwd()),
            help="Enter a local repository path or remote Git URL (e.g. https://github.com/org/repo).",
        )
        changelog = st.text_area(
            "Changelog URL, file path, or text (optional)",
            height=180,
            placeholder="Leave blank to auto-scan requirements.txt / pyproject.toml / package.json, or paste release notes...",
        )
        update_manifests = st.checkbox(
            "Update dependency manifests (requirements.txt / pyproject.toml / package.json) during auto-discovery",
            value=True,
        )
        submitted = st.form_submit_button("Run PatchPilot", type="primary")

    if submitted:
        st.session_state.pop("patchpilot_run", None)
        st.session_state.pop("patchpilot_verified", None)
        st.session_state.pop("patchpilot_pr_url", None)
        try:
            _run_pipeline(repo_path, changelog, update_manifests=update_manifests)
        except Exception as exc:
            st.error(str(exc))

    run = st.session_state.get("patchpilot_run")
    if run:
        st.header("Migration review")
        dep_report = run.get("dependency_report")
        if dep_report and dep_report.advisories:
            st.subheader("Dependency intelligence (Stage 0)")
            st.dataframe(
                [
                    {
                        "Package": adv.package,
                        "Ecosystem": adv.ecosystem,
                        "Declared": adv.current_spec or adv.current_version or "unpinned",
                        "Latest": adv.latest_version or "?",
                        "Update": adv.update_type,
                        "Used in Repo": adv.is_imported,
                        "Changelog": adv.changelog_url or "",
                    }
                    for adv in dep_report.advisories
                ],
                use_container_width=True,
                hide_index=True,
            )
        if run["rules"]:
            st.subheader("Extracted rules")
            st.dataframe(
                [rule.model_dump() for rule in run["rules"]],
                use_container_width=True,
                hide_index=True,
            )
        if run["impact"] is not None:
            st.subheader("Impact")
            _render_impact(run["impact"])
            st.subheader("Proposed changes")
            if run["patches"]:
                _render_results(run["patches"])
                install_deps = st.checkbox(
                    "Install repo dependencies in an isolated temporary environment before running tests",
                    value=False,
                )
                st.warning("Applying these previews writes files in the selected repository.")
                if st.button("Apply patches and run tests", type="primary"):
                    try:
                        _apply_and_verify(run, install_deps=install_deps)
                    except Exception as exc:
                        st.error(f"Migration could not be completed: {exc}")
            else:
                st.info("No direct or downstream Python files were identified for patching.")

    verified = st.session_state.get("patchpilot_verified")
    if verified:
        st.divider()
        st.subheader("Open GitHub Pull Request")
        pr_title = st.text_input(
            "Pull Request title",
            value="PatchPilot: Verified API Migration",
        )
        base_branch = st.text_input(
            "Base branch (leave blank to auto-detect)",
            value="main",
        )
        if st.button("Create Branch & Open GitHub PR", type="primary"):
            try:
                pr_url = _publish_pr(verified, pr_title=pr_title, base_branch=base_branch)
                st.session_state["patchpilot_pr_url"] = pr_url
            except Exception as exc:
                st.error(f"Could not open Pull Request: {exc}")

        pr_url = st.session_state.get("patchpilot_pr_url")
        if pr_url:
            st.success(f"Pull Request created: {pr_url}")
            st.markdown(f"[View Pull Request on GitHub]({pr_url})")


if __name__ == "__main__":
    main()
