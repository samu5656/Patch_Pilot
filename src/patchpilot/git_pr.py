"""Git branching, committing, and optional GitHub Pull Request automation."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

from patchpilot.models import ImpactReport, MigrationRule, PatchResult, TestResult


class GitPRError(RuntimeError):
    """Raised when a Git or GitHub PR operation fails."""


def _run_git(repo_path: Path, args: list[str]) -> str:
    """Execute a git command in `repo_path` and return stripped stdout."""
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_path,
        capture_output=True,
        text=True,
    )
    if completed.returncode != 0:
        err = completed.stderr.strip() or completed.stdout.strip()
        raise GitPRError(f"git {' '.join(args)} failed: {err}")
    return completed.stdout.strip()


def is_git_repo(repo_path: str) -> bool:
    """Return True if `repo_path` is inside a Git working tree."""
    root = Path(repo_path).resolve()
    if not root.exists():
        return False
    completed = subprocess.run(
        ["git", "rev-parse", "--is-inside-work-tree"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    return completed.returncode == 0 and completed.stdout.strip() == "true"


def has_uncommitted_changes(repo_path: str) -> bool:
    """Return True if `repo_path` has staged, unstaged, or untracked changes."""
    root = Path(repo_path).resolve()
    status = _run_git(root, ["status", "--porcelain", "--", "."])
    return bool(status.strip())


def get_current_branch(repo_path: str) -> str:
    """Return the active Git branch name (or HEAD commit SHA if detached)."""
    root = Path(repo_path).resolve()
    if not is_git_repo(str(root)):
        raise GitPRError(f"Not a Git repository: {root}")
    return _run_git(root, ["rev-parse", "--abbrev-ref", "HEAD"])


def parse_github_repo_slug(remote_url: str) -> str | None:
    """Extract `owner/repo` from HTTPS or SSH GitHub remote URLs."""
    cleaned = remote_url.strip()
    patterns = [
        re.compile(r"github\.com[:/]([^/]+/[^/]+?)(?:\.git)?$"),
    ]
    for pattern in patterns:
        match = pattern.search(cleaned)
        if match:
            return match.group(1)
    return None


def create_migration_branch(repo_path: str, branch_name: str) -> str:
    """Create and check out a new Git branch for the migration."""
    root = Path(repo_path).resolve()
    if not is_git_repo(str(root)):
        raise GitPRError(f"Not a Git repository: {root}")
    _run_git(root, ["checkout", "-b", branch_name])
    return branch_name


def commit_changes(
    repo_path: str,
    message: str,
    files: list[str] | None = None,
) -> str:
    """Stage modified files and create a Git commit, returning the short SHA."""
    root = Path(repo_path).resolve()
    if not is_git_repo(str(root)):
        raise GitPRError(f"Not a Git repository: {root}")

    if files:
        _run_git(root, ["add", "--", *files])
    else:
        _run_git(root, ["add", "-A"])

    diff_check = subprocess.run(
        ["git", "diff", "--cached", "--quiet"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if diff_check.returncode == 0:
        raise GitPRError("No staged changes to commit.")

    _run_git(root, ["commit", "-m", message])
    return _run_git(root, ["rev-parse", "--short", "HEAD"])


def build_pr_body(
    rules: list[MigrationRule],
    impact: ImpactReport,
    patches: list[PatchResult],
    test_result: TestResult,
) -> str:
    """Build a Markdown Pull Request summary with citations and test verification."""
    lines = [
        "## PatchPilot Automated API Migration",
        "",
        "### Applied Migration Rules",
        "| Rule ID | Deprecated Symbol | Replacement | Citation |",
        "| :--- | :--- | :--- | :--- |",
    ]
    for rule in rules:
        quote = rule.source_quote.replace("\n", " ").replace("|", "\\|")
        lines.append(
            f"| `{rule.rule_id}` | `{rule.old_symbol}` | `{rule.new_symbol}` | {quote} |"
        )

    lines.extend(
        [
            "",
            "### Blast Radius & Edited Files",
            f"- **Direct Targets:** {', '.join(f'`{f}`' for f in impact.direct_files) or 'None'}",
            f"- **Downstream Checked:** {', '.join(f'`{f}`' for f in impact.downstream_files) or 'None'}",
            f"- **Files Patched ({len(patches)}):**",
        ]
    )
    for patch in patches:
        cited = ", ".join(patch.rule_ids_cited) or "self-heal"
        lines.append(f"  - `{patch.file_path}` ({cited}): {patch.explanation}")

    status_badge = "PASSED" if test_result.passed else f"FAILED (exit {test_result.exit_code})"
    lines.extend(
        [
            "",
            "### Verification",
            f"- **Test Status:** `{status_badge}`",
        ]
    )
    return "\n".join(lines)


def _detect_base_branch(root: Path) -> str:
    """Detect default base branch from origin/HEAD or fall back to `main`."""
    completed = subprocess.run(
        ["git", "symbolic-ref", "refs/remotes/origin/HEAD"],
        cwd=root,
        capture_output=True,
        text=True,
    )
    if completed.returncode == 0 and completed.stdout.strip():
        return completed.stdout.strip().rsplit("/", maxsplit=1)[-1]
    return "main"


def open_pull_request(
    repo_path: str,
    branch_name: str,
    title: str,
    body: str,
    base_branch: str | None = None,
) -> str:
    """Push `branch_name` to `origin` and open a GitHub Pull Request, returning its URL."""
    root = Path(repo_path).resolve()
    if not is_git_repo(str(root)):
        raise GitPRError(f"Not a Git repository: {root}")

    try:
        remote_url = _run_git(root, ["remote", "get-url", "origin"])
    except GitPRError as exc:
        raise GitPRError(
            "No 'origin' remote configured. Add a GitHub remote before using --pr."
        ) from exc

    resolved_base = base_branch or _detect_base_branch(root)
    _run_git(root, ["push", "-u", "origin", branch_name])

    from patchpilot.config import _is_placeholder_secret

    token = os.getenv("GITHUB_TOKEN", "").strip()
    if token and not _is_placeholder_secret(token):
        slug = parse_github_repo_slug(remote_url)
        if not slug:
            raise GitPRError(
                f"Could not parse GitHub owner/repo from remote URL: {remote_url}"
            )
        from github import Auth, Github, GithubException

        client = Github(auth=Auth.Token(token))
        repo = client.get_repo(slug)
        try:
            pr = repo.create_pull(
                title=title,
                body=body,
                head=branch_name,
                base=resolved_base,
            )
            return pr.html_url
        except GithubException as exc:
            if exc.status == 422 and "already exists" in str(exc).lower():
                owner = slug.split("/", maxsplit=1)[0]
                existing = list(
                    repo.get_pulls(
                        state="open",
                        head=f"{owner}:{branch_name}",
                        base=resolved_base,
                    )
                )
                if existing:
                    return existing[0].html_url
            raise

    if shutil.which("gh"):
        completed = subprocess.run(
            [
                "gh",
                "pr",
                "create",
                "--title",
                title,
                "--body",
                body,
                "--head",
                branch_name,
                "--base",
                resolved_base,
            ],
            cwd=root,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            err_msg = completed.stderr.strip() or completed.stdout.strip()
            if "already exists" in err_msg.lower():
                view = subprocess.run(
                    ["gh", "pr", "view", branch_name, "--json", "url", "-q", ".url"],
                    cwd=root,
                    capture_output=True,
                    text=True,
                )
                if view.returncode == 0 and view.stdout.strip():
                    return view.stdout.strip()
            raise GitPRError(f"gh pr create failed: {err_msg}")
        return completed.stdout.strip()

    raise GitPRError(
        "Cannot open GitHub PR: set GITHUB_TOKEN or install/authenticate the `gh` CLI."
    )
