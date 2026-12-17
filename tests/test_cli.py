"""Unit and integration tests for `patchpilot.cli` and `patchpilot.git_pr`."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.git_pr import (
    GitPRError,
    build_pr_body,
    commit_changes,
    create_migration_branch,
    get_current_branch,
    has_uncommitted_changes,
    open_pull_request,
    parse_github_repo_slug,
)
from patchpilot.models import ImpactReport, MigrationRule, PatchResult, ProjectConfig
from patchpilot.models import TestResult as RunnerTestResult

runner = CliRunner()
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"

SAMPLE_RULE = MigrationRule(
    rule_id="RULE-001",
    old_symbol="charge_card",
    new_symbol="create_payment",
    transformation_logic="Replace charge_card(amount) with create_payment(amount_cents=..., currency='USD').",
    source_quote="charge_card(amount) has been removed in v2.0.0",
)


def _init_clean_git(repo: Path) -> None:
    """Initialize a clean Git repository so parent directories' .git cannot interfere."""
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Dev"],
        cwd=repo,
        check=True,
        capture_output=True,
    )
    subprocess.run(["git", "add", "."], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo, check=True, capture_output=True)


def _copy_sample_repo(tmp_path: Path, init_git: bool = False) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    if init_git:
        _init_clean_git(repo)
    return repo


def _fake_extractor(
    changelog_source: str, config: ProjectConfig | None = None
) -> list[MigrationRule]:
    return [SAMPLE_RULE]


def _fake_patcher(
    file_path: str,
    rules: list[MigrationRule],
    error_context: str | None = None,
    config: ProjectConfig | None = None,
) -> PatchResult:
    path = Path(file_path)
    original = path.read_text(encoding="utf-8")
    if path.name == "payment.py":
        updated = (
            "from __future__ import annotations\n\n"
            "from fake_sdk import create_payment\n\n\n"
            "def process_order_payment(amount: float) -> dict[str, str]:\n"
            '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n'
        )
        explanation = "Migrated charge_card to create_payment."
    elif path.name == "checkout.py" and error_context:
        updated = original.replace(
            "if payment_ok is True:",
            'if isinstance(payment_ok, dict) and payment_ok.get("status") == "ok":',
        )
        explanation = "Updated checkout status check for v2 dict return."
    else:
        updated = original
        explanation = "No change needed."

    return PatchResult(
        file_path=file_path,
        original_code=original,
        updated_code=updated,
        rule_ids_cited=[r.rule_id for r in rules],
        explanation=explanation,
    )


def test_cli_help_lists_all_subcommands() -> None:
    result = runner.invoke(app, ["--help"])
    assert result.exit_code == 0
    for cmd in ("init", "scan", "migrate", "graph", "ui"):
        assert cmd in result.stdout


def test_cli_init_creates_config_file(tmp_path: Path) -> None:
    result = runner.invoke(app, ["init", "--repo", str(tmp_path), "--provider", "openai"])
    assert result.exit_code == 0

    toml_file = tmp_path / ".patchpilot.toml"
    assert toml_file.is_file()
    content = toml_file.read_text(encoding="utf-8")
    assert 'llm_provider = "openai"' in content


def test_cli_graph_outputs_json_for_sample_repo() -> None:
    result = runner.invoke(
        app,
        ["graph", "--repo", str(SAMPLE_REPO), "--symbol", "charge_card", "--json"],
    )
    assert result.exit_code == 0
    data = json.loads(result.stdout)
    assert data["direct_files"] == ["payment.py"]
    assert data["downstream_files"] == ["checkout.py"]


def test_cli_scan_outputs_rules_and_impact_without_editing(monkeypatch) -> None:
    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)

    result = runner.invoke(
        app,
        [
            "scan",
            "--changelog",
            str(SAMPLE_REPO / "changelog.txt"),
            "--repo",
            str(SAMPLE_REPO),
            "--json",
        ],
    )
    assert result.exit_code == 0
    payload = json.loads(result.stdout)
    assert payload["rules"][0]["old_symbol"] == "charge_card"
    assert payload["impact"]["direct_files"] == ["payment.py"]
    assert payload["impact"]["downstream_files"] == ["checkout.py"]


def test_cli_migrate_dry_run_does_not_modify_files(tmp_path: Path, monkeypatch) -> None:
    repo = _copy_sample_repo(tmp_path)
    original_payment = (repo / "payment.py").read_text(encoding="utf-8")

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: _fake_patcher)

    result = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--dry-run",
        ],
    )
    assert result.exit_code == 0
    assert "Dry run complete" in result.stdout
    assert "create_payment" in result.stdout
    assert (repo / "payment.py").read_text(encoding="utf-8") == original_payment


def test_cli_migrate_end_to_end_heals_downstream_and_passes(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _copy_sample_repo(tmp_path, init_git=True)

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: _fake_patcher)

    result = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
        ],
    )
    assert result.exit_code == 0
    assert "Verified: All checks passed." in result.stdout
    assert "create_payment" in (repo / "payment.py").read_text(encoding="utf-8")
    assert 'payment_ok.get("status") == "ok"' in (repo / "checkout.py").read_text(
        encoding="utf-8"
    )


def test_cli_migrate_rolls_back_stage3_on_verification_failure(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _copy_sample_repo(tmp_path, init_git=True)
    original_payment = (repo / "payment.py").read_text(encoding="utf-8")
    original_checkout = (repo / "checkout.py").read_text(encoding="utf-8")

    def failing_patcher(
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult:
        # Patches payment.py cleanly, but refuses to heal checkout.py so pytest fails.
        if Path(file_path).name == "payment.py":
            return _fake_patcher(file_path, rules, error_context=None, config=config)
        orig = Path(file_path).read_text(encoding="utf-8")
        return PatchResult(
            file_path=file_path,
            original_code=orig,
            updated_code=orig,
            rule_ids_cited=[],
            explanation="Could not heal.",
        )

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: failing_patcher)

    result = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
        ],
    )
    assert result.exit_code == 1
    assert "Rolled back all edits" in result.stdout
    assert (repo / "payment.py").read_text(encoding="utf-8") == original_payment
    assert (repo / "checkout.py").read_text(encoding="utf-8") == original_checkout


def test_cli_migrate_blocks_dirty_git_repo_unless_allowed(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _copy_sample_repo(tmp_path, init_git=True)

    # Create an uncommitted change.
    (repo / "README.tmp").write_text("dirty\n", encoding="utf-8")
    assert has_uncommitted_changes(str(repo)) is True

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: _fake_patcher)

    blocked = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
        ],
    )
    assert blocked.exit_code == 1
    assert "uncommitted changes" in blocked.stdout

    allowed = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
            "--allow-dirty",
        ],
    )
    assert allowed.exit_code == 0


def test_git_pr_helpers_branch_commit_and_slug_parsing(tmp_path: Path) -> None:
    assert parse_github_repo_slug("https://github.com/org/PatchPilot.git") == "org/PatchPilot"
    assert parse_github_repo_slug("git@github.com:org/PatchPilot.git") == "org/PatchPilot"
    assert parse_github_repo_slug("https://gitlab.com/org/repo.git") is None

    subprocess.run(["git", "init"], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "dev@example.com"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Dev"],
        cwd=tmp_path,
        check=True,
        capture_output=True,
    )
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=tmp_path, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=tmp_path, check=True, capture_output=True)

    branch = create_migration_branch(str(tmp_path), "patchpilot/test-branch")
    assert branch == "patchpilot/test-branch"

    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    sha = commit_changes(str(tmp_path), "chore: update app", files=["app.py"])
    assert len(sha) >= 7

    body = build_pr_body(
        rules=[SAMPLE_RULE],
        impact=ImpactReport(direct_files=["payment.py"], downstream_files=["checkout.py"]),
        patches=[
            PatchResult(
                file_path="payment.py",
                original_code="a",
                updated_code="b",
                rule_ids_cited=["RULE-001"],
                explanation="Migrated API.",
            )
        ],
        test_result=RunnerTestResult(passed=True, exit_code=0),
    )
    assert "RULE-001" in body
    assert "`PASSED`" in body
    assert get_current_branch(str(tmp_path)) == "patchpilot/test-branch"

    try:
        open_pull_request(
            str(tmp_path),
            branch_name="patchpilot/test-branch",
            title="Test",
            body=body,
        )
        raise AssertionError("Expected GitPRError when origin remote is missing")
    except GitPRError as exc:
        assert "No 'origin' remote" in str(exc)


def test_cli_version_and_noop_patch_handling(tmp_path: Path, monkeypatch) -> None:
    ver = runner.invoke(app, ["--version"])
    assert ver.exit_code == 0
    assert "PatchPilot 0.1.0" in ver.stdout

    repo = _copy_sample_repo(tmp_path, init_git=True)
    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)

    def noop_patcher(file_path, rules, error_context=None, config=None):
        orig = Path(file_path).read_text(encoding="utf-8")
        return PatchResult(
            file_path=file_path,
            original_code=orig,
            updated_code=orig,
            rule_ids_cited=[],
            explanation="Already migrated.",
        )

    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: noop_patcher)
    res = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
        ],
    )
    assert res.exit_code == 0
    assert "already match the target API" in res.stdout


def test_cli_migrate_with_pr_flag_commits_and_opens_pr(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _copy_sample_repo(tmp_path, init_git=True)

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: _fake_patcher)
    captured_pr: dict[str, str] = {}

    def fake_open_pr(repo_path, branch_name, title, body, base_branch=None):
        captured_pr["branch"] = branch_name
        captured_pr["base"] = base_branch or ""
        captured_pr["body"] = body
        return "https://github.com/org/repo/pull/99"

    monkeypatch.setattr("patchpilot.cli.open_pull_request", fake_open_pr)

    res = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
            "--pr",
            "--base",
            "develop",
        ],
    )
    assert res.exit_code == 0
    assert "https://github.com/org/repo/pull/99" in res.stdout
    assert captured_pr["base"] == "develop"
    assert captured_pr["branch"].startswith("patchpilot/migrate-")
    assert get_current_branch(str(repo)) == captured_pr["branch"]
    patched_status = subprocess.run(
        ["git", "status", "--porcelain", "--", "payment.py", "checkout.py"],
        cwd=repo,
        check=True,
        capture_output=True,
        text=True,
    )
    assert patched_status.stdout.strip() == ""


def test_cli_migrate_forwards_sandbox_image_option(tmp_path: Path, monkeypatch) -> None:
    repo = _copy_sample_repo(tmp_path, init_git=True)
    captured: dict[str, str] = {}

    def fake_heal(
        repo_path,
        *,
        impact,
        rules,
        patch_fn,
        test_command=None,
        max_retries=3,
        sandbox_mode="local",
        sandbox_image="patchpilot-sandbox:latest",
    ):
        captured["sandbox_mode"] = sandbox_mode
        captured["sandbox_image"] = sandbox_image
        return RunnerTestResult(passed=True, exit_code=0), []

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: _fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: _fake_patcher)
    monkeypatch.setattr("patchpilot.cli.run_and_heal", fake_heal)

    res = runner.invoke(
        app,
        [
            "migrate",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--yes",
            "--sandbox",
            "docker",
            "--sandbox-image",
            "custom/sandbox:v1",
        ],
    )
    assert res.exit_code == 0
    assert captured == {
        "sandbox_mode": "docker",
        "sandbox_image": "custom/sandbox:v1",
    }


def test_open_pull_request_pushes_branch_and_calls_pygithub(
    tmp_path: Path, monkeypatch
) -> None:
    work = _copy_sample_repo(tmp_path, init_git=True)
    subprocess.run(
        ["git", "remote", "add", "origin", "https://github.com/org/patchpilot-demo-target.git"],
        cwd=work,
        check=True,
        capture_output=True,
    )

    create_migration_branch(str(work), "patchpilot/live-pr-test")
    (work / "payment.py").write_text("# migrated\n", encoding="utf-8")
    commit_changes(str(work), "chore: test pr push", files=["payment.py"])

    from patchpilot import git_pr

    real_run_git = git_pr._run_git
    pushed_args: list[list[str]] = []

    def spy_run_git(repo_path, args):
        if args and args[0] == "push":
            pushed_args.append(list(args))
            return ""
        return real_run_git(repo_path, args)

    captured_pr: dict[str, str] = {}

    class FakeRepo:
        def create_pull(self, *, title, body, head, base):
            captured_pr.update({"title": title, "body": body, "head": head, "base": base})
            return type(
                "PR",
                (),
                {"html_url": "https://github.com/org/patchpilot-demo-target/pull/1"},
            )()

    class FakeGithub:
        def __init__(self, auth=None):
            self.auth = auth

        def get_repo(self, slug):
            captured_pr["slug"] = slug
            return FakeRepo()

    monkeypatch.setenv("GITHUB_TOKEN", "fake-gh-token")
    monkeypatch.setattr("patchpilot.git_pr._run_git", spy_run_git)
    monkeypatch.setattr("github.Github", FakeGithub)

    pr_url = open_pull_request(
        str(work),
        branch_name="patchpilot/live-pr-test",
        title="PatchPilot: Verified API Migration",
        body="## Summary\n- `PASSED`",
        base_branch="main",
    )
    assert pr_url == "https://github.com/org/patchpilot-demo-target/pull/1"
    assert pushed_args == [["push", "-u", "origin", "patchpilot/live-pr-test"]]
    assert captured_pr["slug"] == "org/patchpilot-demo-target"
    assert captured_pr["head"] == "patchpilot/live-pr-test"
    assert captured_pr["base"] == "main"
