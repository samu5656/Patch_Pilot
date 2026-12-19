"""Phase 4 end-to-end integration tests wiring Track A and Track B modules."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.code_editor import _LLMPatchPayload
from patchpilot.code_graph import analyze_impact
from patchpilot.models import MigrationRule, PatchResult, ProjectConfig, RuleSet
from patchpilot.models import TestResult as RunnerTestResult
from patchpilot.ui.app import _graphviz_source, _publish_pr


runner = CliRunner()
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"


def _setup_temp_repo(tmp_path: Path, provider: str = "gemini", max_retries: int = 3) -> Path:
    """Copy `sample_repo/` into `tmp_path/repo` with `.patchpilot.toml` and clean Git."""
    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    (repo / ".patchpilot.toml").write_text(
        "[patchpilot]\n"
        f'llm_provider = "{provider}"\n'
        'model_name = "gpt-4o-mini"\n'
        'test_command = ""\n'
        f"max_retries = {max_retries}\n"
        'sandbox_mode = "local"\n',
        encoding="utf-8",
    )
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
    return repo


def _stub_llm_for_sample_repo(
    recorded_providers: list[str],
    heal_checkout: bool = True,
):
    """Return a deterministic fake `generate_structured` wired into real Track A modules."""

    def fake_generate_structured(
        system_prompt: str,
        user_prompt: str,
        response_model,
        config: ProjectConfig | None = None,
    ):
        recorded_providers.append(config.llm_provider if config else "none")

        if response_model is RuleSet:
            return RuleSet(
                rules=[
                    MigrationRule(
                        rule_id="RULE-001",
                        old_symbol="charge_card",
                        new_symbol="create_payment",
                        transformation_logic=(
                            "Replace charge_card(amount) with "
                            "create_payment(amount_cents=int(round(amount * 100)), currency='USD') "
                            "and update callers checking `is True` to check result.get('status') == 'ok'."
                        ),
                        source_quote="charge_card(amount) has been removed in v2.0.0",
                    )
                ]
            )

        target_line = user_prompt.splitlines()[0] if user_prompt else ""

        if target_line.endswith("payment.py"):
            updated = (
                '"""Payment service module calling the v2 SDK."""\n\n'
                "from __future__ import annotations\n\n"
                "from fake_sdk import create_payment\n\n\n"
                "def process_order_payment(amount: float) -> dict[str, str]:\n"
                '    """Process an order payment in dollars using the payments SDK."""\n'
                '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n'
            )
            return _LLMPatchPayload(
                updated_code=updated,
                rule_ids_cited=["RULE-001"],
                explanation="Migrated charge_card to create_payment with integer cents.",
            )

        if target_line.endswith("checkout.py"):
            # Extract current checkout code cleanly or replace the boolean check.
            if heal_checkout:
                updated_checkout = (
                    '"""Downstream checkout workflow depending on payment.py."""\n\n'
                    "from __future__ import annotations\n\n"
                    "from payment import process_order_payment\n\n\n"
                    "def calculate_order_total(subtotal: float, tax_rate: float = 0.1) -> float:\n"
                    '    """Calculate total order amount including tax."""\n'
                    "    return round(subtotal * (1 + tax_rate), 2)\n\n\n"
                    "def complete_checkout(order_total: float) -> str:\n"
                    '    """Run checkout payment and return a confirmation string."""\n'
                    "    payment_ok = process_order_payment(order_total)\n"
                    '    if isinstance(payment_ok, dict) and payment_ok.get("status") == "ok":\n'
                    '        return f"Order confirmed for ${order_total:.2f}"\n'
                    '    raise RuntimeError(f"Payment failed: unexpected response {payment_ok!r}")\n'
                )
            else:
                updated_checkout = (
                    '"""Downstream checkout workflow depending on payment.py."""\n\n'
                    "from __future__ import annotations\n\n"
                    "from payment import process_order_payment\n\n\n"
                    "def calculate_order_total(subtotal: float, tax_rate: float = 0.1) -> float:\n"
                    '    """Calculate total order amount including tax."""\n'
                    "    return round(subtotal * (1 + tax_rate), 2)\n\n\n"
                    "def complete_checkout(order_total: float) -> str:\n"
                    '    """Run checkout payment and return a confirmation string."""\n'
                    "    payment_ok = process_order_payment(order_total)\n"
                    "    if payment_ok is True:\n"
                    '        return f"Order confirmed for ${order_total:.2f}"\n'
                    '    raise RuntimeError(f"Payment failed: unexpected response {payment_ok!r}")\n'
                )
            return _LLMPatchPayload(
                updated_code=updated_checkout,
                rule_ids_cited=["RULE-001"],
                explanation="Updated checkout status check for v2 dict response.",
            )

        raise AssertionError(f"Unexpected structured prompt: {response_model}")

    return fake_generate_structured


def test_e2e_scan_and_dry_run_real_pipeline(tmp_path: Path, monkeypatch) -> None:
    repo = _setup_temp_repo(tmp_path)
    original_payment = (repo / "payment.py").read_text(encoding="utf-8")
    providers: list[str] = []
    stub = _stub_llm_for_sample_repo(providers)

    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", stub)
    monkeypatch.setattr("patchpilot.code_editor.generate_structured", stub)

    scan_res = runner.invoke(
        app,
        [
            "scan",
            "--changelog",
            str(repo / "changelog.txt"),
            "--repo",
            str(repo),
            "--json",
        ],
    )
    assert scan_res.exit_code == 0
    scan_data = json.loads(scan_res.stdout)
    assert scan_data["rules"][0]["old_symbol"] == "charge_card"
    assert scan_data["impact"]["direct_files"] == ["payment.py"]
    assert scan_data["impact"]["downstream_files"] == ["checkout.py"]
    assert (repo / ".patchpilot" / "rules.json").is_file()

    dry_res = runner.invoke(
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
    assert dry_res.exit_code == 0
    assert "Dry run complete" in dry_res.stdout
    assert "create_payment" in dry_res.stdout
    assert (repo / "payment.py").read_text(encoding="utf-8") == original_payment


def test_e2e_full_migration_heals_downstream_and_passes(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _setup_temp_repo(tmp_path, provider="openai", max_retries=3)
    providers: list[str] = []
    stub = _stub_llm_for_sample_repo(providers, heal_checkout=True)

    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", stub)
    monkeypatch.setattr("patchpilot.code_editor.generate_structured", stub)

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
    # Confirm `.patchpilot.toml` provider (`openai`) was propagated through Stage 1, 3, and 4.
    assert providers == ["openai", "openai", "openai"]


def test_e2e_rollback_beyond_max_retries(tmp_path: Path, monkeypatch) -> None:
    repo = _setup_temp_repo(tmp_path, provider="gemini", max_retries=3)
    original_payment = (repo / "payment.py").read_text(encoding="utf-8")
    original_checkout = (repo / "checkout.py").read_text(encoding="utf-8")
    providers: list[str] = []
    stub = _stub_llm_for_sample_repo(providers, heal_checkout=False)

    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", stub)
    monkeypatch.setattr("patchpilot.code_editor.generate_structured", stub)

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
    # 1 Stage-1 call + 1 Stage-3 call + 3 Stage-4 retry calls = 5 calls total.
    assert len(providers) == 5
    assert (repo / "payment.py").read_text(encoding="utf-8") == original_payment
    assert (repo / "checkout.py").read_text(encoding="utf-8") == original_checkout


def test_e2e_ui_graphviz_renders_real_impact_report() -> None:
    impact = analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"])
    dot = _graphviz_source(impact)

    assert '"payment.py"' in dot
    assert '"checkout.py"' in dot
    assert '"fake_sdk.py"' in dot
    assert '"checkout.py" -> "payment.py"' in dot
    assert "#fef3c7" in dot  # Direct target amber fill
    assert "#dbeafe" in dot  # Downstream blue fill
    assert "#e5e7eb" in dot  # Untouched gray fill


def test_e2e_ui_publish_pr_creates_branch_and_opens_pr(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    (repo / "payment.py").write_text("# updated v2\n", encoding="utf-8")

    captured: dict[str, str] = {}

    def fake_open_pr(repo_path, branch_name, title, body, base_branch=None):
        captured["branch"] = branch_name
        captured["title"] = title
        captured["base"] = base_branch or ""
        captured["body"] = body
        return "https://github.com/org/repo/pull/42"

    monkeypatch.setattr("patchpilot.git_pr.open_pull_request", fake_open_pr)

    verified = {
        "repo_path": str(repo),
        "rules": [
            MigrationRule(
                rule_id="RULE-001",
                old_symbol="charge_card",
                new_symbol="create_payment",
                transformation_logic="Use create_payment.",
                source_quote="charge_card removed",
            )
        ],
        "impact": analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"]),
        "patches": [
            PatchResult(
                file_path="payment.py",
                original_code="old",
                updated_code="# updated v2\n",
                rule_ids_cited=["RULE-001"],
                explanation="Migrated payment.",
            )
        ],
        "changed_files": ["payment.py"],
        "test_result": RunnerTestResult(passed=True, exit_code=0),
    }

    pr_url = _publish_pr(verified, pr_title="UI Migration PR", base_branch="main")
    assert pr_url == "https://github.com/org/repo/pull/42"
    assert captured["title"] == "UI Migration PR"
    assert captured["base"] == "main"
    assert "RULE-001" in captured["body"]


def test_e2e_ui_publish_pr_retry_reuses_committed_branch(
    tmp_path: Path, monkeypatch
) -> None:
    repo = _setup_temp_repo(tmp_path)
    (repo / "payment.py").write_text("# updated v2\n", encoding="utf-8")

    attempts = 0
    seen_branches: list[str] = []

    def flaky_open_pr(repo_path, branch_name, title, body, base_branch=None):
        nonlocal attempts
        attempts += 1
        seen_branches.append(branch_name)
        if attempts == 1:
            raise RuntimeError("push failed once")
        return "https://github.com/org/repo/pull/43"

    monkeypatch.setattr("patchpilot.git_pr.open_pull_request", flaky_open_pr)

    verified = {
        "repo_path": str(repo),
        "rules": [],
        "impact": analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"]),
        "patches": [
            PatchResult(
                file_path="payment.py",
                original_code="old",
                updated_code="# updated v2\n",
                rule_ids_cited=["RULE-001"],
                explanation="Migrated payment.",
            )
        ],
        "changed_files": ["payment.py"],
        "test_result": RunnerTestResult(passed=True, exit_code=0),
    }

    try:
        _publish_pr(verified, pr_title="Retry PR", base_branch="main")
        assert False, "Expected first PR call to fail"
    except RuntimeError:
        pass

    pr_url = _publish_pr(verified, pr_title="Retry PR", base_branch="main")
    assert pr_url == "https://github.com/org/repo/pull/43"
    assert len(seen_branches) == 2
    assert seen_branches[0] == seen_branches[1]


def test_open_pull_request_returns_existing_pr_url_on_422(
    tmp_path: Path, monkeypatch
) -> None:
    from types import SimpleNamespace

    from github import GithubException

    from patchpilot.git_pr import open_pull_request

    monkeypatch.setenv("GITHUB_TOKEN", "ghp_real_token_123")
    monkeypatch.setattr("patchpilot.git_pr.is_git_repo", lambda p: True)
    monkeypatch.setattr(
        "patchpilot.git_pr._run_git",
        lambda root, args: "https://github.com/samu5656/Patch-Pilot-Demo.git"
        if args[:2] == ["remote", "get-url"]
        else "ok",
    )

    class FakeRepo:
        def create_pull(self, **kwargs):
            raise GithubException(
                422,
                {"message": "Validation Failed", "errors": [{"message": "A pull request already exists"}]},
                headers={},
            )

        def get_pulls(self, **kwargs):
            return [SimpleNamespace(html_url="https://github.com/samu5656/Patch-Pilot-Demo/pull/7")]

    class FakeGithub:
        def __init__(self, **kwargs):
            pass

        def get_repo(self, slug):
            assert slug == "samu5656/Patch-Pilot-Demo"
            return FakeRepo()

    monkeypatch.setattr("github.Github", FakeGithub)

    url = open_pull_request(
        str(tmp_path),
        branch_name="patchpilot/migrate-20261218-095218",
        title="PatchPilot PR",
        body="Body",
        base_branch="main",
    )
    assert url == "https://github.com/samu5656/Patch-Pilot-Demo/pull/7"
