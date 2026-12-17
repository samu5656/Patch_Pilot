"""Unit tests for test execution and self-healing (`patchpilot.test_runner`)."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

import pytest

from patchpilot.code_graph import analyze_impact
from patchpilot.models import ImpactReport, MigrationRule, PatchResult, ProjectConfig
from patchpilot.test_runner import (
    _build_command,
    detect_default_test_command,
    extract_failing_files,
    run_and_heal,
    run_tests,
)


SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"

SAMPLE_RULES = [
    MigrationRule(
        rule_id="RULE-001",
        old_symbol="charge_card",
        new_symbol="create_payment",
        transformation_logic=(
            "Replace charge_card(amount) with create_payment(amount_cents=int(round(amount * 100)), "
            "currency='USD') and check result.get('status') == 'ok' instead of `is True`."
        ),
        source_quote="create_payment now returns a dictionary {'status': 'ok', 'id': '...'}",
    )
]


def _copy_sample_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    return repo


def test_run_tests_passes_on_clean_sample_repo(tmp_path: Path) -> None:
    repo = _copy_sample_repo(tmp_path)
    result = run_tests(str(repo))

    assert result.passed is True
    assert result.exit_code == 0
    assert result.failing_files == []


def test_run_and_heal_fixes_downstream_checkout_with_mock_patch_fn(tmp_path: Path) -> None:
    repo = _copy_sample_repo(tmp_path)
    # Build Knowledge Graph before patching payment.py (mirrors real pipeline order).
    impact = analyze_impact(str(repo), target_symbols=["charge_card"])

    # Simulate Stage 3 migrating payment.py from v1 bool to v2 dict return.
    (repo / "payment.py").write_text(
        'from fake_sdk import create_payment\n\n\n'
        'def process_order_payment(amount: float) -> dict[str, str]:\n'
        '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n',
        encoding="utf-8",
    )

    seen_calls: list[tuple[str, str | None]] = []

    def fake_patch_fn(
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult:
        seen_calls.append((Path(file_path).name, error_context))
        original = Path(file_path).read_text(encoding="utf-8")
        healed = original.replace(
            "if payment_ok is True:",
            'if isinstance(payment_ok, dict) and payment_ok.get("status") == "ok":',
        )
        return PatchResult(
            file_path=file_path,
            original_code=original,
            updated_code=healed,
            rule_ids_cited=[r.rule_id for r in rules],
            explanation="Updated downstream status check for v2 dict response.",
        )

    result, patches = run_and_heal(
        str(repo),
        impact=impact,
        rules=SAMPLE_RULES,
        patch_fn=fake_patch_fn,
        max_retries=3,
    )

    assert result.passed is True
    assert result.exit_code == 0
    assert len(patches) == 1
    assert seen_calls[0][0] == "checkout.py"
    assert seen_calls[0][1] is not None
    assert "Payment failed" in seen_calls[0][1]
    assert 'payment_ok.get("status") == "ok"' in (repo / "checkout.py").read_text(
        encoding="utf-8"
    )


def test_run_and_heal_rolls_back_when_retries_exhausted(tmp_path: Path) -> None:
    repo = _copy_sample_repo(tmp_path)
    impact = analyze_impact(str(repo), target_symbols=["charge_card"])

    # Break payment.py so checkout.py fails.
    (repo / "payment.py").write_text(
        'from fake_sdk import create_payment\n\n\n'
        'def process_order_payment(amount: float) -> dict[str, str]:\n'
        '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n',
        encoding="utf-8",
    )
    original_checkout = (repo / "checkout.py").read_text(encoding="utf-8")

    def broken_patch_fn(
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult:
        original = Path(file_path).read_text(encoding="utf-8")
        # Modify the file in a way that still fails tests.
        return PatchResult(
            file_path=file_path,
            original_code=original,
            updated_code=original + "\n# attempted fix\n",
            rule_ids_cited=["RULE-001"],
            explanation="Incomplete attempt.",
        )

    result, patches = run_and_heal(
        str(repo),
        impact=impact,
        rules=SAMPLE_RULES,
        patch_fn=broken_patch_fn,
        max_retries=2,
    )

    assert result.passed is False
    assert len(patches) == 2
    assert (repo / "checkout.py").read_text(encoding="utf-8") == original_checkout


def test_run_tests_timeout_and_missing_binary(tmp_path: Path) -> None:
    timeout_cmd = f'"{sys.executable}" -c "import time; time.sleep(5)"'
    timed_out = run_tests(str(tmp_path), test_command=timeout_cmd, timeout=1)
    assert timed_out.passed is False
    assert timed_out.exit_code == 124
    assert "timed out" in timed_out.stderr.lower()

    missing = run_tests(str(tmp_path), test_command="definitely_not_a_real_cmd_xyz")
    assert missing.passed is False
    assert missing.exit_code == 127


def test_extract_failing_files_and_docker_command_builder(tmp_path: Path) -> None:
    (tmp_path / "checkout.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "test_app.py").write_text("y = 2\n", encoding="utf-8")

    sample_output = (
        "FAILED test_app.py::test_complete_checkout_succeeds - RuntimeError\n"
        f'  File "{tmp_path / "checkout.py"}", line 16, in complete_checkout\n'
        "checkout.py:16: RuntimeError\n"
    )
    failing = extract_failing_files(sample_output, str(tmp_path))
    assert failing == ["test_app.py", "checkout.py"]

    docker_cmd = _build_command(None, sandbox_mode="docker", root=tmp_path)
    assert docker_cmd[:5] == ["docker", "run", "--rm", "--network", "none"]
    assert "patchpilot-sandbox:latest" in docker_cmd
    assert docker_cmd[-3:] == ["python", "-m", "pytest"]

    custom_cmd = _build_command(
        "pytest -q",
        sandbox_mode="docker",
        root=tmp_path,
        sandbox_image="myorg/test-img:3.12",
    )
    assert "myorg/test-img:3.12" in custom_cmd
    assert custom_cmd[-2:] == ["pytest", "-q"]


def test_run_tests_missing_repo_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        run_tests(str(tmp_path / "missing_repo"))


def test_run_and_heal_stops_immediately_when_no_tests_collected(tmp_path: Path) -> None:
    # Empty directory -> pytest exits with code 5 ("no tests collected").
    (tmp_path / "app.py").write_text("x = 1\n", encoding="utf-8")
    impact = ImpactReport(direct_files=["app.py"])
    called = False

    def should_not_be_called(*args, **kwargs):
        nonlocal called
        called = True
        raise AssertionError("patch_fn must not run when pytest collects 0 tests")

    result, patches = run_and_heal(
        str(tmp_path),
        impact=impact,
        rules=SAMPLE_RULES,
        patch_fn=should_not_be_called,
        max_retries=3,
    )
    assert result.passed is False
    assert result.exit_code == 5
    assert patches == []
    assert called is False


def test_detects_npm_test_for_js_repo_and_extracts_ts_tracebacks(tmp_path: Path) -> None:
    (tmp_path / "package.json").write_text('{"name": "demo"}\n', encoding="utf-8")
    (tmp_path / "checkout.ts").write_text("export const x = 1;\n", encoding="utf-8")
    (tmp_path / "checkout.test.ts").write_text("test('x', () => {});\n", encoding="utf-8")

    assert detect_default_test_command(tmp_path) == ["npm", "test"]
    docker_npm = _build_command(None, sandbox_mode="docker", root=tmp_path)
    assert docker_npm[-2:] == ["npm", "test"]

    # When Python tests are also present, pytest remains the default.
    (tmp_path / "test_api.py").write_text("def test_ok(): pass\n", encoding="utf-8")
    assert detect_default_test_command(tmp_path) is None

    ts_output = (
        "FAIL checkout.test.ts\n"
        "  at completeCheckout (checkout.ts:12:5)\n"
    )
    assert extract_failing_files(ts_output, str(tmp_path)) == [
        "checkout.test.ts",
        "checkout.ts",
    ]
