"""Unit tests for the surgical AI code editor (`patchpilot.code_editor`)."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from patchpilot.code_editor import (
    PatchSyntaxError,
    _LLMPatchPayload,
    apply_patch,
    patch_file,
    restore_files,
    snapshot_files,
)
from patchpilot.models import MigrationRule


SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"

SAMPLE_RULE = MigrationRule(
    rule_id="RULE-001",
    old_symbol="charge_card",
    new_symbol="create_payment",
    transformation_logic="Replace charge_card(amount) with create_payment(amount_cents=int(round(amount * 100)), currency='USD').",
    source_quote="charge_card(amount) has been removed in v2.0.0",
)


def test_patch_file_generates_diff_without_mutating_disk(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    payment_path = repo / "payment.py"
    original_payment = payment_path.read_text(encoding="utf-8")

    updated_code = (
        '"""Payment service module calling the deprecated v1 SDK."""\n\n'
        "from __future__ import annotations\n\n"
        "from fake_sdk import create_payment\n\n\n"
        "def process_order_payment(amount: float) -> dict[str, str]:\n"
        '    """Process an order payment in dollars using the payments SDK."""\n'
        '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n'
    )

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        assert "RULE-001" in user_prompt
        return _LLMPatchPayload(
            updated_code=updated_code,
            rule_ids_cited=["RULE-001"],
            explanation="Migrated charge_card to create_payment with cents conversion.",
        )

    monkeypatch.setattr("patchpilot.code_editor.generate_structured", fake_generate)

    result = patch_file(str(payment_path), rules=[SAMPLE_RULE])

    assert result.original_code == original_payment
    assert "create_payment" in result.updated_code
    assert result.rule_ids_cited == ["RULE-001"]
    assert "-    return charge_card(amount)" in result.unified_diff
    assert "+    return create_payment(" in result.unified_diff
    # patch_file must not overwrite disk until apply_patch is explicitly called.
    assert payment_path.read_text(encoding="utf-8") == original_payment


def test_patch_file_retries_once_on_syntax_error_and_recovers(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "payment.py"
    target.write_text("def pay(x):\n    return charge_card(x)\n", encoding="utf-8")

    prompts: list[str] = []

    def flaky_generate(system_prompt, user_prompt, response_model, config=None):
        prompts.append(user_prompt)
        if len(prompts) == 1:
            return _LLMPatchPayload(
                updated_code="def pay(x:\n    return create_payment(x)\n",
                rule_ids_cited=["RULE-001"],
                explanation="Broken syntax on first try.",
            )
        return _LLMPatchPayload(
            updated_code="def pay(x):\n    return create_payment(amount_cents=x * 100)\n",
            rule_ids_cited=["RULE-001"],
            explanation="Fixed syntax on retry.",
        )

    monkeypatch.setattr("patchpilot.code_editor.generate_structured", flaky_generate)

    result = patch_file(str(target), rules=[SAMPLE_RULE])
    assert len(prompts) == 2
    assert "SyntaxError" in prompts[1]
    assert "create_payment" in result.updated_code


def test_patch_file_raises_patch_syntax_error_when_retry_also_invalid(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "broken.py"
    target.write_text("x = 1\n", encoding="utf-8")

    monkeypatch.setattr(
        "patchpilot.code_editor.generate_structured",
        lambda *args, **kwargs: _LLMPatchPayload(
            updated_code="def bad(:\n    pass\n",
            rule_ids_cited=["RULE-001"],
            explanation="Still invalid.",
        ),
    )

    with pytest.raises(PatchSyntaxError):
        patch_file(str(target), rules=[SAMPLE_RULE])


def test_patch_file_includes_error_context_and_supports_snapshot_rollback(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    checkout_path = repo / "checkout.py"
    original_checkout = checkout_path.read_text(encoding="utf-8")

    captured: dict[str, str] = {}

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        captured["prompt"] = user_prompt
        return _LLMPatchPayload(
            updated_code=original_checkout.replace(
                "if payment_ok is True:",
                'if isinstance(payment_ok, dict) and payment_ok.get("status") == "ok":',
            ),
            rule_ids_cited=["RULE-001"],
            explanation="Updated checkout dict status check.",
        )

    monkeypatch.setattr("patchpilot.code_editor.generate_structured", fake_generate)

    snapshots = snapshot_files([checkout_path])
    patch = patch_file(
        str(checkout_path),
        rules=[SAMPLE_RULE],
        error_context="RuntimeError: Payment failed: unexpected response {'status': 'ok'}",
    )
    assert "RuntimeError: Payment failed" in captured["prompt"]

    apply_patch(patch)
    assert 'payment_ok.get("status") == "ok"' in checkout_path.read_text(encoding="utf-8")

    restore_files(snapshots)
    assert checkout_path.read_text(encoding="utf-8") == original_checkout


def test_patch_file_missing_target_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        patch_file(str(tmp_path / "missing.py"), rules=[SAMPLE_RULE])


def test_patch_file_handles_each_file_in_a_multi_file_migration(
    tmp_path: Path, monkeypatch
) -> None:
    payment = tmp_path / "payment.py"
    checkout = tmp_path / "checkout.py"
    payment.write_text("def pay(amount):\n    return charge_card(amount)\n", encoding="utf-8")
    checkout.write_text(
        "def approved(result):\n    return result is True\n", encoding="utf-8"
    )
    prompts: list[tuple[str, str]] = []

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        prompts.append((system_prompt, user_prompt))
        if "payment.py" in user_prompt:
            return _LLMPatchPayload(
                updated_code=(
                    "def pay(amount):\n"
                    "    return create_payment(amount_cents=int(amount * 100))\n"
                ),
                rule_ids_cited=["RULE-001"],
                explanation="Updated the legacy API call in this file.",
            )
        return _LLMPatchPayload(
            updated_code=(
                'def approved(result):\n'
                '    return isinstance(result, dict) and result.get("status") == "ok"\n'
            ),
            rule_ids_cited=["RULE-001"],
            explanation="Updated return-value handling in this file.",
        )

    monkeypatch.setattr("patchpilot.code_editor.generate_structured", fake_generate)

    payment_patch = patch_file(str(payment), rules=[SAMPLE_RULE])
    checkout_patch = patch_file(str(checkout), rules=[SAMPLE_RULE])

    assert "create_payment" in payment_patch.updated_code
    assert 'result.get("status")' in checkout_patch.updated_code
    assert len(prompts) == 2
    assert all("single target file" in system for system, _ in prompts)
    assert all("Target file:" in prompt for _, prompt in prompts)
    # Both calls only produce previews; neither file is changed before approval.
    assert "charge_card" in payment.read_text(encoding="utf-8")
    assert "result is True" in checkout.read_text(encoding="utf-8")
