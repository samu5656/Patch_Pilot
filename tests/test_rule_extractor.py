"""Unit tests for `patchpilot.config`, `patchpilot.llm_client`, and `patchpilot.rule_extractor`."""

from __future__ import annotations

import json
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from patchpilot.config import (
    ConfigError,
    GitDirtyError,
    MissingAPIKeyError,
    ensure_clean_git,
    get_api_key,
    get_base_url,
    load_config,
    write_default_config,
)
from patchpilot.llm_client import LLMClientError, _strip_json_fences, generate_structured
from patchpilot.models import MigrationRule, ProjectConfig, RuleSet
from patchpilot.rule_extractor import (
    clean_html_to_text,
    extract_rules,
    split_changelog_chunks,
)


SAMPLE_CHANGELOG = Path(__file__).resolve().parent.parent / "sample_repo" / "changelog.txt"


def test_config_write_and_load_roundtrip(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PATCHPILOT_PROVIDER", raising=False)
    default_cfg = load_config(tmp_path)
    assert default_cfg.llm_provider == "gemini"
    assert default_cfg.max_retries == 3

    custom = ProjectConfig(
        llm_provider="openai",
        model_name="gpt-4o-mini",
        test_command="pytest -q",
        max_retries=5,
        sandbox_mode="local",
        sandbox_image="custom-sandbox:3.12",
    )
    written = write_default_config(tmp_path, config=custom)
    assert written == tmp_path / ".patchpilot.toml"

    loaded = load_config(tmp_path)
    assert loaded.llm_provider == "openai"
    assert loaded.model_name == "gpt-4o-mini"
    assert loaded.test_command == "pytest -q"
    assert loaded.max_retries == 5
    assert loaded.sandbox_image == "custom-sandbox:3.12"

    with pytest.raises(FileExistsError):
        write_default_config(tmp_path, config=custom, force=False)


def test_env_model_override_applies_to_defaults(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("PATCHPILOT_PROVIDER", raising=False)
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.8-flash")

    # No .patchpilot.toml -> uses GEMINI_MODEL.
    cfg_no_toml = load_config(tmp_path)
    assert cfg_no_toml.model_name == "gemini-3.8-flash"

    # Existing .patchpilot.toml with default gemini-2.5-flash -> overridden by GEMINI_MODEL.
    (tmp_path / ".patchpilot.toml").write_text(
        '[patchpilot]\nllm_provider = "gemini"\nmodel_name = "gemini-2.5-flash"\n',
        encoding="utf-8",
    )
    cfg_old_default = load_config(tmp_path)
    assert cfg_old_default.model_name == "gemini-3.8-flash"


def test_get_api_key_missing_and_present(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    for var in (
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "LOCAL_LLM_BASE_URL",
        "LOCAL_LLM_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)

    with pytest.raises(MissingAPIKeyError):
        get_api_key("gemini", repo_path=tmp_path)

    with pytest.raises(MissingAPIKeyError):
        get_api_key("openai", repo_path=tmp_path)

    with pytest.raises(ConfigError):
        get_api_key("unknown_provider", repo_path=tmp_path)

    monkeypatch.setenv("GEMINI_API_KEY", "dummy-key-123")
    assert get_api_key("gemini", repo_path=tmp_path) == "dummy-key-123"

    monkeypatch.setenv("OPENAI_API_KEY", "your_openai_api_key_here")
    with pytest.raises(MissingAPIKeyError, match="Replace the example placeholder"):
        get_api_key("openai", repo_path=tmp_path)


def test_ensure_clean_git_blocks_dirty_tree(tmp_path: Path) -> None:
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

    ensure_clean_git(tmp_path, allow_dirty=False)

    (tmp_path / "app.py").write_text("x = 2\n", encoding="utf-8")
    with pytest.raises(GitDirtyError):
        ensure_clean_git(tmp_path, allow_dirty=False)

    ensure_clean_git(tmp_path, allow_dirty=True)


def test_extract_rules_from_sample_changelog_saves_json(
    tmp_path: Path, monkeypatch
) -> None:
    captured_prompt: dict[str, str] = {}

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        captured_prompt["system"] = system_prompt
        captured_prompt["user"] = user_prompt
        return RuleSet(
            rules=[
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="charge_card",
                    new_symbol="create_payment",
                    transformation_logic="Pass amount_cents=int(round(amount * 100)), currency='USD'.",
                    source_quote="charge_card(amount) has been removed in v2.0.0",
                )
            ]
        )

    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", fake_generate)

    rules = extract_rules(str(SAMPLE_CHANGELOG), repo_path=tmp_path)
    assert len(rules) == 1
    assert rules[0].old_symbol == "charge_card"
    assert rules[0].new_symbol == "create_payment"
    assert "charge_card(amount)" in captured_prompt["user"]

    saved = tmp_path / ".patchpilot" / "rules.json"
    assert saved.is_file()
    parsed = json.loads(saved.read_text(encoding="utf-8"))
    assert parsed[0]["rule_id"] == "RULE-001"


def test_extract_rules_from_url_strips_html_boilerplate(
    tmp_path: Path, monkeypatch
) -> None:
    html_body = """
    <html>
      <head><style>.nav { color: red; }</style></head>
      <body>
        <nav>Home | Docs | Pricing</nav>
        <script>console.log('tracking');</script>
        <main>
          <h1>SDK v2 Release Notes</h1>
          <p>Deprecated: charge_card(amount). Use create_payment(amount_cents) instead.</p>
        </main>
        <footer>Copyright 2026</footer>
      </body>
    </html>
    """

    def fake_get(url, timeout=20.0, follow_redirects=True):
        return SimpleNamespace(
            text=html_body,
            headers={"content-type": "text/html; charset=utf-8"},
            raise_for_status=lambda: None,
        )

    captured: dict[str, str] = {}

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        captured["user"] = user_prompt
        return RuleSet(
            rules=[
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="charge_card",
                    new_symbol="create_payment",
                    transformation_logic="Use create_payment(amount_cents).",
                    source_quote="Deprecated: charge_card(amount). Use create_payment(amount_cents) instead.",
                )
            ]
        )

    monkeypatch.setattr("patchpilot.rule_extractor.httpx.get", fake_get)
    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", fake_generate)

    rules = extract_rules("https://example.com/changelog", repo_path=tmp_path)
    assert len(rules) == 1
    assert "Home | Docs" not in captured["user"]
    assert "console.log" not in captured["user"]
    assert "Copyright 2026" not in captured["user"]
    assert "charge_card(amount)" in captured["user"]


def test_clean_html_and_invalid_inputs(tmp_path: Path) -> None:
    cleaned = clean_html_to_text("<html><nav>Skip</nav><p>Keep   this</p></html>")
    assert cleaned == "Keep this"

    with pytest.raises(ValueError):
        extract_rules("   \n  ", repo_path=tmp_path)

    with pytest.raises(FileNotFoundError):
        extract_rules(str(tmp_path / "does_not_exist.txt"), repo_path=tmp_path)


def test_oversized_changelog_chunks_by_headings_and_deduplicates(
    tmp_path: Path, monkeypatch
) -> None:
    prompts: list[str] = []

    def fake_generate(system_prompt, user_prompt, response_model, config=None):
        prompts.append(user_prompt)
        if "Section 1" in user_prompt and "charge_card" in user_prompt:
            return RuleSet(
                rules=[
                    MigrationRule(
                        rule_id="RULE-001",
                        old_symbol="charge_card",
                        new_symbol="create_payment",
                        transformation_logic="Convert amount to cents.",
                        source_quote="charge_card removed",
                    )
                ]
            )
        return RuleSet(
            rules=[
                # Duplicate rule across chunks + a late-section rule near the bottom.
                MigrationRule(
                    rule_id="RULE-001",
                    old_symbol="charge_card",
                    new_symbol="create_payment",
                    transformation_logic="Convert amount to cents.",
                    source_quote="charge_card removed",
                ),
                MigrationRule(
                    rule_id="RULE-002",
                    old_symbol="refund_card",
                    new_symbol="create_refund",
                    transformation_logic="Use create_refund(payment_id).",
                    source_quote="refund_card removed in v2",
                ),
            ]
        )

    monkeypatch.setattr("patchpilot.rule_extractor.generate_structured", fake_generate)

    sec1 = "## Section 1: Payments\ncharge_card is deprecated.\n" + ("details\n" * 3000)
    sec2 = "## Section 2: Refunds\nrefund_card is replaced by create_refund.\n" + ("notes\n" * 3000)
    oversized = f"{sec1}\n\n{sec2}"
    assert len(oversized) > 40_000

    chunks = split_changelog_chunks(oversized, max_chunk_chars=18_000)
    assert len(chunks) >= 2
    assert all(len(c) <= 18_000 for c in chunks)

    rules = extract_rules(oversized, repo_path=tmp_path)
    assert len(prompts) == len(chunks)
    assert [r.old_symbol for r in rules] == ["charge_card", "refund_card"]
    assert [r.rule_id for r in rules] == ["RULE-001", "RULE-002"]


def test_llm_client_dispatch_with_mocked_sdks(monkeypatch) -> None:
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_BASE_URL", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")
    monkeypatch.setenv("OPENAI_API_KEY", "fake-openai-key")

    expected = RuleSet(
        rules=[
            MigrationRule(
                rule_id="RULE-001",
                old_symbol="old_fn",
                new_symbol="new_fn",
                transformation_logic="Rename call.",
                source_quote="old_fn -> new_fn",
            )
        ]
    )

    monkeypatch.setattr(
        "patchpilot.llm_client._call_gemini",
        lambda api_key, model_name, system_prompt, user_prompt, response_model: expected,
    )
    monkeypatch.setattr(
        "patchpilot.llm_client._call_openai",
        lambda api_key, model_name, system_prompt, user_prompt, response_model: expected,
    )

    res_gemini = generate_structured(
        "sys", "usr", RuleSet, config=ProjectConfig(llm_provider="gemini")
    )
    assert res_gemini.rules[0].old_symbol == "old_fn"

    res_openai = generate_structured(
        "sys",
        "usr",
        RuleSet,
        config=ProjectConfig(llm_provider="openai", model_name="gpt-4o-mini"),
    )
    assert res_openai.rules[0].new_symbol == "new_fn"

    with pytest.raises(ConfigError):
        generate_structured("sys", "usr", RuleSet, config=ProjectConfig(llm_provider="other"))

    monkeypatch.setattr(
        "patchpilot.llm_client._call_gemini",
        lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("boom")),
    )
    with pytest.raises(LLMClientError):
        generate_structured("sys", "usr", RuleSet, config=ProjectConfig(llm_provider="gemini"))


def test_llm_client_rate_limit_error_is_actionable(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini-key")

    class FakeRateLimitError(RuntimeError):
        status_code = 429

    def raise_rate_limit(*args, **kwargs):
        raise FakeRateLimitError("quota exhausted")

    monkeypatch.setattr("patchpilot.llm_client._call_gemini", raise_rate_limit)

    with pytest.raises(LLMClientError, match="rate limit or quota was reached"):
        generate_structured("sys", "usr", RuleSet, config=ProjectConfig())


def test_local_llm_provider_config_and_dispatch(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    monkeypatch.delenv("LOCAL_LLM_API_KEY", raising=False)
    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LOCAL_LLM_MODEL", "qwen2.5-coder:14b")

    assert get_api_key("local", repo_path=tmp_path) == "local"
    assert get_base_url("local", repo_path=tmp_path) == "http://localhost:11434/v1"
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:11434/v1")
    assert get_api_key("openai", repo_path=tmp_path) == "local"
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    (tmp_path / ".patchpilot.toml").write_text(
        '[patchpilot]\nllm_provider = "local"\n',
        encoding="utf-8",
    )
    cfg = load_config(tmp_path)
    assert cfg.model_name == "qwen2.5-coder:14b"

    captured: dict[str, str] = {}

    def fake_call_openai(
        api_key, model_name, system_prompt, user_prompt, response_model, base_url=None
    ):
        captured["api_key"] = api_key
        captured["model"] = model_name
        captured["base_url"] = base_url or ""
        return RuleSet(rules=[])

    monkeypatch.setattr("patchpilot.llm_client._call_openai", fake_call_openai)
    result = generate_structured("sys", "usr", RuleSet, config=cfg)
    assert result.rules == []
    assert captured == {
        "api_key": "local",
        "model": "qwen2.5-coder:14b",
        "base_url": "http://localhost:11434/v1",
    }

    assert _strip_json_fences('```json\n{"rules": []}\n```') == '{"rules": []}'
    assert _strip_json_fences('<think>reasoning here</think>\n{"rules": []}') == '{"rules": []}'

    monkeypatch.setenv("LOCAL_LLM_BASE_URL", "127.0.0.1:5000")
    assert get_base_url("local", repo_path=tmp_path) == "http://127.0.0.1:5000/v1"
