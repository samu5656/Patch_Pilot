"""Live-LLM end-to-end smoke test for PatchPilot.

Excluded from default `pytest` runs via `addopts = "-m 'not live'"`.
Run explicitly before releases or demos:
    python -m pytest -m live -v
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.config import _is_placeholder_secret, load_env_files
from patchpilot.test_runner import run_tests

REPO_ROOT = Path(__file__).resolve().parent.parent
SAMPLE_REPO = REPO_ROOT / "sample_repo"


def _detect_live_provider() -> str:
    """Select an available configured LLM provider from `.env` or environment."""
    load_env_files(REPO_ROOT)

    explicit = os.getenv("PATCHPILOT_LIVE_PROVIDER", "").strip().lower()
    if explicit in {"local", "gemini", "openai"}:
        return explicit

    local_url = os.getenv("LOCAL_LLM_BASE_URL", "").strip()
    if local_url and not _is_placeholder_secret(local_url):
        return "local"

    gemini_key = (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or "").strip()
    if gemini_key and not _is_placeholder_secret(gemini_key):
        return "gemini"

    openai_key = os.getenv("OPENAI_API_KEY", "").strip()
    if openai_key and not _is_placeholder_secret(openai_key):
        return "openai"

    pytest.skip("No live LLM provider credentials configured for @pytest.mark.live.")


@pytest.mark.live
def test_live_end_to_end_sample_repo_migration(tmp_path: Path) -> None:
    provider = _detect_live_provider()

    repo = tmp_path / "repo"
    shutil.copytree(SAMPLE_REPO, repo)
    (repo / ".patchpilot.toml").write_text(
        f'[patchpilot]\nllm_provider = "{provider}"\nmax_retries = 3\n',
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

    runner = CliRunner()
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

    assert result.exit_code == 0, result.stdout
    assert "Verified: All checks passed." in result.stdout
    assert "create_payment" in (repo / "payment.py").read_text(encoding="utf-8")
    assert (repo / ".patchpilot" / "rules.json").is_file()
    assert run_tests(str(repo)).passed is True
