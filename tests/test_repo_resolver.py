"""Unit and CLI integration tests for Layer 1 (`patchpilot.repo_resolver`)."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pytest
from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.models import MigrationRule, PatchResult, ProjectConfig
from patchpilot.repo_resolver import (
    RepoResolutionError,
    cleanup_temp_dir,
    clone_remote_repo,
    detect_project_profile,
    is_remote_repo_url,
    resolve_repo,
)

runner = CliRunner()
SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"


def test_is_remote_repo_url_recognizes_git_urls_and_excludes_local_paths() -> None:
    assert is_remote_repo_url("https://github.com/org/repo.git") is True
    assert is_remote_repo_url("http://github.com/org/repo") is True
    assert is_remote_repo_url("ssh://git@github.com/org/repo.git") is True
    assert is_remote_repo_url("git@github.com:org/repo.git") is True
    assert is_remote_repo_url("file:///tmp/repo.git") is True

    assert is_remote_repo_url(".") is False
    assert is_remote_repo_url("./sample_repo") is False
    assert is_remote_repo_url(r"C:\Users\dev\PatchPilot") is False
    assert is_remote_repo_url("D:/projects/app") is False
    assert is_remote_repo_url("") is False


def test_detect_project_profile_python_and_js_ts(tmp_path: Path) -> None:
    py_profile = detect_project_profile(SAMPLE_REPO)
    assert "python" in py_profile.languages
    assert py_profile.suggested_test_command == "pytest"

    js_repo = tmp_path / "web_app"
    js_repo.mkdir()
    (js_repo / "package.json").write_text('{"name": "web"}\n', encoding="utf-8")
    (js_repo / "tsconfig.json").write_text("{}\n", encoding="utf-8")
    (js_repo / "index.ts").write_text("export const x: number = 1;\n", encoding="utf-8")

    ts_profile = detect_project_profile(js_repo)
    assert ts_profile.languages == ["typescript"]
    assert ts_profile.manifests == ["package.json", "tsconfig.json"]
    assert ts_profile.suggested_test_command == "npm test"


def test_resolve_repo_local_and_errors(tmp_path: Path) -> None:
    with resolve_repo(SAMPLE_REPO) as resolved:
        assert resolved.is_temporary is False
        assert resolved.path == SAMPLE_REPO.resolve()
        assert "python" in resolved.profile.languages

    with pytest.raises(RepoResolutionError, match="Repository path not found"):
        with resolve_repo(tmp_path / "missing"):
            pass

    single_file = tmp_path / "notes.txt"
    single_file.write_text("hello\n", encoding="utf-8")
    with pytest.raises(RepoResolutionError, match="not a directory"):
        with resolve_repo(single_file):
            pass


def test_resolve_repo_remote_cleans_up_temp_clone_on_exit(
    tmp_path: Path, monkeypatch
) -> None:
    created_roots: list[Path] = []

    def fake_clone(repo_url: str, *, depth=None, dest_parent=None) -> Path:
        temp_root = Path(tempfile.mkdtemp(prefix="pp_test_clone_", dir=str(tmp_path)))
        created_roots.append(temp_root)
        repo_dir = temp_root / "repo"
        shutil.copytree(SAMPLE_REPO, repo_dir)
        return repo_dir

    monkeypatch.setattr("patchpilot.repo_resolver.clone_remote_repo", fake_clone)

    with resolve_repo("https://github.com/org/sample.git", shallow=True) as resolved:
        assert resolved.is_temporary is True
        assert (resolved.path / "payment.py").is_file()
        assert "python" in resolved.profile.languages
        assert created_roots[0].exists()

    # Temp directory is removed automatically when exiting the context manager.
    assert not created_roots[0].exists()


def test_clone_remote_repo_failure_cleans_up_and_raises(tmp_path: Path) -> None:
    before = {p.name for p in tmp_path.iterdir()}
    with pytest.raises(RepoResolutionError, match="Failed to clone"):
        clone_remote_repo(
            "https://invalid.local/does-not-exist.git",
            dest_parent=tmp_path,
        )
    after = {p.name for p in tmp_path.iterdir()}
    assert after == before


def test_cli_scan_and_migrate_accept_remote_repo_url(
    tmp_path: Path, monkeypatch
) -> None:
    clone_roots: list[Path] = []

    def fake_clone(repo_url: str, *, depth=None, dest_parent=None) -> Path:
        temp_root = Path(tempfile.mkdtemp(prefix="pp_cli_clone_", dir=str(tmp_path)))
        clone_roots.append(temp_root)
        repo_dir = temp_root / "repo"
        shutil.copytree(SAMPLE_REPO, repo_dir)
        return repo_dir

    sample_rule = MigrationRule(
        rule_id="RULE-001",
        old_symbol="charge_card",
        new_symbol="create_payment",
        transformation_logic="Replace charge_card with create_payment.",
        source_quote="charge_card removed",
    )

    def fake_extract(changelog_source: str, config: ProjectConfig | None = None):
        assert Path(changelog_source).is_file()
        return [sample_rule]

    def fake_patch(
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult:
        p = Path(file_path)
        orig = p.read_text(encoding="utf-8")
        if p.name == "payment.py":
            updated = (
                "from __future__ import annotations\n\n"
                "from fake_sdk import create_payment\n\n\n"
                "def process_order_payment(amount: float) -> dict[str, str]:\n"
                '    return create_payment(amount_cents=int(round(amount * 100)), currency="USD")\n'
            )
        elif p.name == "checkout.py" and error_context:
            updated = orig.replace(
                "if payment_ok is True:",
                'if isinstance(payment_ok, dict) and payment_ok.get("status") == "ok":',
            )
        else:
            updated = orig
        return PatchResult(
            file_path=file_path,
            original_code=orig,
            updated_code=updated,
            rule_ids_cited=["RULE-001"],
            explanation="Updated call.",
        )

    monkeypatch.setattr("patchpilot.repo_resolver.clone_remote_repo", fake_clone)
    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: fake_extract)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: fake_patch)

    scan_res = runner.invoke(
        app,
        [
            "scan",
            "--repo",
            "https://github.com/org/sample.git",
            "--changelog",
            "changelog.txt",
            "--json",
        ],
    )
    assert scan_res.exit_code == 0, scan_res.stdout
    scan_data = json.loads(scan_res.stdout)
    assert scan_data["impact"]["direct_files"] == ["payment.py"]
    assert scan_data["profile"]["languages"] == ["python"]
    assert not clone_roots[-1].exists()

    mig_res = runner.invoke(
        app,
        [
            "migrate",
            "--repo",
            "https://github.com/org/sample.git",
            "--changelog",
            "changelog.txt",
            "--yes",
        ],
    )
    assert mig_res.exit_code == 0, mig_res.stdout
    assert "Verified: All checks passed." in mig_res.stdout
    assert not clone_roots[-1].exists()

    # cleanup_temp_dir is safe on missing paths too.
    cleanup_temp_dir(tmp_path / "nonexistent")


def test_clone_remote_repo_retries_transient_schannel_eof_with_http1_shallow(
    tmp_path: Path, monkeypatch
) -> None:
    calls: list[list[str]] = []

    def fake_subprocess_run(cmd: list[str], capture_output: bool, text: bool):
        calls.append(cmd)
        clone_dir = Path(cmd[-1])
        if len(calls) == 1:
            clone_dir.mkdir(parents=True, exist_ok=True)
            (clone_dir / "partial.tmp").write_text("x", encoding="utf-8")
            return type(
                "Completed",
                (),
                {
                    "returncode": 128,
                    "stdout": "",
                    "stderr": "error: RPC failed; curl 56 schannel: server closed abruptly\nfatal: early EOF",
                },
            )()
        clone_dir.mkdir(parents=True, exist_ok=True)
        (clone_dir / "README.md").write_text("ok\n", encoding="utf-8")
        return type("Completed", (), {"returncode": 0, "stdout": "", "stderr": ""})()

    monkeypatch.setattr("patchpilot.repo_resolver.subprocess.run", fake_subprocess_run)

    cloned = clone_remote_repo("https://github.com/mozilla/MozDef", dest_parent=tmp_path)
    assert cloned.is_dir()
    assert cloned == cloned.resolve()
    assert (cloned / "README.md").is_file()
    assert len(calls) == 2
    assert "http.version=HTTP/1.1" in calls[1]
    assert "--depth" in calls[1]
    assert "--single-branch" in calls[1]
    cleanup_temp_dir(cloned.parent)
