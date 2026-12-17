"""Unit and CLI tests for Layer 3 (manifest updates & isolated test environments)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.dependency_scanner import (
    DependencyAdvisory,
    generate_manifest_patches,
)
from patchpilot.env_manager import isolated_test_env
from patchpilot.models import MigrationRule, PatchResult, ProjectConfig
from patchpilot.test_runner import _build_command

runner = CliRunner()


def test_generate_manifest_patches_updates_requirements_pyproject_and_package_json(
    tmp_path: Path,
) -> None:
    (tmp_path / "requirements.txt").write_text(
        "# Core libs\nopenai==0.28.1  # old pin\npydantic[email]>=1.10,<2.0; python_version>='3.10'\npytest>=8.0.0\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "app"\ndependencies = ["openai==0.28.1", "httpx>=0.27.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "name": "web",
                "dependencies": {"axios": "^0.27.2", "chalk": "^5.3.0"},
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    advisories = [
        DependencyAdvisory(
            package="openai",
            ecosystem="pypi",
            manifest_file="requirements.txt",
            current_spec="==0.28.1",
            current_version="0.28.1",
            latest_version="1.50.0",
            update_type="major",
            is_imported=True,
            release_notes="Breaking v1 client.",
        ),
        DependencyAdvisory(
            package="pydantic",
            ecosystem="pypi",
            manifest_file="requirements.txt",
            current_spec=">=1.10,<2.0",
            current_version="1.10",
            latest_version="2.9.0",
            update_type="major",
            is_imported=True,
            release_notes="Breaking v2 models.",
        ),
        DependencyAdvisory(
            package="axios",
            ecosystem="npm",
            manifest_file="package.json",
            current_spec="^0.27.2",
            current_version="0.27.2",
            latest_version="1.7.0",
            update_type="major",
            is_imported=True,
            release_notes="Axios v1.",
        ),
        DependencyAdvisory(
            package="pytest",
            ecosystem="pypi",
            manifest_file="requirements.txt",
            current_spec=">=8.0.0",
            current_version="8.0.0",
            latest_version="8.3.0",
            update_type="minor",
            is_imported=False,
            release_notes="",
        ),
    ]

    patches = generate_manifest_patches(tmp_path, advisories)
    by_file = {p.file_path: p for p in patches}

    assert "requirements.txt" in by_file
    assert "openai==1.50.0  # old pin" in by_file["requirements.txt"].updated_code
    assert (
        "pydantic[email]>=2.9.0; python_version>='3.10'"
        in by_file["requirements.txt"].updated_code
    )
    assert "pytest>=8.0.0" in by_file["requirements.txt"].updated_code

    assert "pyproject.toml" in by_file
    assert '"openai==1.50.0"' in by_file["pyproject.toml"].updated_code
    assert '"httpx>=0.27.0"' in by_file["pyproject.toml"].updated_code

    assert "package.json" in by_file
    updated_pkg = json.loads(by_file["package.json"].updated_code)
    assert updated_pkg["dependencies"]["axios"] == "^1.7.0"
    assert updated_pkg["dependencies"]["chalk"] == "^5.3.0"

    # Non-mutating until explicitly applied.
    assert "openai==0.28.1" in (tmp_path / "requirements.txt").read_text(encoding="utf-8")


def test_isolated_test_env_runs_outside_repo_and_cleans_up(
    tmp_path: Path, monkeypatch
) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "requirements.txt").write_text("requests>=2.31.0\n", encoding="utf-8")
    (repo / "package.json").write_text('{"name": "app"}\n', encoding="utf-8")

    commands: list[list[str]] = []

    def fake_run_install_step(
        cmd: list[str], *, cwd: Path, timeout: int
    ) -> tuple[bool, str]:
        commands.append(cmd)
        if len(cmd) >= 3 and cmd[1:3] == ["-m", "venv"]:
            venv_dir = Path(cmd[3])
            (venv_dir / "Scripts").mkdir(parents=True, exist_ok=True)
            (venv_dir / "bin").mkdir(parents=True, exist_ok=True)
            (venv_dir / "Scripts" / "python.exe").write_text("", encoding="utf-8")
            (venv_dir / "bin" / "python").write_text("", encoding="utf-8")
        return True, "ok"

    monkeypatch.setattr("patchpilot.env_manager._run_install_step", fake_run_install_step)
    monkeypatch.setattr("patchpilot.env_manager.shutil.which", lambda name: "npm")

    env_dir_seen: Path | None = None
    with isolated_test_env(repo, enabled=True) as env:
        assert env.prepared is True
        assert env.ecosystem == "mixed"
        assert env.python_executable is not None
        assert env.env_dir is not None
        env_dir_seen = Path(env.env_dir)
        assert env_dir_seen.is_dir()
        assert not (repo / ".venv").exists()
        assert any("pip install pytest" in step for step in env.installed_steps)
        assert any("pip install -r requirements.txt" in step for step in env.installed_steps)
        assert any("npm install" in step for step in env.installed_steps)

    assert env_dir_seen is not None
    assert not env_dir_seen.exists()
    assert len(commands) == 4


def test_build_command_uses_isolated_python_executable(tmp_path: Path) -> None:
    custom_py = "/tmp/isolated/bin/python"
    assert _build_command(None, "local", tmp_path, python_executable=custom_py) == [
        custom_py,
        "-m",
        "pytest",
    ]
    assert _build_command(
        "pytest -q", "local", tmp_path, python_executable=custom_py
    ) == [custom_py, "-m", "pytest", "-q"]
    assert _build_command(
        "python -m unittest", "local", tmp_path, python_executable=custom_py
    ) == [custom_py, "-m", "unittest"]


def test_cli_migrate_updates_manifest_and_rolls_back_on_failure(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "requirements.txt").write_text("fake-sdk==1.0.0\n", encoding="utf-8")
    (tmp_path / "payment.py").write_text(
        "from fake_sdk import charge_card\n\ndef pay(x):\n    return charge_card(x)\n",
        encoding="utf-8",
    )
    (tmp_path / "test_payment.py").write_text(
        "from payment import pay\n\ndef test_ok():\n    assert pay(1) == 2\n",
        encoding="utf-8",
    )

    def fake_http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
        if url == "https://pypi.org/pypi/fake-sdk/json":
            return 200, json.dumps(
                {
                    "info": {
                        "version": "2.0.0",
                        "project_urls": {"Source": "https://github.com/acme/fake-sdk"},
                    }
                }
            )
        if url.startswith("https://api.github.com/repos/acme/fake-sdk/releases"):
            return 200, json.dumps(
                [
                    {
                        "tag_name": "v2.0.0",
                        "body": "Breaking: replace charge_card with create_payment.",
                    }
                ]
            )
        return 404, ""

    def fake_extractor(
        changelog_source: str, config: ProjectConfig | None = None
    ) -> list[MigrationRule]:
        return [
            MigrationRule(
                rule_id="RULE-001",
                old_symbol="charge_card",
                new_symbol="create_payment",
                transformation_logic="Replace charge_card with create_payment.",
                source_quote="replace charge_card with create_payment",
            )
        ]

    def fake_patcher(
        file_path: str,
        rules: list[MigrationRule],
        error_context: str | None = None,
        config: ProjectConfig | None = None,
    ) -> PatchResult:
        orig = Path(file_path).read_text(encoding="utf-8")
        return PatchResult(
            file_path=file_path,
            original_code=orig,
            updated_code=orig.replace("charge_card", "create_payment"),
            rule_ids_cited=["RULE-001"],
            explanation="Migrated charge_card.",
        )

    monkeypatch.setattr("patchpilot.dependency_scanner._default_http_get", fake_http_get)
    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: fake_patcher)

    # Case 1: Tests fail -> BOTH payment.py and requirements.txt must be rolled back!
    monkeypatch.setattr(
        "patchpilot.cli.run_and_heal",
        lambda repo_path, **kwargs: (
            __import__("patchpilot.models", fromlist=["TestResult"]).TestResult(
                passed=False, exit_code=1, stdout="FAILED", stderr=""
            ),
            [],
        ),
    )
    fail_res = runner.invoke(app, ["migrate", "--repo", str(tmp_path), "--yes"])
    assert fail_res.exit_code == 1
    assert "Rolled back all edits" in fail_res.stdout
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "fake-sdk==1.0.0\n"
    assert "charge_card" in (tmp_path / "payment.py").read_text(encoding="utf-8")

    # Case 2: Tests pass with --install-deps -> updates BOTH code and manifest!
    observed_python: list[str | None] = []

    def fake_prepare(repo_path: str | Path, *, timeout: int = 180):
        return __import__(
            "patchpilot.env_manager", fromlist=["EnvSetupResult"]
        ).EnvSetupResult(
            prepared=True,
            ecosystem="python",
            python_executable="/fake/venv/python",
            installed_steps=["pip install pytest"],
        )

    def passing_heal(repo_path: str, **kwargs):
        observed_python.append(kwargs.get("python_executable"))
        return (
            __import__("patchpilot.models", fromlist=["TestResult"]).TestResult(
                passed=True, exit_code=0, stdout="1 passed", stderr=""
            ),
            [],
        )

    monkeypatch.setattr("patchpilot.env_manager.prepare_isolated_test_env", fake_prepare)
    monkeypatch.setattr("patchpilot.cli.run_and_heal", passing_heal)

    ok_res = runner.invoke(
        app, ["migrate", "--repo", str(tmp_path), "--yes", "--install-deps"]
    )
    assert ok_res.exit_code == 0
    assert observed_python == ["/fake/venv/python"]
    assert (tmp_path / "requirements.txt").read_text(encoding="utf-8") == "fake-sdk==2.0.0\n"
    assert "create_payment" in (tmp_path / "payment.py").read_text(encoding="utf-8")
