"""Unit and CLI tests for Layer 2 (`patchpilot.dependency_scanner`)."""

from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from patchpilot.cli import app
from patchpilot.dependency_scanner import (
    classify_version_change,
    discover_dependency_changelog,
    parse_manifest_dependencies,
)
from patchpilot.models import MigrationRule, PatchResult, ProjectConfig

runner = CliRunner()


def test_parse_manifest_dependencies_and_import_correlation(tmp_path: Path) -> None:
    (tmp_path / "requirements.txt").write_text(
        "# Core deps\nopenai==0.28.1\nbeautifulsoup4>=4.12.0\nunused-lib==1.0.0\n-r dev.txt\n",
        encoding="utf-8",
    )
    (tmp_path / "pyproject.toml").write_text(
        '[project]\nname = "demo"\ndependencies = ["pydantic>=1.10,<2.0"]\n',
        encoding="utf-8",
    )
    (tmp_path / "package.json").write_text(
        json.dumps(
            {
                "dependencies": {"axios": "^0.27.2", "lodash": "^4.17.21"},
                "devDependencies": {"jest": "^29.0.0"},
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "app.py").write_text(
        "import openai\nfrom bs4 import BeautifulSoup\nfrom pydantic import BaseModel\n",
        encoding="utf-8",
    )
    (tmp_path / "client.ts").write_text(
        'import axios from "axios";\n',
        encoding="utf-8",
    )

    deps = parse_manifest_dependencies(tmp_path)
    by_key = {(d.ecosystem, d.name): d for d in deps}

    assert by_key[("pypi", "openai")].current_version == "0.28.1"
    assert by_key[("pypi", "openai")].is_imported is True
    assert by_key[("pypi", "beautifulsoup4")].is_imported is True
    assert by_key[("pypi", "pydantic")].is_imported is True
    assert by_key[("pypi", "unused-lib")].is_imported is False
    assert by_key[("npm", "axios")].is_imported is True
    assert by_key[("npm", "lodash")].is_imported is False
    assert by_key[("npm", "jest")].is_dev is True


def test_classify_version_change_cases() -> None:
    assert classify_version_change("==0.28.1", "0.28.1", "1.50.0") == "major"
    assert classify_version_change(">=1.10,<2.0", "1.10.12", "2.9.0") == "major"
    assert classify_version_change("==0.1.0", "0.1.0", "0.2.0") == "major"
    assert classify_version_change("^1.2.0", "1.2.0", "1.5.0") == "minor"
    assert classify_version_change("==1.2.0", "1.2.0", "1.2.4") == "patch"
    assert classify_version_change("", None, "2.0.0") == "unpinned"
    assert classify_version_change("==2.0.0", "2.0.0", "2.0.0") == "up_to_date"


def test_discover_dependency_changelog_fetches_pypi_npm_and_release_notes(
    tmp_path: Path,
) -> None:
    (tmp_path / "requirements.txt").write_text("openai==0.28.1\n", encoding="utf-8")
    (tmp_path / "package.json").write_text(
        json.dumps({"dependencies": {"axios": "^0.27.2"}}),
        encoding="utf-8",
    )
    (tmp_path / "main.py").write_text("import openai\n", encoding="utf-8")
    (tmp_path / "web.js").write_text('const axios = require("axios");\n', encoding="utf-8")

    def fake_http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
        if url == "https://pypi.org/pypi/openai/json":
            return 200, json.dumps(
                {
                    "info": {
                        "version": "1.50.0",
                        "project_urls": {
                            "Source": "https://github.com/openai/openai-python"
                        },
                    }
                }
            )
        if url.startswith("https://api.github.com/repos/openai/openai-python/releases"):
            return 200, json.dumps(
                [
                    {
                        "tag_name": "v1.0.0",
                        "body": "Breaking: replace openai.ChatCompletion.create with OpenAI().chat.completions.create.",
                    }
                ]
            )
        if url == "https://registry.npmjs.org/axios":
            return 200, json.dumps(
                {
                    "dist-tags": {"latest": "1.7.0"},
                    "repository": {"url": "git+https://github.com/axios/axios.git"},
                }
            )
        if url.startswith("https://api.github.com/repos/axios/axios/releases"):
            return 404, ""
        if url == "https://raw.githubusercontent.com/axios/axios/HEAD/CHANGELOG.md":
            return 200, "## 1.0.0\nBreaking change: strict JSON headers parsing."
        return 404, ""

    report = discover_dependency_changelog(tmp_path, http_get=fake_http_get)

    assert len(report.advisories) == 2
    adv_by_pkg = {a.package: a for a in report.advisories}
    assert adv_by_pkg["openai"].update_type == "major"
    assert "OpenAI().chat.completions.create" in adv_by_pkg["openai"].release_notes
    assert adv_by_pkg["axios"].update_type == "major"
    assert "strict JSON headers parsing" in adv_by_pkg["axios"].release_notes

    assert "## openai (pypi: 0.28.1 -> 1.50.0" in report.synthetic_changelog
    assert "## axios (npm: 0.27.2 -> 1.7.0" in report.synthetic_changelog


def test_discover_dependency_changelog_handles_missing_manifests_and_errors(
    tmp_path: Path,
) -> None:
    empty_report = discover_dependency_changelog(tmp_path)
    assert empty_report.dependencies == []
    assert empty_report.warnings

    (tmp_path / "requirements.txt").write_text("my-private-pkg==1.0.0\n", encoding="utf-8")

    def failing_http_get(url: str, headers: dict[str, str] | None = None) -> tuple[int, str]:
        return 503, "Service Unavailable"

    err_report = discover_dependency_changelog(tmp_path, http_get=failing_http_get)
    assert len(err_report.advisories) == 1
    assert err_report.advisories[0].update_type == "unknown"
    assert any("HTTP 503" in w for w in err_report.warnings)
    assert err_report.synthetic_changelog == ""


def test_cli_deps_scan_and_migrate_auto_discover_without_changelog(
    tmp_path: Path, monkeypatch
) -> None:
    (tmp_path / "requirements.txt").write_text("fake-sdk==1.0.0\n", encoding="utf-8")
    (tmp_path / "payment.py").write_text(
        "from fake_sdk import charge_card\n\ndef pay(x):\n    return charge_card(x)\n",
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
                        "body": "Breaking: charge_card removed; use create_payment(amount_cents=..., currency='USD').",
                    }
                ]
            )
        return 404, ""

    monkeypatch.setattr("patchpilot.dependency_scanner._default_http_get", fake_http_get)

    deps_res = runner.invoke(app, ["deps", "--repo", str(tmp_path), "--json"])
    assert deps_res.exit_code == 0
    deps_json = json.loads(deps_res.stdout)
    assert deps_json["advisories"][0]["package"] == "fake-sdk"
    assert deps_json["advisories"][0]["update_type"] == "major"

    seen_changelogs: list[str] = []

    def fake_extractor(
        changelog_source: str, config: ProjectConfig | None = None
    ) -> list[MigrationRule]:
        seen_changelogs.append(changelog_source)
        return [
            MigrationRule(
                rule_id="RULE-001",
                old_symbol="charge_card",
                new_symbol="create_payment",
                transformation_logic="Replace charge_card with create_payment.",
                source_quote="charge_card removed",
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
            explanation="Updated charge_card call.",
        )

    monkeypatch.setattr("patchpilot.cli._resolve_rule_extractor", lambda: fake_extractor)
    monkeypatch.setattr("patchpilot.cli._resolve_patch_file", lambda: fake_patcher)

    scan_res = runner.invoke(app, ["scan", "--repo", str(tmp_path), "--json"])
    assert scan_res.exit_code == 0
    scan_json = json.loads(scan_res.stdout)
    assert scan_json["dependencies"]["advisories"][0]["latest_version"] == "2.0.0"
    assert "payment.py" in scan_json["impact"]["direct_files"]
    assert "v2.0.0" in seen_changelogs[0]

    migrate_res = runner.invoke(app, ["migrate", "--repo", str(tmp_path), "--dry-run"])
    assert migrate_res.exit_code == 0
    assert "Dry run complete" in migrate_res.stdout
    assert "charge_card" in (tmp_path / "payment.py").read_text(encoding="utf-8")
