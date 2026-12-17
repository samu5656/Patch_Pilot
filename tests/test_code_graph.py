"""Unit tests for the deterministic AST Knowledge Graph (`patchpilot.code_graph`)."""

from __future__ import annotations

from pathlib import Path

import pytest

from patchpilot.code_graph import analyze_impact, build_dependency_graph


SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"


def test_analyze_impact_on_sample_repo() -> None:
    report = analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"])

    assert report.direct_files == ["payment.py"]
    assert report.downstream_files == ["checkout.py"]
    assert "test_app.py" in report.test_files
    assert ("checkout.py", "payment.py") in report.graph_edges
    assert ("payment.py", "fake_sdk.py") in report.graph_edges
    assert report.symbol_locations["payment.py"] == [10]
    assert "charge_card" in report.reasons["payment.py"]
    assert "payment.py" in report.reasons["checkout.py"]
    assert "payment.py" in report.reasons["test_app.py"]

    sig_report = analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card(amount)"])
    assert sig_report.direct_files == ["payment.py"]
    assert sig_report.downstream_files == ["checkout.py"]


def test_ignores_excluded_directories(tmp_path: Path) -> None:
    (tmp_path / "app.py").write_text("print('clean')\n", encoding="utf-8")
    venv_dir = tmp_path / ".venv" / "lib"
    venv_dir.mkdir(parents=True)
    (venv_dir / "third_party.py").write_text("charge_card(10)\n", encoding="utf-8")

    node_dir = tmp_path / "node_modules" / "pkg"
    node_dir.mkdir(parents=True)
    (node_dir / "script.py").write_text("charge_card(20)\n", encoding="utf-8")

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == []
    assert report.downstream_files == []
    assert report.symbol_locations == {}


def test_detects_attribute_and_aliased_calls(tmp_path: Path) -> None:
    (tmp_path / "attr_caller.py").write_text(
        "import sdk\nsdk.charge_card(42)\n", encoding="utf-8"
    )
    (tmp_path / "alias_caller.py").write_text(
        "from sdk import charge_card as old_charge\nold_charge(99)\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["alias_caller.py", "attr_caller.py"]
    assert report.symbol_locations["attr_caller.py"] == [2]
    assert report.symbol_locations["alias_caller.py"] == [2]


def test_resolves_relative_imports_and_multihop_downstream(tmp_path: Path) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "gateway.py").write_text(
        "def pay(x):\n    return charge_card(x)\n", encoding="utf-8"
    )
    (pkg / "service.py").write_text(
        "from .gateway import pay\ndef run():\n    return pay(5)\n",
        encoding="utf-8",
    )
    (tmp_path / "api.py").write_text(
        "from pkg.service import run\ndef endpoint():\n    return run()\n",
        encoding="utf-8",
    )
    (tmp_path / "test_api.py").write_text(
        "from api import endpoint\ndef test_ok():\n    assert endpoint()\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["pkg/gateway.py"]
    assert report.downstream_files == ["api.py", "pkg/service.py"]
    assert report.test_files == ["test_api.py"]


def test_skips_invalid_syntax_files_gracefully(tmp_path: Path) -> None:
    (tmp_path / "broken.py").write_text("def oops(:\n    pass\n", encoding="utf-8")
    (tmp_path / "valid.py").write_text("charge_card(1)\n", encoding="utf-8")

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["valid.py"]
    assert any("broken.py:1" in warning for warning in report.warnings)


def test_importlib_literal_resolves_local_dependency_edge(tmp_path: Path) -> None:
    (tmp_path / "payment.py").write_text(
        "def pay(amount):\n    return charge_card(amount)\n", encoding="utf-8"
    )
    (tmp_path / "loader.py").write_text(
        "import importlib\nmodule = importlib.import_module('payment')\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert ("loader.py", "payment.py") in report.graph_edges
    assert "loader.py" in report.downstream_files
    assert "Dynamically imports local module" in report.reasons["loader.py"]


def test_getattr_literal_records_deprecated_symbol_location(tmp_path: Path) -> None:
    (tmp_path / "reflective.py").write_text(
        'sdk = object()\nhandler = getattr(sdk, "charge_card")\n', encoding="utf-8"
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["reflective.py"]
    assert report.symbol_locations["reflective.py"] == [2]
    assert "getattr()" in report.reasons["reflective.py"]


def test_dynamic_import_target_adds_manual_review_warning(tmp_path: Path) -> None:
    (tmp_path / "loader.py").write_text(
        'import importlib\nmodule = importlib.import_module(f"{provider}_pay")\n',
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert any("loader.py:2" in warning for warning in report.warnings)
    assert any("dynamic import target" in warning for warning in report.warnings)


def test_reexports_are_reported_as_downstream_with_a_reason(tmp_path: Path) -> None:
    (tmp_path / "payment.py").write_text(
        "def pay():\n    return charge_card(1)\n", encoding="utf-8"
    )
    (tmp_path / "legacy_api.py").write_text(
        "from payment import pay as public_pay\n", encoding="utf-8"
    )
    (tmp_path / "service.py").write_text(
        "from legacy_api import public_pay\ndef checkout():\n    return public_pay()\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["payment.py"]
    assert report.downstream_files == ["legacy_api.py", "service.py"]
    assert "legacy_api.py" in report.reasons["service.py"]
    assert "Imports local module" in report.reasons["service.py"]


def test_unreadable_file_adds_warning(tmp_path: Path, monkeypatch) -> None:
    (tmp_path / "unreadable.py").write_text("charge_card(1)\n", encoding="utf-8")
    (tmp_path / "valid.py").write_text("charge_card(2)\n", encoding="utf-8")
    original_read_text = Path.read_text

    def read_text_with_permission_error(path: Path, *args, **kwargs):
        if path.name == "unreadable.py":
            raise PermissionError("access denied")
        return original_read_text(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", read_text_with_permission_error)

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.direct_files == ["valid.py"]
    assert any("unreadable.py" in warning and "could not be read" in warning for warning in report.warnings)


def test_build_dependency_graph_and_missing_repo(tmp_path: Path) -> None:
    (tmp_path / "a.py").write_text("import b\n", encoding="utf-8")
    (tmp_path / "b.py").write_text("x = 1\n", encoding="utf-8")

    graph = build_dependency_graph(str(tmp_path))
    assert ("a.py", "b.py") in graph.edges()

    with pytest.raises(FileNotFoundError):
        analyze_impact(str(tmp_path / "does_not_exist"), target_symbols=["charge_card"])


def test_tree_sitter_js_ts_blast_radius(tmp_path: Path) -> None:
    (tmp_path / "payment.ts").write_text(
        'import { chargeCard as oldCharge } from "./sdk";\n'
        "export function pay(amount: number) {\n"
        "  return oldCharge(amount);\n"
        "}\n",
        encoding="utf-8",
    )
    (tmp_path / "checkout.tsx").write_text(
        'import { pay } from "./payment";\n'
        "export function CheckoutButton() { return pay(50); }\n",
        encoding="utf-8",
    )
    (tmp_path / "legacy.js").write_text(
        'const { pay } = require("./payment");\n'
        "module.exports = () => pay(10);\n",
        encoding="utf-8",
    )
    (tmp_path / "checkout.test.ts").write_text(
        'import { CheckoutButton } from "./checkout";\n'
        "test('ok', () => CheckoutButton());\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["chargeCard"])

    assert report.direct_files == ["payment.ts"]
    assert report.downstream_files == ["checkout.tsx", "legacy.js"]
    assert report.test_files == ["checkout.test.ts"]
    assert report.symbol_locations["payment.ts"] == [3]


def test_detects_http_endpoint_strings_in_python_and_ts(tmp_path: Path) -> None:
    (tmp_path / "payment_client.py").write_text(
        'def charge(client, amount: int):\n    return client.post("/v1/charges", json={"amount": amount})\n',
        encoding="utf-8",
    )
    (tmp_path / "checkout.py").write_text(
        "from payment_client import charge\ndef run(c): return charge(c, 100)\n",
        encoding="utf-8",
    )
    (tmp_path / "invoice.py").write_text(
        "from payment_client import charge\ndef bill(c): return charge(c, 200)\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["POST /v1/charges"])
    assert report.direct_files == ["payment_client.py"]
    assert report.downstream_files == ["checkout.py", "invoice.py"]
    assert report.symbol_locations["payment_client.py"] == [2]
