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


def test_resolves_dynamic_imports_from_variables_fstrings_dicts_loops_and_argparse(
    tmp_path: Path,
) -> None:
    pkg = tmp_path / "pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "gateway.py").write_text("def pay(x):\n    return charge_card(x)\n", encoding="utf-8")
    (tmp_path / "billing.py").write_text("def bill(x):\n    return charge_card(x)\n", encoding="utf-8")

    (tmp_path / "var_loader.py").write_text(
        "import importlib\n"
        'base = "pkg"\n'
        'mod = f"{base}.gateway"\n'
        "m = importlib.import_module(mod)\n"
        'attr = "charge_card"\n'
        "fn = getattr(m, attr)\n",
        encoding="utf-8",
    )
    (tmp_path / "dict_loop_loader.py").write_text(
        "import importlib\n"
        'HANDLERS = {"g": "pkg.gateway", "b": "billing"}\n'
        "def load(key: str):\n"
        "    return importlib.import_module(HANDLERS[key])\n"
        'for target in ("pkg.gateway", "billing"):\n'
        "    importlib.import_module(target)\n",
        encoding="utf-8",
    )
    (tmp_path / "cli_loader.py").write_text(
        "import argparse\n"
        "import importlib\n"
        "parser = argparse.ArgumentParser()\n"
        'parser.add_argument("--module-name", choices=["pkg.gateway", "billing"])\n'
        "args = parser.parse_args()\n"
        "importlib.import_module(args.module_name)\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.warnings == []
    assert ("var_loader.py", "pkg/gateway.py") in report.graph_edges
    assert ("dict_loop_loader.py", "pkg/gateway.py") in report.graph_edges
    assert ("dict_loop_loader.py", "billing.py") in report.graph_edges
    assert ("cli_loader.py", "pkg/gateway.py") in report.graph_edges
    assert ("cli_loader.py", "billing.py") in report.graph_edges
    assert "var_loader.py" in report.direct_files
    assert "dict_loop_loader.py" in report.downstream_files
    assert "cli_loader.py" in report.downstream_files


def test_resolves_js_const_dynamic_require(tmp_path: Path) -> None:
    (tmp_path / "payment.ts").write_text(
        "export function pay(x: number) { return chargeCard(x); }\n",
        encoding="utf-8",
    )
    (tmp_path / "runner.js").write_text(
        'const target = "./payment";\n'
        "const mod = require(target);\n"
        "module.exports = () => mod.pay(1);\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["chargeCard"])

    assert report.warnings == []
    assert ("runner.js", "payment.ts") in report.graph_edges
    assert report.direct_files == ["payment.ts"]
    assert report.downstream_files == ["runner.js"]


def test_resolves_cross_file_callers_subclasses_and_suppresses_getattr_noise(
    tmp_path: Path,
) -> None:
    alerts_dir = tmp_path / "alerts"
    alerts_dir.mkdir()
    (alerts_dir / "__init__.py").write_text("", encoding="utf-8")
    (alerts_dir / "ssh_alert.py").write_text(
        "class AlertSsh:\n"
        "    def run(self):\n"
        "        return charge_card(10)\n",
        encoding="utf-8",
    )

    # Base test case and helper loader take module/class names as parameters/class attrs.
    (tmp_path / "alert_test_case.py").write_text(
        "import importlib\n"
        "class AlertTestCase:\n"
        "    alert_filename = ''\n"
        "    alert_classname = ''\n"
        "    def run_test(self):\n"
        '        mod = importlib.import_module(self.alert_filename.replace(".py", ""))\n'
        "        cls = getattr(mod, self.alert_classname)\n"
        "        return cls()\n",
        encoding="utf-8",
    )
    (tmp_path / "test_ssh.py").write_text(
        "from alert_test_case import AlertTestCase\n"
        "class TestSshAlert(AlertTestCase):\n"
        '    alert_filename = "alerts.ssh_alert"\n'
        '    alert_classname = "AlertSsh"\n',
        encoding="utf-8",
    )

    # Cross-file helper function called with literal module & class strings.
    (tmp_path / "plugin_loader.py").write_text(
        "def load_alert(alert_module_name, alert_classname):\n"
        "    mod = __import__(alert_module_name)\n"
        "    return getattr(mod, alert_classname)\n",
        encoding="utf-8",
    )
    (tmp_path / "dispatcher.py").write_text(
        "from plugin_loader import load_alert\n"
        "def dispatch():\n"
        '    return load_alert("alerts.ssh_alert", "AlertSsh")\n',
        encoding="utf-8",
    )

    # Generic runtime getattr reflection should NOT pollute `warnings`.
    (tmp_path / "generic_reflect.py").write_text(
        "def pick_attr(obj, field_name):\n"
        "    return getattr(obj, field_name)\n",
        encoding="utf-8",
    )

    report = analyze_impact(str(tmp_path), target_symbols=["charge_card"])

    assert report.warnings == []
    assert ("alert_test_case.py", "alerts/ssh_alert.py") in report.graph_edges
    assert ("plugin_loader.py", "alerts/ssh_alert.py") in report.graph_edges
    assert "alerts/ssh_alert.py" in report.direct_files
    assert "alert_test_case.py" in report.downstream_files
    assert "plugin_loader.py" in report.downstream_files
    assert "dispatcher.py" in report.downstream_files
    assert "test_ssh.py" in report.test_files
