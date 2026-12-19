"""Unit tests for the interactive Knowledge Graph HTML visualizer."""

from __future__ import annotations

import json
import re
from pathlib import Path

from patchpilot.code_graph import analyze_impact
from patchpilot.models import ImpactReport
from patchpilot.ui.app import _code_language_for_path, _graphviz_source
from patchpilot.ui.graph_viz import (
    NODE_H,
    NODE_W,
    build_graph_payload,
    build_interactive_graph_html,
)

SAMPLE_REPO = Path(__file__).resolve().parent.parent / "sample_repo"


def test_build_graph_payload_scopes_large_repo_focus() -> None:
    edges = [(f"pkg/mod_{i}.py", f"pkg/mod_{i + 1}.py") for i in range(60)]
    edges.append(("checkout.py", "geo_ip.py"))
    edges.append(("test_geo.py", "checkout.py"))
    impact = ImpactReport(
        direct_files=["geo_ip.py"],
        downstream_files=["checkout.py"],
        test_files=["test_geo.py"],
        graph_edges=edges,
        symbol_locations={"geo_ip.py": [12, 29]},
        reasons={"geo_ip.py": "Calls deprecated metro_code attribute."},
    )

    payload = build_graph_payload(impact)
    assert payload["counts"]["direct"] == 1
    assert payload["counts"]["downstream"] == 1
    assert payload["counts"]["tests"] == 1
    assert payload["counts"]["total"] >= 60
    # Focus view keeps large repos legible by excluding unrelated gray nodes.
    assert payload["counts"]["focus"] < 10

    by_id = {n["id"]: n for n in payload["nodes"]}
    assert by_id["geo_ip.py"]["role"] == "direct"
    assert by_id["geo_ip.py"]["lines"] == [12, 29]
    assert "metro_code" in by_id["geo_ip.py"]["reason"]
    assert by_id["checkout.py"]["role"] == "downstream"
    assert by_id["test_geo.py"]["role"] == "test"
    assert by_id["pkg/mod_10.py"]["in_focus"] is False


def test_build_interactive_graph_html_renders_real_sample_repo() -> None:
    impact = analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"])
    html_doc = build_interactive_graph_html(impact)

    assert "<!DOCTYPE html>" in html_doc
    assert "Flow Lanes" in html_doc
    assert "Blast Orbit" in html_doc
    assert "Blast Focus" in html_doc
    assert "payment.py" in html_doc
    assert "checkout.py" in html_doc
    assert '"layered"' in html_doc
    assert '"radial"' in html_doc

    # Existing Classic Graphviz DOT export also remains intact with white edges.
    dot = _graphviz_source(impact)
    assert '"checkout.py" -> "payment.py"' in dot
    assert 'edge [color="#ffffff"' in dot
    assert _code_language_for_path("package.json") == "json"
    assert _code_language_for_path("client.ts") == "typescript"


def _extract_graph_json(html_doc: str) -> dict:
    match = re.search(r"const GRAPH = (\{.*?\});\n", html_doc, re.DOTALL)
    assert match is not None
    return json.loads(match.group(1).replace("<\\/", "</"))


def test_large_repo_layouts_have_no_overlaps_and_consistent_focus() -> None:
    edges = [(f"pkg/sub_{i // 15}/mod_{i}.py", f"pkg/sub_{(i + 1) // 15}/mod_{i + 1}.py") for i in range(163)]
    direct = [f"core/target_{i}.py" for i in range(4)]
    downstream = [f"app/caller_{i}.py" for i in range(4)]
    for i in range(4):
        edges.append((downstream[i], direct[i]))
    edges.append((direct[0], "pkg/sub_0/mod_0.py"))
    edges.append((downstream[1], "pkg/sub_5/mod_80.py"))

    impact = ImpactReport(
        direct_files=direct,
        downstream_files=downstream,
        test_files=[],
        graph_edges=edges,
        symbol_locations={direct[0]: [7]},
    )

    html_doc = build_interactive_graph_html(impact)
    graph = _extract_graph_json(html_doc)
    assert graph["counts"]["total"] == 172

    for scope_name in ("focus", "all"):
        nodes_in_scope = [
            n for n in graph["nodes"] if scope_name == "all" or n["in_focus"]
        ]
        for layout_name in ("layered", "radial"):
            coords = [
                (
                    n["layouts"][scope_name][layout_name]["x"],
                    n["layouts"][scope_name][layout_name]["y"],
                )
                for n in nodes_in_scope
            ]
            # Verify zero node card overlaps.
            for i in range(len(coords)):
                x1, y1 = coords[i]
                for j in range(i + 1, len(coords)):
                    x2, y2 = coords[j]
                    overlaps = abs(x1 - x2) < NODE_W and abs(y1 - y2) < NODE_H
                    assert not overlaps, (
                        f"Overlap in {scope_name}/{layout_name}: {nodes_in_scope[i]['id']} vs {nodes_in_scope[j]['id']}"
                    )

    # Full-repo Flow Lanes height stays compact (multi-column) instead of a 15,000px vertical needle.
    all_y = [n["layouts"]["all"]["layered"]["y"] for n in graph["nodes"]]
    assert (max(all_y) - min(all_y)) < 1400

    # Blast Focus Flow Lanes stays tight & centered regardless of 160+ repo context nodes.
    focus_nodes = [n for n in graph["nodes"] if n["in_focus"]]
    focus_y = [n["layouts"]["focus"]["layered"]["y"] for n in focus_nodes]
    focus_x = [n["layouts"]["focus"]["layered"]["x"] for n in focus_nodes]
    assert (max(focus_y) - min(focus_y)) < 500
    assert (max(focus_x) - min(focus_x)) < 1000
    assert len(graph["lane_headers"]["focus"]) >= 2


def test_streamlit_dashboard_renders_all_views_cleanly() -> None:
    from streamlit.testing.v1 import AppTest

    from patchpilot.models import MigrationRule, PatchResult, TestResult

    app_path = Path(__file__).resolve().parent.parent / "src" / "patchpilot" / "ui" / "app.py"
    at = AppTest.from_file(str(app_path), default_timeout=15)
    at.run()
    assert not at.exception
    assert len(at.markdown) > 0
    assert len(at.button) > 0

    impact = analyze_impact(str(SAMPLE_REPO), target_symbols=["charge_card"])
    rule = MigrationRule(
        rule_id="RULE-001",
        old_symbol="charge_card",
        new_symbol="charge_v2",
        transformation_logic="Replace deprecated symbol.",
        source_quote="charge_card is deprecated",
    )
    patch = PatchResult(
        file_path=str(SAMPLE_REPO / "payment.py"),
        original_code="x = 1",
        updated_code="x = 2",
        rule_ids_cited=["RULE-001"],
        explanation="Updated symbol.",
    )
    at.session_state["patchpilot_run"] = {
        "repo_path": str(SAMPLE_REPO),
        "rules": [rule],
        "impact": impact,
        "patches": [patch],
        "config": None,
        "profile": None,
        "dependency_report": None,
    }
    at.session_state["patchpilot_verified"] = {
        "repo_path": str(SAMPLE_REPO),
        "rules": [rule],
        "impact": impact,
        "patches": [patch],
        "changed_files": ["payment.py"],
        "test_result": TestResult(passed=True, exit_code=0, stdout="ok"),
    }

    for nav in ("overview", "graph", "rules", "diffs", "pr"):
        at.session_state["patchpilot_nav"] = nav
        at.run()
        assert not at.exception


