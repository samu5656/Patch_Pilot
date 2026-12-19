"""Streamlit dashboard for inspecting and running PatchPilot migrations.

The dashboard coordinates existing backend modules (dependency intelligence,
rule extraction, Knowledge Graph impact analysis, surgical editing, sandbox
verification, and PR automation) with an interactive visual workspace.
"""

from __future__ import annotations

import difflib
import html
import inspect
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

try:
    import streamlit as st
    import streamlit.components.v1 as components
except ImportError:  # Keep the core package importable without the optional UI extra.
    st = None  # type: ignore[assignment]
    components = None  # type: ignore[assignment]

from patchpilot.ui.graph_viz import build_interactive_graph_html


def _graphviz_source(impact: Any) -> str:
    """Build Graphviz DOT using impact results and all dependency edges."""
    direct = set(impact.direct_files)
    downstream = set(impact.downstream_files)
    nodes = set(direct) | downstream
    for source, target in impact.graph_edges:
        nodes.update((source, target))

    def quote(value: str) -> str:
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'

    lines = [
        "digraph PatchPilot {",
        "  rankdir=LR;",
        '  graph [bgcolor="transparent", ranksep="0.75", nodesep="0.35", splines="true"];',
        '  node [shape=box, style="rounded,filled", fontname="sans-serif", fontsize=11, margin="0.14,0.08"];',
        '  edge [color="#ffffff", fontcolor="#ffffff", arrowsize=0.8, penwidth=1.2];',
    ]
    for node in sorted(nodes):
        if node in direct:
            color, fill = "#b45309", "#fef3c7"  # Direct: amber/yellow.
        elif node in downstream:
            color, fill = "#1d4ed8", "#dbeafe"  # Downstream: blue.
        else:
            color, fill = "#6b7280", "#e5e7eb"  # Unchanged: gray.
        lines.append(
            f"  {quote(node)} [label={quote(node)}, color={quote(color)}, "
            f"fillcolor={quote(fill)}];"
        )
    for source, target in sorted(impact.graph_edges):
        lines.append(f"  {quote(source)} -> {quote(target)};")
    lines.append("}")
    return "\n".join(lines)


def _inject_theme_css() -> None:
    """Apply warm off-white, olive-green, and sage developer-workspace styling."""
    st.markdown(
        """
<style>
:root {
  --pp-bg: #f6f5ef;
  --pp-surface: #ffffff;
  --pp-sidebar: #fbfbf7;
  --pp-olive: #465c32;
  --pp-olive-hover: #384b28;
  --pp-sage: #e8efe0;
  --pp-sage-strong: #d7e3ca;
  --pp-border: #dfe3d8;
  --pp-text: #1f241d;
  --pp-muted: #5f685a;
  --pp-success-bg: #e7f2ea;
  --pp-success-fg: #2f6b3f;
  --pp-warn-bg: #fbf2df;
  --pp-warn-fg: #9a5b13;
  --pp-err-bg: #fbeaea;
  --pp-err-fg: #a63a3a;
}

/* Hide noisy Streamlit chrome while preserving sidebar toggle */
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
#MainMenu,
.stDeployButton,
footer {
  display: none !important;
  visibility: hidden !important;
  height: 0 !important;
}
header[data-testid="stHeader"] {
  background: transparent !important;
}

/* Warm off-white / ivory workspace canvas */
.stApp,
[data-testid="stAppViewContainer"] {
  background-color: var(--pp-bg) !important;
  color: var(--pp-text) !important;
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
}
[data-testid="stMainBlockContainer"],
.block-container {
  padding-top: 1.2rem !important;
  padding-bottom: 2.5rem !important;
  max-width: 1260px !important;
}

/* Typography defaults */
.stApp h1, .stApp h2, .stApp h3, .stApp h4,
.stApp p, .stApp li, .stApp span, .stApp label {
  color: var(--pp-text);
}
.stCaption, [data-testid="stCaptionContainer"] p {
  color: var(--pp-muted) !important;
}

/* Sidebar styling */
[data-testid="stSidebar"],
section[data-testid="stSidebar"] > div:first-child {
  background-color: var(--pp-sidebar) !important;
  border-right: 1px solid var(--pp-border) !important;
}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {
  padding-top: 1rem !important;
}
.pp-side-brand {
  display: flex;
  align-items: center;
  gap: 10px;
  padding: 2px 4px 14px 4px;
  margin-bottom: 10px;
  border-bottom: 1px solid var(--pp-border);
}
.pp-side-logo {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  width: 34px;
  height: 34px;
  border-radius: 10px;
  background: linear-gradient(135deg, #4d6438 0%, #3b4f29 100%);
  color: #ffffff;
  flex-shrink: 0;
  box-shadow: 0 2px 6px rgba(59, 79, 41, 0.22);
}
.pp-side-title {
  font-size: 1.08rem;
  font-weight: 700;
  letter-spacing: -0.02em;
  color: #1f241d;
  line-height: 1.15;
}
.pp-side-sub {
  font-size: 0.72rem;
  color: var(--pp-muted);
  margin-top: 2px;
}

/* Sidebar navigation buttons */
[data-testid="stSidebar"] .stButton > button {
  justify-content: flex-start !important;
  text-align: left !important;
  border-radius: 9px !important;
  padding: 0.5rem 0.8rem !important;
  font-size: 0.86rem !important;
  box-shadow: none !important;
  margin-bottom: 2px !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] {
  background-color: var(--pp-sage) !important;
  border: 1px solid var(--pp-sage-strong) !important;
  color: #2b3b1e !important;
  font-weight: 600 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="primary"] p,
[data-testid="stSidebar"] button[data-testid="stBaseButton-primary"] p {
  color: #2b3b1e !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"],
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"] {
  background-color: transparent !important;
  border: 1px solid transparent !important;
  color: #4b5346 !important;
  font-weight: 500 !important;
}
[data-testid="stSidebar"] .stButton > button[kind="secondary"]:hover,
[data-testid="stSidebar"] button[data-testid="stBaseButton-secondary"]:hover {
  background-color: #f0f3ea !important;
  color: #1f241d !important;
}

.pp-side-footer {
  margin-top: 18px;
  padding: 14px;
  border-radius: 12px;
  background: linear-gradient(145deg, #f1f5ea 0%, #e1ead5 100%);
  border: 1px solid #d3dec5;
}
.pp-side-footer-title {
  font-size: 0.82rem;
  font-weight: 600;
  color: #2d3c20;
}
.pp-side-footer-sub {
  font-size: 0.74rem;
  color: #5b6752;
  margin-top: 2px;
}

/* Top header strip */
.pp-topbar {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 12px;
  padding: 0 0 12px 0;
  margin: 0 0 14px 0;
  border-bottom: 1px solid var(--pp-border);
}
.pp-topbar-left {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 10px;
}
.pp-repo-chip {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  background: #ffffff;
  border: 1px solid var(--pp-border);
  border-radius: 999px;
  padding: 5px 12px;
  font-size: 0.82rem;
  font-weight: 600;
  color: var(--pp-text);
  box-shadow: 0 1px 2px rgba(31, 38, 30, 0.04);
}
.pp-status-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border-radius: 999px;
  padding: 4px 11px;
  font-size: 0.78rem;
  font-weight: 600;
}
.pp-status-dot {
  width: 7px;
  height: 7px;
  border-radius: 50%;
  display: inline-block;
}
.pp-status-ok {
  background: var(--pp-success-bg);
  border: 1px solid #c5dfc9;
  color: var(--pp-success-fg);
}
.pp-status-ok .pp-status-dot { background: #3b804e; }
.pp-status-idle {
  background: #f0f1ea;
  border: 1px solid var(--pp-border);
  color: var(--pp-muted);
}
.pp-status-idle .pp-status-dot { background: #8a9483; }

/* Welcome hero banner */
.pp-hero {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  justify-content: space-between;
  gap: 18px;
  padding: 20px 24px;
  margin-bottom: 18px;
  border-radius: 16px;
  background: linear-gradient(125deg, #ffffff 0%, #f5f8ef 64%, #e3ecd7 100%);
  border: 1px solid #dce2d2;
  box-shadow: 0 4px 18px rgba(31, 38, 30, 0.04);
}
.pp-hero-left {
  display: flex;
  align-items: center;
  gap: 16px;
}
.pp-hero-icon {
  width: 50px;
  height: 50px;
  border-radius: 13px;
  background: #3f522e;
  color: #ffffff;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  flex-shrink: 0;
  box-shadow: 0 4px 12px rgba(63, 82, 46, 0.22);
}
.pp-hero-title {
  margin: 0;
  font-size: 1.42rem;
  font-weight: 700;
  letter-spacing: -0.025em;
  color: #1f241d;
}
.pp-hero-sub {
  margin: 3px 0 0 0;
  font-size: 0.9rem;
  color: #5b6456;
}
.pp-hero-stats {
  display: flex;
  flex-wrap: wrap;
  gap: 24px;
}
.pp-hero-stat-label {
  font-size: 0.74rem;
  font-weight: 600;
  color: #5f685a;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
.pp-hero-stat-val {
  font-size: 1.45rem;
  font-weight: 700;
  color: #1f241d;
  font-variant-numeric: tabular-nums;
  margin-top: 2px;
}

/* White surface cards */
.pp-card {
  background: var(--pp-surface);
  border: 1px solid var(--pp-border);
  border-radius: 14px;
  padding: 18px 20px;
  margin-bottom: 14px;
  box-shadow: 0 2px 10px rgba(31, 38, 30, 0.035);
}
.pp-card-header {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 10px;
  margin-bottom: 12px;
}
.pp-card-title {
  font-size: 0.98rem;
  font-weight: 700;
  color: #1f241d;
  display: inline-flex;
  align-items: center;
  gap: 8px;
}
.pp-badge {
  display: inline-flex;
  align-items: center;
  gap: 4px;
  padding: 2px 9px;
  border-radius: 999px;
  font-size: 0.72rem;
  font-weight: 600;
}
.pp-badge-ok { background: var(--pp-success-bg); color: var(--pp-success-fg); border: 1px solid #c5dfc9; }
.pp-badge-warn { background: var(--pp-warn-bg); color: var(--pp-warn-fg); border: 1px solid #ebd4a7; }
.pp-badge-err { background: var(--pp-err-bg); color: var(--pp-err-fg); border: 1px solid #ebc6c6; }
.pp-badge-sage { background: var(--pp-sage); color: #354725; border: 1px solid var(--pp-sage-strong); }
.pp-badge-muted { background: #f2f3ed; color: #5f685a; border: 1px solid var(--pp-border); }

.pp-kv-row {
  display: flex;
  align-items: center;
  justify-content: space-between;
  padding: 7px 0;
  border-bottom: 1px solid #f0f2ea;
  font-size: 0.85rem;
}
.pp-kv-row:last-child { border-bottom: none; }
.pp-kv-label { color: #4e5749; }
.pp-kv-val { font-weight: 700; color: #1f241d; font-variant-numeric: tabular-nums; }

/* Journey vertical stepper */
.pp-step {
  display: flex;
  align-items: flex-start;
  gap: 10px;
  padding: 7px 0;
}
.pp-step-dot {
  width: 20px;
  height: 20px;
  border-radius: 50%;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  font-size: 11px;
  font-weight: 700;
  flex-shrink: 0;
  margin-top: 1px;
}
.pp-step-done { background: #3f5c2d; color: #ffffff; }
.pp-step-active { background: var(--pp-sage); color: #354725; border: 2px solid #465c32; }
.pp-step-todo { background: #f1f2ec; color: #8a9483; border: 1px solid #d9ddd0; }
.pp-step-title { font-size: 0.86rem; font-weight: 600; color: #1f241d; line-height: 1.25; }
.pp-step-sub { font-size: 0.75rem; color: var(--pp-muted); margin-top: 1px; }

/* Horizontal verification pipeline */
.pp-pipeline {
  display: grid;
  grid-template-columns: repeat(4, minmax(0, 1fr));
  gap: 10px;
  margin-top: 6px;
}
.pp-pipe-node {
  background: #fafbf7;
  border: 1px solid var(--pp-border);
  border-radius: 10px;
  padding: 10px 12px;
  text-align: center;
}
.pp-pipe-node.done {
  background: #f2f7ee;
  border-color: #c7d9b8;
}
.pp-pipe-label { font-size: 0.8rem; font-weight: 600; color: #1f241d; margin-top: 4px; }
.pp-pipe-state { font-size: 0.72rem; color: var(--pp-muted); margin-top: 2px; }

/* PR readiness banner */
.pp-pr-banner {
  display: flex;
  align-items: center;
  gap: 14px;
  padding: 18px 20px;
  border-radius: 14px;
  background: linear-gradient(135deg, #eef3e5 0%, #e1ead4 100%);
  border: 1px solid #cfd9c1;
  margin-bottom: 12px;
}
.pp-pr-title { font-size: 1rem; font-weight: 700; color: #1f241d; margin: 0; }
.pp-pr-sub { font-size: 0.84rem; color: #4e5947; margin: 3px 0 0 0; }

/* Forms, expanders & inputs */
[data-testid="stForm"] {
  background: #ffffff !important;
  border: 1px solid var(--pp-border) !important;
  border-radius: 14px !important;
  padding: 18px 20px !important;
  box-shadow: 0 2px 10px rgba(31, 38, 30, 0.035) !important;
}
[data-testid="stExpander"] {
  background: #ffffff !important;
  border: 1px solid var(--pp-border) !important;
  border-radius: 12px !important;
  box-shadow: 0 1px 4px rgba(31, 38, 30, 0.03) !important;
}
[data-testid="stExpander"] summary {
  color: var(--pp-text) !important;
  font-size: 0.92rem !important;
  font-weight: 600 !important;
}
[data-testid="stTextInput"] input,
[data-testid="stTextArea"] textarea {
  background-color: #fbfbf8 !important;
  color: var(--pp-text) !important;
  border: 1px solid #d5dacd !important;
  border-radius: 8px !important;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace !important;
  font-size: 0.85rem !important;
}
[data-testid="stTextInput"] input:focus,
[data-testid="stTextArea"] textarea:focus {
  border-color: var(--pp-olive) !important;
  box-shadow: 0 0 0 2px rgba(70, 92, 50, 0.16) !important;
  background-color: #ffffff !important;
}
[data-testid="stWidgetLabel"] label,
[data-testid="stWidgetLabel"] p {
  color: #3f473a !important;
  font-size: 0.83rem !important;
  font-weight: 600 !important;
}

/* Primary olive-green & secondary sage-green buttons (main area) */
[data-testid="stMain"] .stButton > button[kind="primary"],
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"],
[data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"] {
  background-color: var(--pp-olive) !important;
  border: 1px solid #3a4d29 !important;
  color: #ffffff !important;
  border-radius: 9px !important;
  font-size: 0.86rem !important;
  font-weight: 600 !important;
  padding: 0.5rem 1.15rem !important;
  box-shadow: 0 2px 6px rgba(58, 77, 41, 0.18) !important;
  transition: background-color 0.15s ease, transform 0.12s ease !important;
}
[data-testid="stMain"] .stButton > button[kind="primary"] p,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button p,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"] p,
[data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"] p {
  color: #ffffff !important;
}
[data-testid="stMain"] .stButton > button[kind="primary"]:hover,
[data-testid="stMain"] [data-testid="stFormSubmitButton"] > button:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-primaryFormSubmit"]:hover {
  background-color: var(--pp-olive-hover) !important;
  border-color: #2f3f21 !important;
}
[data-testid="stMain"] .stButton > button[kind="secondary"],
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"] {
  background-color: #edf2e6 !important;
  border: 1px solid #ced8c1 !important;
  color: #344524 !important;
  border-radius: 9px !important;
  font-size: 0.84rem !important;
  font-weight: 600 !important;
}
[data-testid="stMain"] .stButton > button[kind="secondary"]:hover,
[data-testid="stMain"] button[data-testid="stBaseButton-secondary"]:hover {
  background-color: #e2ead7 !important;
  border-color: #bccaa9 !important;
}
[data-testid="stCheckbox"] input:checked + div,
[data-baseweb="checkbox"] span[aria-checked="true"] {
  background-color: var(--pp-olive) !important;
  border-color: var(--pp-olive) !important;
}
[data-testid="stCheckbox"] [data-baseweb="checkbox"] > div:first-child {
  border-color: #aeb6a4 !important;
  border-radius: 4px !important;
}

/* Tabs */
[data-baseweb="tab-list"] {
  gap: 6px !important;
  border-bottom: 1px solid var(--pp-border) !important;
  margin-bottom: 14px !important;
}
[data-baseweb="tab"] {
  color: var(--pp-muted) !important;
  font-size: 0.86rem !important;
  font-weight: 600 !important;
  padding: 8px 14px !important;
  background: transparent !important;
}
[data-baseweb="tab"][aria-selected="true"] {
  color: var(--pp-olive) !important;
}
[data-baseweb="tab-highlight"] {
  background-color: var(--pp-olive) !important;
  height: 2.5px !important;
}

/* KPI metric tiles */
[data-testid="stMetric"] {
  background: #ffffff !important;
  border: 1px solid var(--pp-border) !important;
  border-radius: 12px !important;
  padding: 12px 16px !important;
  box-shadow: 0 1px 4px rgba(31, 38, 30, 0.03) !important;
}
[data-testid="stMetricLabel"] {
  color: var(--pp-muted) !important;
  font-size: 0.75rem !important;
  font-weight: 600 !important;
  text-transform: uppercase;
  letter-spacing: 0.04em;
}
[data-testid="stMetricValue"] {
  color: #1f241d !important;
  font-size: 1.48rem !important;
  font-weight: 700 !important;
  font-variant-numeric: tabular-nums;
}

/* Code blocks & tables */
[data-testid="stCode"],
[data-testid="stDataFrame"] {
  border: 1px solid var(--pp-border) !important;
  border-radius: 10px !important;
  background: #ffffff !important;
}
[data-testid="stCode"] pre {
  overflow-x: auto !important;
  overflow-y: visible !important;
}
[data-baseweb="tab-panel"] {
  overflow: visible !important;
  height: auto !important;
}

/* Profile pills */
.pp-pill-row {
  display: flex;
  flex-wrap: wrap;
  gap: 7px;
  margin: 6px 0 16px 0;
}
.pp-pill {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: 999px;
  font-size: 0.77rem;
  font-weight: 600;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  background: #edf2e6;
  border: 1px solid #d2dcc5;
  color: #324323;
}

/* Migration rule cards */
.pp-rule-card {
  background: #ffffff;
  border: 1px solid var(--pp-border);
  border-left: 4px solid #465c32;
  border-radius: 12px;
  padding: 14px 18px;
  margin-bottom: 10px;
  box-shadow: 0 2px 8px rgba(31, 38, 30, 0.03);
}
.pp-rule-header {
  display: flex;
  flex-wrap: wrap;
  align-items: center;
  gap: 8px;
  margin-bottom: 6px;
}
.pp-rule-id {
  background: var(--pp-sage);
  color: #2f4020;
  border: 1px solid #cbd7bc;
  border-radius: 6px;
  padding: 2px 8px;
  font-size: 0.73rem;
  font-weight: 700;
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
}
.pp-symbol {
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 0.85rem;
  color: #1f241d;
}

/* Clean inline HTML table for Dependency Intelligence */
.pp-table-wrap {
  width: 100%;
  overflow-x: auto;
  border: 1px solid var(--pp-border);
  border-radius: 12px;
  background: #ffffff;
}
.pp-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 0.84rem;
}
.pp-table th {
  text-align: left;
  padding: 10px 14px;
  background: #f8f9f4;
  color: #4f5949;
  font-size: 0.75rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  border-bottom: 1px solid var(--pp-border);
}
.pp-table td {
  padding: 10px 14px;
  color: #1f241d;
  border-bottom: 1px solid #f0f2ea;
  vertical-align: middle;
}
.pp-table tr:last-child td { border-bottom: none; }
.pp-mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; font-size: 0.82rem; }
</style>
        """,
        unsafe_allow_html=True,
    )


def _render_profile_badges(profile: Any, repo_path: str) -> None:
    """Render detected repository stack badges."""
    if profile is None:
        return
    pills: list[str] = [f"Repo: {html.escape(Path(repo_path).name or repo_path)}"]
    if getattr(profile, "languages", None):
        pills.append("Languages: " + ", ".join(html.escape(x) for x in profile.languages))
    if getattr(profile, "manifests", None):
        pills.append("Manifests: " + ", ".join(html.escape(x) for x in profile.manifests[:4]))
    if getattr(profile, "suggested_test_command", None):
        pills.append(f"Test Runner: {html.escape(profile.suggested_test_command)}")
    html_pills = "".join(f'<span class="pp-pill">{p}</span>' for p in pills)
    st.markdown(f'<div class="pp-pill-row">{html_pills}</div>', unsafe_allow_html=True)


def _code_language_for_path(file_path: str) -> str:
    """Map file extension to a Streamlit `st.code` syntax language."""
    suffix = Path(file_path).suffix.lower()
    return {
        ".py": "python",
        ".js": "javascript",
        ".jsx": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".json": "json",
        ".toml": "toml",
        ".txt": "text",
        ".md": "markdown",
    }.get(suffix, "text")


def _unified_diff_text(patch: Any) -> str:
    """Return `patch.unified_diff` or compute one cleanly from original/updated text."""
    if getattr(patch, "unified_diff", "").strip():
        return patch.unified_diff
    name = Path(patch.file_path).name
    return "".join(
        difflib.unified_diff(
            patch.original_code.splitlines(keepends=True),
            patch.updated_code.splitlines(keepends=True),
            fromfile=f"a/{name}",
            tofile=f"b/{name}",
        )
    )


def _render_results(results: list[Any]) -> None:
    """Show generated edits as diff cards with before/after views."""
    for index, patch in enumerate(results, start=1):
        diff_text = _unified_diff_text(patch)
        added = sum(
            1 for ln in diff_text.splitlines() if ln.startswith("+") and not ln.startswith("+++")
        )
        removed = sum(
            1 for ln in diff_text.splitlines() if ln.startswith("-") and not ln.startswith("---")
        )
        changed_badge = f"+{added} / -{removed}" if (added or removed) else "no-op"
        name = Path(patch.file_path).name
        lang = _code_language_for_path(patch.file_path)

        with st.expander(f"{index}. {name}  ({changed_badge})", expanded=(index <= 3)):
            badges_html = (
                f'<span class="pp-badge pp-badge-ok">+{added} added</span> '
                f'<span class="pp-badge pp-badge-err">-{removed} removed</span>'
            )
            if patch.rule_ids_cited:
                cited = " ".join(
                    f'<span class="pp-badge pp-badge-sage">{html.escape(r)}</span>'
                    for r in patch.rule_ids_cited
                )
                badges_html += " " + cited
            st.markdown(
                f'<div style="display:flex;flex-wrap:wrap;gap:6px;margin-bottom:8px;">{badges_html}</div>',
                unsafe_allow_html=True,
            )
            if patch.explanation:
                st.markdown(patch.explanation)
            left, right = st.columns(2)
            with left:
                st.markdown("**Original**")
                st.code(patch.original_code, language=lang)
            with right:
                st.markdown("**Migrated**")
                st.code(patch.updated_code, language=lang)
            if diff_text.strip():
                st.markdown("**Unified diff**")
                st.code(diff_text, language="diff")


def _render_impact(impact: Any) -> None:
    """Display blast-radius KPIs, interactive Knowledge Graph explorer, and call sites."""
    all_nodes: set[str] = (
        set(impact.direct_files) | set(impact.downstream_files) | set(impact.test_files)
    )
    for src, dst in impact.graph_edges:
        all_nodes.update((src, dst))

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Direct targets", len(impact.direct_files))
    col2.metric("Downstream callers", len(impact.downstream_files))
    col3.metric("Connected tests", len(impact.test_files))
    col4.metric("Total graph nodes", len(all_nodes))

    if components is not None:
        graph_html = build_interactive_graph_html(impact, height=620)
        components.html(graph_html, height=630, scrolling=False)
    else:
        st.graphviz_chart(_graphviz_source(impact), use_container_width=True)

    with st.expander("Classic Graphviz DOT View", expanded=False):
        st.caption(
            "Direct target (yellow) · Downstream (blue) · Untouched (gray)"
        )
        st.graphviz_chart(_graphviz_source(impact), use_container_width=True)

    if impact.warnings:
        with st.expander(
            f"Static analysis notices ({len(impact.warnings)})", expanded=False
        ):
            st.caption(
                "Runtime-only dynamic imports or skipped files that cannot be fully resolved from static code."
            )
            for notice in impact.warnings:
                st.markdown(f"- `{notice}`")

    detail_rows: list[dict[str, str]] = []
    reasons = getattr(impact, "reasons", {}) or {}
    for file_path in sorted(set(impact.direct_files) | set(impact.downstream_files) | set(impact.test_files)):
        if file_path in impact.direct_files:
            role = "Direct Target"
        elif file_path in impact.downstream_files:
            role = "Downstream"
        else:
            role = "Connected Test"
        lines = impact.symbol_locations.get(file_path, [])
        detail_rows.append(
            {
                "File": file_path,
                "Role": role,
                "Lines": ", ".join(map(str, lines)) if lines else "-",
                "Why Selected": reasons.get(file_path, "-"),
            }
        )
    if detail_rows:
        st.dataframe(detail_rows, use_container_width=True, hide_index=True)


def _update_badge_html(update_type: str) -> str:
    """Return a soft status badge for dependency update severity."""
    kind = (update_type or "").strip().lower()
    label = html.escape((update_type or "info").upper())
    if kind == "major":
        return f'<span class="pp-badge pp-badge-err">{label}</span>'
    if kind == "minor":
        return f'<span class="pp-badge pp-badge-warn">{label}</span>'
    if kind == "patch":
        return f'<span class="pp-badge pp-badge-ok">{label}</span>'
    return f'<span class="pp-badge pp-badge-muted">{label}</span>'


def _render_rules_and_deps(run: dict[str, Any]) -> None:
    """Render Stage 0 dependency intelligence and Stage 1 extracted rules cleanly."""
    dep_report = run.get("dependency_report")
    if dep_report and dep_report.advisories:
        st.subheader("Dependency Intelligence (Stage 0)")
        rows_html = []
        for adv in dep_report.advisories:
            pkg = html.escape(adv.package)
            eco = html.escape(adv.ecosystem)
            curr = html.escape(adv.current_spec or adv.current_version or "unpinned")
            latest = html.escape(adv.latest_version or "?")
            badge = _update_badge_html(adv.update_type)
            used = (
                '<span class="pp-badge pp-badge-sage">Imported</span>'
                if adv.is_imported
                else '<span class="pp-badge pp-badge-muted">Declared</span>'
            )
            if adv.changelog_url:
                safe_url = html.escape(adv.changelog_url, quote=True)
                link = f'<a href="{safe_url}" target="_blank" style="color:#465c32;font-weight:600;text-decoration:none;">Release Notes &rarr;</a>'
            else:
                link = '<span style="color:#8a9483;">-</span>'
            rows_html.append(
                f"<tr><td><b>{pkg}</b></td><td>{eco}</td><td class='pp-mono'>{curr}</td>"
                f"<td class='pp-mono'>{latest}</td><td>{badge}</td><td>{used}</td><td>{link}</td></tr>"
            )
        st.markdown(
            f'<div class="pp-table-wrap"><table class="pp-table">'
            f"<thead><tr><th>Package</th><th>Ecosystem</th><th>Declared</th><th>Latest</th><th>Update</th><th>Usage</th><th>Changelog</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table></div>",
            unsafe_allow_html=True,
        )
        if dep_report.warnings:
            with st.expander("Dependency discovery notices"):
                for msg in dep_report.warnings:
                    st.write(f"- {msg}")

    rules = run.get("rules", [])
    if rules:
        st.subheader(f"Extracted Migration Rules ({len(rules)})")
        for rule in rules:
            rid = html.escape(rule.rule_id)
            old_sym = html.escape(rule.old_symbol)
            new_sym = html.escape(rule.new_symbol)
            logic = html.escape(rule.transformation_logic)
            quote = html.escape(rule.source_quote)
            st.markdown(
                f"""
<div class="pp-rule-card">
  <div class="pp-rule-header">
    <span class="pp-rule-id">{rid}</span>
    <span class="pp-symbol"><b>{old_sym}</b> &rarr; <b>{new_sym}</b></span>
  </div>
  <div style="color:#2b3227;font-size:0.9rem;line-height:1.5;margin-bottom:6px;">{logic}</div>
  <div style="color:#5f685a;font-size:0.8rem;"><i>Source: "{quote}"</i></div>
</div>
                """,
                unsafe_allow_html=True,
            )
    elif not (dep_report and dep_report.advisories):
        st.info("No dependency advisories or migration rules were extracted for this run.")


def _run_pipeline(
    repo_path: str,
    changelog: str,
    *,
    update_manifests: bool = True,
) -> None:
    """Run extraction, impact analysis, and patch generation through backend APIs."""
    from patchpilot.code_editor import patch_file
    from patchpilot.code_graph import analyze_impact
    from patchpilot.config import load_config
    from patchpilot.dependency_scanner import (
        discover_dependency_changelog,
        generate_manifest_patches,
    )
    from patchpilot.repo_resolver import (
        cleanup_temp_dir,
        clone_remote_repo,
        detect_project_profile,
        is_remote_repo_url,
    )
    from patchpilot.rule_extractor import extract_rules

    previous_temp = st.session_state.pop("patchpilot_temp_dir", None)
    if previous_temp:
        cleanup_temp_dir(Path(previous_temp))

    cleaned_repo = repo_path.strip()
    if not cleaned_repo:
        raise ValueError("Enter a repository folder path or Git URL.")

    if is_remote_repo_url(cleaned_repo):
        with st.status(f"Cloning {cleaned_repo}...", expanded=True) as status:
            root = clone_remote_repo(cleaned_repo, depth=1).resolve()
            st.session_state["patchpilot_temp_dir"] = str(root.parent)
            status.update(label="Repository cloned.", state="complete")
        profile = detect_project_profile(root)
    else:
        root = Path(cleaned_repo).expanduser().resolve()
        if not root.is_dir():
            raise ValueError(f"Repository folder does not exist: {root}")
        profile = detect_project_profile(root)

    dependency_report = None
    changelog_input = changelog.strip()
    if not changelog_input:
        with st.status(
            "Scanning dependency manifests and upstream release notes...",
            expanded=True,
        ) as status:
            dependency_report = discover_dependency_changelog(root)
            status.update(
                label=f"Scanned {len(dependency_report.advisories)} dependency(ies).",
                state="complete",
            )
        changelog_input = dependency_report.synthetic_changelog.strip()
        if not changelog_input:
            st.session_state["patchpilot_run"] = {
                "repo_path": str(root),
                "rules": [],
                "impact": None,
                "patches": [],
                "config": load_config(root),
                "profile": profile,
                "dependency_report": dependency_report,
            }
            st.info(
                "No outdated dependencies with upstream release notes were detected."
            )
            return
    elif (
        is_remote_repo_url(cleaned_repo)
        and not changelog_input.startswith(("http://", "https://"))
        and not Path(changelog_input).is_file()
        and (root / changelog_input).is_file()
    ):
        changelog_input = str(root / changelog_input)

    config = load_config(root)
    with st.status("Extracting migration rules...", expanded=True) as status:
        rules = extract_rules(changelog_input, config=config, repo_path=root)
        status.update(label=f"Extracted {len(rules)} migration rule(s).", state="complete")
    if not rules:
        st.warning("No migration rules were found in this changelog.")
        return

    with st.status("Building the Knowledge Graph...", expanded=True) as status:
        impact = analyze_impact(
            str(root),
            [rule.old_symbol for rule in rules],
            exclude_dirs=config.exclude_dirs,
        )
        status.update(label="Knowledge Graph ready.", state="complete")

    candidate_files = list(dict.fromkeys(impact.direct_files + impact.downstream_files))
    patches = []
    with st.status("Preparing patch previews...", expanded=True) as status:
        for relative_path in candidate_files:
            patches.append(
                patch_file(str(root / relative_path), rules, config=config)
            )
        if dependency_report is not None and update_manifests:
            manifest_patches = generate_manifest_patches(
                root, dependency_report.advisories
            )
            for mp in manifest_patches:
                patches.append(
                    mp.model_copy(update={"file_path": str(root / mp.file_path)})
                )
        status.update(label=f"Prepared {len(patches)} patch preview(s).", state="complete")

    st.session_state["patchpilot_run"] = {
        "repo_path": str(root),
        "rules": rules,
        "impact": impact,
        "patches": patches,
        "config": config,
        "profile": profile,
        "dependency_report": dependency_report,
    }


def _apply_and_verify(run: dict[str, Any], *, install_deps: bool = False) -> None:
    """Apply approved previews, run the healing stage, and restore on failure."""
    from patchpilot.code_editor import apply_patch, patch_file, restore_files, snapshot_files
    from patchpilot.env_manager import isolated_test_env
    from patchpilot.test_runner import run_and_heal

    root = Path(run["repo_path"]).resolve()
    patches = run["patches"]
    snapshots = snapshot_files([patch.file_path for patch in patches])
    try:
        for patch in patches:
            apply_patch(patch)

        def patch_with_project_config(
            file_path: str, rules: list[Any], error_context: str | None = None
        ) -> Any:
            return patch_file(
                file_path,
                rules,
                error_context=error_context,
                config=run["config"],
            )

        with st.status("Running tests and healing connected failures...", expanded=True) as status:
            with isolated_test_env(
                root,
                enabled=install_deps and run["config"].sandbox_mode == "local",
            ) as env_setup:
                heal_kwargs: dict[str, Any] = {
                    "repo_path": str(root),
                    "impact": run["impact"],
                    "rules": run["rules"],
                    "patch_fn": patch_with_project_config,
                    "test_command": run["config"].test_command or None,
                    "max_retries": run["config"].max_retries,
                    "sandbox_mode": run["config"].sandbox_mode,
                    "sandbox_image": run["config"].sandbox_image,
                }
                if (
                    "python_executable" in inspect.signature(run_and_heal).parameters
                    and env_setup.python_executable is not None
                ):
                    heal_kwargs["python_executable"] = env_setup.python_executable

                result, healed = run_and_heal(**heal_kwargs)
            status.update(
                label=("Tests passed." if result.passed else "Tests failed; restoring previewed files."),
                state="complete" if result.passed else "error",
            )
        if not result.passed:
            restore_files(snapshots)
            st.error(f"Tests failed (exit code {result.exit_code}). Changes were restored.")
            if result.stderr:
                st.code(result.stderr, language="text")
            if result.stdout:
                st.code(result.stdout, language="text")
            return

        st.success("Tests passed. The approved migration is applied.")
        if healed:
            st.info(f"The self-healing stage added {len(healed)} patch(es).")
            _render_results(healed)
        if result.stdout:
            with st.expander("Test output"):
                st.code(result.stdout, language="text")

        all_patches = [*patches, *healed]
        changed_patches = [
            p for p in all_patches if p.updated_code != p.original_code
        ]
        rel_files = sorted(
            {
                (
                    Path(p.file_path).resolve().relative_to(root).as_posix()
                    if Path(p.file_path).is_absolute()
                    else Path(p.file_path).as_posix()
                )
                for p in changed_patches
            }
        )
        st.session_state["patchpilot_verified"] = {
            "repo_path": str(root),
            "rules": run["rules"],
            "impact": run["impact"],
            "patches": all_patches,
            "changed_files": rel_files,
            "test_result": result,
        }
    except Exception:
        restore_files(snapshots)
        raise


def _publish_pr(
    verified: dict[str, Any],
    pr_title: str,
    base_branch: str,
) -> str:
    """Create a migration branch, commit verified edits, and open a GitHub PR."""
    from patchpilot.config import load_env_files
    from patchpilot.git_pr import (
        GitPRError,
        build_pr_body,
        commit_changes,
        create_migration_branch,
        has_uncommitted_changes,
        open_pull_request,
    )

    root = Path(verified["repo_path"]).resolve()
    load_env_files(root)

    branch_name = verified.get("published_branch")
    if not branch_name:
        if not verified.get("changed_files") or not has_uncommitted_changes(str(root)):
            raise GitPRError(
                "No file changes differ from the base branch (the target files may already match the migrated code)."
            )
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        branch_name = f"patchpilot/migrate-{timestamp}"
        create_migration_branch(str(root), branch_name)
        commit_changes(
            str(root),
            message="chore: migrate deprecated API calls via PatchPilot",
            files=verified["changed_files"],
        )
        # Remember committed branch so retrying after a push/token error doesn't hit "No staged changes".
        verified["published_branch"] = branch_name

    pr_body = build_pr_body(
        verified["rules"],
        verified["impact"],
        verified["patches"],
        verified["test_result"],
    )
    return open_pull_request(
        str(root),
        branch_name=branch_name,
        title=pr_title.strip() or "PatchPilot: Verified API Migration",
        body=pr_body,
        base_branch=base_branch.strip() or None,
    )


_NAV_ITEMS: list[tuple[str, str]] = [
    ("overview", "Overview"),
    ("graph", "Dependency Graph"),
    ("rules", "Rules & Dependencies"),
    ("diffs", "Code Changes & Tests"),
    ("pr", "Pull Requests"),
]


def _select_nav(nav_key: str) -> None:
    """Switch active sidebar workspace section."""
    st.session_state["patchpilot_nav"] = nav_key


def _count_graph_nodes(impact: Any) -> int:
    """Count total unique nodes in an ImpactReport."""
    if impact is None:
        return 0
    nodes: set[str] = (
        set(getattr(impact, "direct_files", []) or [])
        | set(getattr(impact, "downstream_files", []) or [])
        | set(getattr(impact, "test_files", []) or [])
    )
    for src, dst in getattr(impact, "graph_edges", []) or []:
        nodes.update((src, dst))
    return len(nodes)


def _render_sidebar(active_nav: str, run: dict[str, Any] | None) -> None:
    """Render the light cream sidebar navigation matching the PatchPilot design system."""
    with st.sidebar:
        st.markdown(
            """
<div class="pp-side-brand">
  <span class="pp-side-logo" aria-hidden="true">
    <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
      <circle cx="18" cy="18" r="3"></circle>
      <circle cx="6" cy="6" r="3"></circle>
      <path d="M13 6h3a2 2 0 0 1 2 2v7"></path>
      <line x1="6" y1="9" x2="6" y2="21"></line>
    </svg>
  </span>
  <div>
    <div class="pp-side-title">PatchPilot</div>
    <div class="pp-side-sub">AI-Powered Migration Platform</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )

        for key, label in _NAV_ITEMS:
            st.button(
                label,
                key=f"pp_nav_{key}",
                type="primary" if active_nav == key else "secondary",
                use_container_width=True,
                on_click=_select_nav,
                args=(key,),
            )

        repo_label = (
            Path(run["repo_path"]).name or run["repo_path"]
            if run and run.get("repo_path")
            else "Local Workspace"
        )
        st.markdown(
            f"""
<div class="pp-side-footer">
  <div class="pp-side-footer-title">Powered by PatchPilot</div>
  <div class="pp-side-footer-sub">Deterministic AST &bull; Surgical Edits</div>
  <div style="margin-top:10px;padding-top:8px;border-top:1px solid #d0dbc1;font-size:0.75rem;color:#354725;font-weight:600;">
    Workspace: {html.escape(repo_label)}
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )


def _render_topbar_and_hero(
    run: dict[str, Any] | None,
    verified: dict[str, Any] | None,
    current_pr: str | None,
) -> None:
    """Render top repository status strip and welcome hero banner."""
    repo_name = (
        Path(run["repo_path"]).name or run["repo_path"]
        if run and run.get("repo_path")
        else "No repository analyzed"
    )
    if current_pr:
        status_cls, status_text = "pp-status-ok", "Pull Request Created"
    elif verified:
        status_cls, status_text = "pp-status-ok", "Verified & Ready for PR"
    elif run:
        status_cls, status_text = "pp-status-ok", "Analysis Complete"
    else:
        status_cls, status_text = "pp-status-idle", "Ready to Analyze"

    st.markdown(
        f"""
<div class="pp-topbar">
  <div class="pp-topbar-left">
    <span class="pp-repo-chip">
      <svg width="14" height="14" viewBox="0 0 24 24" fill="none" stroke="#465c32" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <path d="M9 19c-5 1.5-5-2.5-7-3m14 6v-3.87a3.37 3.37 0 0 0-.94-2.61c3.14-.35 6.44-1.54 6.44-7A5.44 5.44 0 0 0 20 4.77 5.07 5.07 0 0 0 19.91 1S18.73.65 16 2.48a13.38 13.38 0 0 0-7 0C6.27.65 5.09 1 5.09 1A5.07 5.07 0 0 0 5 4.77a5.44 5.44 0 0 0-1.5 3.78c0 5.42 3.3 6.61 6.44 7A3.37 3.37 0 0 0 9 18.13V22"></path>
      </svg>
      {html.escape(repo_name)}
    </span>
    <span class="pp-status-pill {status_cls}">
      <span class="pp-status-dot"></span>
      {html.escape(status_text)}
    </span>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )

    repo_count = 1 if run else 0
    node_count = _count_graph_nodes(run.get("impact") if run else None)
    ready_label = (
        "PR Opened"
        if current_pr
        else ("Verified" if verified else (f"{len(run.get('patches', []))} Patches" if run else "—"))
    )

    st.markdown(
        f"""
<div class="pp-hero">
  <div class="pp-hero-left">
    <div class="pp-hero-icon" aria-hidden="true">
      <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">
        <polyline points="16 18 22 12 16 6"></polyline>
        <polyline points="8 6 2 12 8 18"></polyline>
        <line x1="14" y1="4" x2="10" y2="20"></line>
      </svg>
    </div>
    <div>
      <h1 class="pp-hero-title">Welcome to PatchPilot</h1>
      <p class="pp-hero-sub">Modernize with confidence. Migrate safely, at scale.</p>
    </div>
  </div>
  <div class="pp-hero-stats">
    <div>
      <div class="pp-hero-stat-label">Repositories</div>
      <div class="pp-hero-stat-val">{repo_count}</div>
    </div>
    <div>
      <div class="pp-hero-stat-label">Graph Nodes</div>
      <div class="pp-hero-stat-val">{node_count}</div>
    </div>
    <div>
      <div class="pp-hero-stat-label">Migration Ready</div>
      <div class="pp-hero-stat-val">{html.escape(ready_label)}</div>
    </div>
  </div>
</div>
        """,
        unsafe_allow_html=True,
    )


def _render_verification_pipeline(
    run: dict[str, Any],
    verified: dict[str, Any] | None,
    current_pr: str | None,
) -> None:
    """Render horizontal 4-stage verification pipeline status strip."""
    has_impact = run.get("impact") is not None
    has_patches = bool(run.get("patches"))
    tests_passed = verified is not None
    pr_done = bool(current_pr)

    stages = [
        ("Static Analysis", "Passed" if has_impact else "Complete", True),
        ("Patch Previews", f"{len(run.get('patches', []))} File(s)" if has_patches else "None", has_patches),
        ("Test Execution", "Passed" if tests_passed else "Pending", tests_passed),
        ("GitHub PR", "Created" if pr_done else ("Ready" if tests_passed else "Pending"), pr_done),
    ]
    nodes_html = []
    for title, state, done in stages:
        cls = "pp-pipe-node done" if done else "pp-pipe-node"
        badge_cls = "pp-badge pp-badge-ok" if done else "pp-badge pp-badge-muted"
        icon = "&#10003;" if done else "&#9711;"
        nodes_html.append(
            f'<div class="{cls}">'
            f'<span class="{badge_cls}">{icon} {html.escape(state)}</span>'
            f'<div class="pp-pipe-label">{html.escape(title)}</div>'
            f"</div>"
        )
    st.markdown(
        f'<div class="pp-card"><div class="pp-card-header">'
        f'<span class="pp-card-title">Verification Pipeline</span>'
        f'<span class="pp-badge {"pp-badge-ok" if tests_passed else "pp-badge-sage"}">'
        f'{"All Checks Passed" if tests_passed else "Awaiting Verification"}</span></div>'
        f'<div class="pp-pipeline">{"".join(nodes_html)}</div></div>',
        unsafe_allow_html=True,
    )


def _render_overview_bento(
    run: dict[str, Any],
    verified: dict[str, Any] | None,
    current_pr: str | None,
) -> None:
    """Render the real-data Bento summary cards on the Overview page."""
    impact = run.get("impact")
    dep_report = run.get("dependency_report")
    rules = run.get("rules", [])
    patches = run.get("patches", [])

    advisories = dep_report.advisories if dep_report else []
    direct_n = len(impact.direct_files) if impact else 0
    downstream_n = len(impact.downstream_files) if impact else 0
    tests_n = len(impact.test_files) if impact else 0
    total_nodes = _count_graph_nodes(impact)

    pct = 100 if current_pr else (85 if verified else (55 if patches else 30))
    dash_total = 238.76
    dash_offset = round(dash_total * (1.0 - pct / 100.0), 2)

    col_health, col_blast, col_journey = st.columns([1.05, 1.1, 0.95])

    with col_health:
        health_badge = "Verified" if verified else ("Attention" if direct_n else "Healthy")
        badge_cls = "pp-badge-ok" if verified else ("pp-badge-warn" if direct_n else "pp-badge-ok")
        st.markdown(
            f"""
<div class="pp-card">
  <div class="pp-card-header">
    <span class="pp-card-title">Repository Health</span>
    <span class="pp-badge {badge_cls}">{health_badge}</span>
  </div>
  <div style="display:flex;align-items:center;gap:16px;">
    <svg width="96" height="96" viewBox="0 0 96 96" style="flex-shrink:0;">
      <circle cx="48" cy="48" r="38" fill="none" stroke="#e6ecdd" stroke-width="8"></circle>
      <circle cx="48" cy="48" r="38" fill="none" stroke="#465c32" stroke-width="8"
              stroke-linecap="round" stroke-dasharray="{dash_total}" stroke-dashoffset="{dash_offset}"
              transform="rotate(-90 48 48)"></circle>
      <text x="48" y="45" text-anchor="middle" font-size="18" font-weight="700" fill="#1f241d">{pct}%</text>
      <text x="48" y="60" text-anchor="middle" font-size="9" font-weight="600" fill="#5f685a">Readiness</text>
    </svg>
    <div style="flex:1;">
      <div class="pp-kv-row"><span class="pp-kv-label">Outdated Deps</span><span class="pp-kv-val">{len(advisories)}</span></div>
      <div class="pp-kv-row"><span class="pp-kv-label">Migration Rules</span><span class="pp-kv-val">{len(rules)}</span></div>
      <div class="pp-kv-row"><span class="pp-kv-label">Patch Previews</span><span class="pp-kv-val">{len(patches)}</span></div>
      <div class="pp-kv-row"><span class="pp-kv-label">Connected Tests</span><span class="pp-kv-val">{tests_n}</span></div>
    </div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "View Rules & Dependencies →",
            key="ov_to_rules",
            type="secondary",
            use_container_width=True,
            on_click=_select_nav,
            args=("rules",),
        )

    with col_blast:
        top_targets = (
            ", ".join(html.escape(Path(p).name) for p in impact.direct_files[:3])
            if impact and impact.direct_files
            else "None detected"
        )
        st.markdown(
            f"""
<div class="pp-card">
  <div class="pp-card-header">
    <span class="pp-card-title">Blast Radius Summary</span>
    <span class="pp-badge pp-badge-sage">{total_nodes} Nodes</span>
  </div>
  <div class="pp-kv-row"><span class="pp-kv-label">Direct Targets</span><span class="pp-kv-val">{direct_n}</span></div>
  <div class="pp-kv-row"><span class="pp-kv-label">Downstream Callers</span><span class="pp-kv-val">{downstream_n}</span></div>
  <div class="pp-kv-row"><span class="pp-kv-label">Connected Tests</span><span class="pp-kv-val">{tests_n}</span></div>
  <div class="pp-kv-row"><span class="pp-kv-label">Key Files</span><span class="pp-mono" style="color:#354725;font-weight:600;">{top_targets}</span></div>
</div>
            """,
            unsafe_allow_html=True,
        )
        st.button(
            "Open Interactive Knowledge Graph →",
            key="ov_to_graph",
            type="secondary",
            use_container_width=True,
            on_click=_select_nav,
            args=("graph",),
        )

    with col_journey:
        step1 = ("pp-step-done", "&#10003;", "Repository Analyzed", f"{total_nodes} dependency nodes mapped")
        step2 = (
            "pp-step-done" if patches else "pp-step-active",
            "&#10003;" if patches else "2",
            "Plan Migration & Diffs",
            f"{len(patches)} patch preview(s) ready" if patches else "In progress",
        )
        step3 = (
            "pp-step-done" if verified else ("pp-step-active" if patches else "pp-step-todo"),
            "&#10003;" if verified else "3",
            "Apply & Run Verification",
            f"{len(verified['changed_files'])} file(s) verified" if verified else "Pending test run",
        )
        step4 = (
            "pp-step-done" if current_pr else ("pp-step-active" if verified else "pp-step-todo"),
            "&#10003;" if current_pr else "4",
            "Create Pull Request",
            "Published on GitHub" if current_pr else ("Ready to publish" if verified else "Unlocks after tests"),
        )
        steps_html = "".join(
            f'<div class="pp-step"><span class="pp-step-dot {cls}">{mark}</span>'
            f'<div><div class="pp-step-title">{title}</div><div class="pp-step-sub">{html.escape(sub)}</div></div></div>'
            for cls, mark, title, sub in (step1, step2, step3, step4)
        )
        st.markdown(
            f'<div class="pp-card"><div class="pp-card-header">'
            f'<span class="pp-card-title">Migration Journey</span>'
            f'<span class="pp-badge pp-badge-sage">{"Complete" if current_pr else "Active"}</span></div>'
            f"{steps_html}</div>",
            unsafe_allow_html=True,
        )

    col_left, col_right = st.columns([1.25, 0.95])
    with col_left:
        _render_verification_pipeline(run, verified, current_pr)

    with col_right:
        pr_title_txt = "Pull Request Published" if current_pr else (
            "Ready to Create Pull Request?" if verified else "Verification Required for PR"
        )
        pr_sub_txt = (
            f"Opened branch {verified['published_branch']} on GitHub."
            if current_pr and verified and verified.get("published_branch")
            else (
                f"{len(verified['changed_files'])} verified file(s) are ready to be deployed."
                if verified
                else "Review surgical diffs and run Stage 4 verification tests to unlock PR creation."
            )
        )
        st.markdown(
            f"""
<div class="pp-pr-banner">
  <svg width="34" height="34" viewBox="0 0 24 24" fill="#1f241d" style="flex-shrink:0;">
    <path d="M12 0C5.37 0 0 5.37 0 12c0 5.3 3.438 9.8 8.205 11.385.6.113.82-.258.82-.577 0-.285-.01-1.04-.015-2.04-3.338.724-4.042-1.61-4.042-1.61-.546-1.385-1.335-1.755-1.335-1.755-1.087-.744.084-.729.084-.729 1.205.084 1.838 1.236 1.838 1.236 1.07 1.835 2.809 1.305 3.495.998.108-.776.417-1.305.76-1.605-2.665-.3-5.466-1.332-5.466-5.93 0-1.31.465-2.38 1.235-3.22-.135-.303-.54-1.523.105-3.176 0 0 1.005-.322 3.3 1.23.96-.267 1.98-.399 3-.405 1.02.006 2.04.138 3 .405 2.28-1.552 3.285-1.23 3.285-1.23.645 1.653.24 2.873.12 3.176.765.84 1.23 1.91 1.23 3.22 0 4.61-2.805 5.625-5.475 5.92.42.36.81 1.096.81 2.22 0 1.606-.015 2.896-.015 3.286 0 .315.21.69.825.57C20.565 21.795 24 17.295 24 12c0-6.63-5.37-12-12-12z"/>
  </svg>
  <div>
    <div class="pp-pr-title">{html.escape(pr_title_txt)}</div>
    <div class="pp-pr-sub">{html.escape(pr_sub_txt)}</div>
  </div>
</div>
            """,
            unsafe_allow_html=True,
        )
        btn_col1, btn_col2 = st.columns(2)
        with btn_col1:
            st.button(
                "Review Diffs & Verify →",
                key="ov_to_diffs",
                type="secondary",
                use_container_width=True,
                on_click=_select_nav,
                args=("diffs",),
            )
        with btn_col2:
            st.button(
                "Open Pull Requests →",
                key="ov_to_pr",
                type="primary" if verified else "secondary",
                use_container_width=True,
                on_click=_select_nav,
                args=("pr",),
            )


def _render_pr_workspace(verified: dict[str, Any] | None) -> None:
    """Render Stage 5 GitHub Pull Request creation panel."""
    if not verified:
        st.info("Apply patches and pass Stage 4 tests first to unlock GitHub Pull Request creation.")
        return

    st.success(
        f"Ready to publish {len(verified['changed_files'])} verified file(s): "
        + ", ".join(verified["changed_files"])
    )
    pr_title = st.text_input(
        "Pull Request title",
        value="PatchPilot: Verified API Migration",
    )
    base_branch = st.text_input(
        "Base branch (leave blank to auto-detect)",
        value="main",
    )
    if st.button("Create Branch & Open GitHub PR", type="primary"):
        try:
            opened_url = _publish_pr(verified, pr_title=pr_title, base_branch=base_branch)
            st.session_state["patchpilot_pr_url"] = opened_url
        except Exception as exc:
            st.error(f"Could not open Pull Request: {exc}")

    current_pr = st.session_state.get("patchpilot_pr_url")
    if current_pr:
        st.success(f"Pull Request created: {current_pr}")
        st.markdown(f"[View Pull Request on GitHub]({current_pr})")


def main() -> None:
    """Render the PatchPilot dashboard."""
    if st is None:
        raise RuntimeError(
            "The dashboard requires the optional UI dependencies. Install them with: "
            "pip install 'patchpilot[ui]'"
        )

    st.set_page_config(
        page_title="PatchPilot",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    _inject_theme_css()

    run = st.session_state.get("patchpilot_run")
    verified = st.session_state.get("patchpilot_verified")
    current_pr = st.session_state.get("patchpilot_pr_url")
    active_nav = st.session_state.get("patchpilot_nav", "overview")
    if active_nav not in {k for k, _ in _NAV_ITEMS}:
        active_nav = "overview"

    _render_sidebar(active_nav, run)
    _render_topbar_and_hero(run, verified, current_pr)

    if active_nav == "overview":
        with st.expander("Target Repository & Migration Input", expanded=(run is None)):
            with st.form("patchpilot_inputs"):
                col_repo, col_opts = st.columns([3, 1], vertical_alignment="bottom")
                with col_repo:
                    repo_path = st.text_input(
                        "Repository folder or Git URL",
                        value=st.session_state.get("patchpilot_repo_input", str(Path.cwd())),
                        help="Enter a local repository path or remote Git URL (e.g. https://github.com/org/repo).",
                    )
                with col_opts:
                    update_manifests = st.checkbox(
                        "Update manifests",
                        value=True,
                        help="Update requirements.txt / pyproject.toml / package.json during auto-discovery.",
                    )
                changelog = st.text_area(
                    "Changelog URL, file path, or text (optional)",
                    height=130,
                    placeholder="Leave blank to auto-scan requirements.txt / pyproject.toml / package.json, or paste release notes...",
                )
                submitted = st.form_submit_button("Analyze Migration & Build Graph", type="primary")

        if submitted:
            st.session_state["patchpilot_repo_input"] = repo_path
            st.session_state.pop("patchpilot_run", None)
            st.session_state.pop("patchpilot_verified", None)
            st.session_state.pop("patchpilot_pr_url", None)
            st.session_state.pop("patchpilot_active_tab", None)
            try:
                _run_pipeline(repo_path, changelog, update_manifests=update_manifests)
            except Exception as exc:
                st.error(str(exc))
            run = st.session_state.get("patchpilot_run")
            verified = st.session_state.get("patchpilot_verified")
            current_pr = st.session_state.get("patchpilot_pr_url")

        if run:
            _render_profile_badges(run.get("profile"), run["repo_path"])
            _render_overview_bento(run, verified, current_pr)
        return

    if not run:
        st.info("Analyze a repository on the Overview page first to unlock this workspace.")
        st.button(
            "Go to Overview →",
            key="empty_to_overview",
            type="primary",
            on_click=_select_nav,
            args=("overview",),
        )
        return

    _render_profile_badges(run.get("profile"), run["repo_path"])

    if active_nav == "graph":
        if run["impact"] is not None:
            _render_impact(run["impact"])
        else:
            st.info("No Knowledge Graph generated for this run.")
    elif active_nav == "rules":
        _render_rules_and_deps(run)
    elif active_nav == "diffs":
        _render_verification_pipeline(run, verified, current_pr)
        if run["patches"]:
            _render_results(run["patches"])
            st.divider()
            install_deps = st.checkbox(
                "Install repo dependencies in an isolated temporary environment before running tests",
                value=False,
            )
            st.warning(
                "Applying these previews writes files in the selected repository (automatically restored if tests fail)."
            )
            if st.button("Apply Patches & Run Tests", type="primary"):
                try:
                    _apply_and_verify(run, install_deps=install_deps)
                except Exception as exc:
                    st.error(f"Migration could not be completed: {exc}")
        else:
            st.info("No direct or downstream files were identified for patching.")
    elif active_nav == "pr":
        _render_pr_workspace(verified)


if __name__ == "__main__":
    main()
