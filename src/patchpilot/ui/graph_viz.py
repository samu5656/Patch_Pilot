"""Interactive SVG + HTML5 Knowledge Graph renderer for the PatchPilot Streamlit UI."""

from __future__ import annotations

import json
import math
from typing import Any

NODE_W = 196.0
NODE_H = 54.0
HALF_W = NODE_W / 2.0
HALF_H = NODE_H / 2.0
GAP_Y = 76.0
SUBCOL_GAP_X = 232.0
LANE_GAP_X = 112.0

_LANE_SPECS: list[tuple[int, str, str, str]] = [
    (0, "test", "Connected Tests", "#34d399"),
    (1, "downstream", "Downstream Callers", "#38bdf8"),
    (2, "direct", "Direct Targets", "#f59e0b"),
    (3, "context", "Context & Deps", "#94a3b8"),
]


def build_graph_payload(impact: Any) -> dict[str, Any]:
    """Convert an `ImpactReport` into a JSON-serializable node/edge graph payload."""
    direct = set(getattr(impact, "direct_files", []) or [])
    downstream = set(getattr(impact, "downstream_files", []) or [])
    tests = set(getattr(impact, "test_files", []) or [])
    edges = list(getattr(impact, "graph_edges", []) or [])
    symbol_locations = dict(getattr(impact, "symbol_locations", {}) or {})
    reasons = dict(getattr(impact, "reasons", {}) or {})

    all_nodes: set[str] = set(direct) | set(downstream) | set(tests)
    incoming: dict[str, list[str]] = {}
    outgoing: dict[str, list[str]] = {}

    for src, dst in edges:
        all_nodes.add(src)
        all_nodes.add(dst)
        outgoing.setdefault(src, []).append(dst)
        incoming.setdefault(dst, []).append(src)

    # Identify "focus" nodes: affected files + their immediate dependencies so huge repos stay readable.
    focus_nodes: set[str] = set(direct) | set(downstream) | set(tests)
    for node in list(focus_nodes):
        for target in outgoing.get(node, []):
            focus_nodes.add(target)

    # Fallback: if no target symbols were matched, show up to 40 connected files.
    if not focus_nodes:
        focus_nodes = set(sorted(all_nodes)[:40])

    nodes_payload: list[dict[str, Any]] = []
    for node_id in sorted(all_nodes):
        if node_id in direct:
            role = "direct"
            role_label = "Direct Target"
        elif node_id in downstream:
            role = "downstream"
            role_label = "Downstream Caller"
        elif node_id in tests:
            role = "test"
            role_label = "Connected Test"
        else:
            role = "context"
            role_label = "Context File"

        parts = node_id.rsplit("/", 1)
        short_name = parts[-1]
        folder = parts[0] if len(parts) > 1 else "."
        lines = symbol_locations.get(node_id, [])
        reason = reasons.get(
            node_id,
            "Imported or referenced within the repository dependency graph.",
        )
        nodes_payload.append(
            {
                "id": node_id,
                "label": short_name,
                "folder": folder,
                "role": role,
                "role_label": role_label,
                "in_focus": node_id in focus_nodes,
                "lines": lines,
                "reason": reason,
                "incoming": sorted(set(incoming.get(node_id, []))),
                "outgoing": sorted(set(outgoing.get(node_id, []))),
            }
        )

    edges_payload = [
        {"source": src, "target": dst}
        for src, dst in sorted(set((str(s), str(d)) for s, d in edges))
    ]
    return {
        "nodes": nodes_payload,
        "edges": edges_payload,
        "counts": {
            "total": len(nodes_payload),
            "focus": len(focus_nodes),
            "direct": len(direct),
            "downstream": len(downstream),
            "tests": len(tests),
        },
    }


def _avg_rank(node_id: str, adj: dict[str, set[str]], rank_map: dict[str, float]) -> float:
    """Return average rank of neighbors already positioned, or 0.5 as neutral midpoint."""
    ranks = [rank_map[nbr] for nbr in adj.get(node_id, ()) if nbr in rank_map]
    return sum(ranks) / len(ranks) if ranks else 0.5


def _order_nodes_for_scope(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
) -> tuple[dict[int, list[dict[str, Any]]], set[str]]:
    """Group nodes by semantic lane and sort to minimize edge crossings."""
    visible_ids = {n["id"] for n in nodes}
    adj: dict[str, set[str]] = {nid: set() for nid in visible_ids}
    for edge in edges:
        src, dst = edge["source"], edge["target"]
        if src in visible_ids and dst in visible_ids:
            adj[src].add(dst)
            adj[dst].add(src)

    lane_order = {"test": 0, "downstream": 1, "direct": 2, "context": 3}
    by_lane: dict[int, list[dict[str, Any]]] = {0: [], 1: [], 2: [], 3: []}
    for node in nodes:
        by_lane[lane_order.get(node["role"], 3)].append(node)

    # Order Direct Targets first by connectivity, then folder/name.
    by_lane[2].sort(key=lambda n: (-len(adj[n["id"]]), n["folder"], n["label"], n["id"]))
    rank_map: dict[str, float] = {}
    for idx, n in enumerate(by_lane[2]):
        rank_map[n["id"]] = (idx + 0.5) / max(1, len(by_lane[2]))

    # Order Downstream Callers by barycenter against Direct Targets.
    by_lane[1].sort(
        key=lambda n: (
            _avg_rank(n["id"], adj, rank_map),
            -len(adj[n["id"]]),
            n["folder"],
            n["label"],
            n["id"],
        )
    )
    for idx, n in enumerate(by_lane[1]):
        rank_map[n["id"]] = (idx + 0.5) / max(1, len(by_lane[1]))

    # Order Tests by barycenter against Downstream + Direct.
    by_lane[0].sort(
        key=lambda n: (
            _avg_rank(n["id"], adj, rank_map),
            n["folder"],
            n["label"],
            n["id"],
        )
    )
    for idx, n in enumerate(by_lane[0]):
        rank_map[n["id"]] = (idx + 0.5) / max(1, len(by_lane[0]))

    # Split Context nodes into blast-adjacent vs background repository modules.
    blast_ids = {n["id"] for lane in (0, 1, 2) for n in by_lane[lane]}
    connected_ctx_ids = {
        n["id"] for n in by_lane[3] if any(nbr in blast_ids for nbr in adj[n["id"]])
    }
    connected_ctx = [n for n in by_lane[3] if n["id"] in connected_ctx_ids]
    other_ctx = [n for n in by_lane[3] if n["id"] not in connected_ctx_ids]

    connected_ctx.sort(
        key=lambda n: (
            _avg_rank(n["id"], adj, rank_map),
            -len(adj[n["id"]]),
            n["folder"],
            n["label"],
            n["id"],
        )
    )
    other_ctx.sort(key=lambda n: (n["folder"], -len(adj[n["id"]]), n["label"], n["id"]))
    by_lane[3] = connected_ctx + other_ctx

    return by_lane, connected_ctx_ids


def _grid_dims(count: int) -> tuple[int, int]:
    """Return `(cols, max_rows)` that keep large lanes compact and readable."""
    if count <= 8:
        return 1, max(1, count)
    if count <= 24:
        max_rows = 8
        return math.ceil(count / max_rows), max_rows
    max_rows = max(10, min(15, math.ceil(math.sqrt(count * 1.15))))
    return math.ceil(count / max_rows), max_rows


def _pack_lane_grid(
    group: list[dict[str, Any]],
    start_x: float,
    max_rows: int | None = None,
) -> tuple[dict[str, tuple[float, float]], float]:
    """Place a list of nodes into 1 or more vertically centered sub-columns."""
    if not group:
        return {}, start_x
    if max_rows is None:
        cols, rows_per_col = _grid_dims(len(group))
    else:
        rows_per_col = max(1, max_rows)
        cols = math.ceil(len(group) / rows_per_col)

    coords: dict[str, tuple[float, float]] = {}
    for col_idx in range(cols):
        col_nodes = group[col_idx * rows_per_col : (col_idx + 1) * rows_per_col]
        col_x = start_x + HALF_W + col_idx * SUBCOL_GAP_X
        total_h = (len(col_nodes) - 1) * GAP_Y
        start_y = -total_h / 2.0
        for row_idx, node in enumerate(col_nodes):
            coords[node["id"]] = (round(col_x, 1), round(start_y + row_idx * GAP_Y, 1))

    width = (cols - 1) * SUBCOL_GAP_X + NODE_W
    return coords, start_x + width


def _compute_scoped_layouts(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, str]],
) -> tuple[dict[str, tuple[float, float]], dict[str, tuple[float, float]], list[dict[str, Any]]]:
    """Compute neat, non-overlapping Flow Lanes and Blast Orbit coordinates for `nodes`."""
    if not nodes:
        return {}, {}, []

    by_lane, connected_ctx_ids = _order_nodes_for_scope(nodes, edges)

    # 1. Flow Lanes (layered left-to-right with multi-column wrapping for large lanes).
    layered: dict[str, tuple[float, float]] = {}
    lane_headers: list[dict[str, Any]] = []
    cursor_x = 0.0

    for lane_idx, role_key, title, color in _LANE_SPECS:
        group = by_lane[lane_idx]
        if not group:
            continue

        lane_left = cursor_x
        if lane_idx == 3 and connected_ctx_ids and len(group) > 10:
            # Keep blast-connected context files in their own first sub-column so edges stay short.
            connected_group = [n for n in group if n["id"] in connected_ctx_ids]
            other_group = [n for n in group if n["id"] not in connected_ctx_ids]
            _, target_rows = _grid_dims(len(group))
            c_coords, next_x = _pack_lane_grid(connected_group, cursor_x, max_rows=target_rows)
            layered.update(c_coords)
            if other_group:
                gap = SUBCOL_GAP_X - NODE_W
                o_coords, lane_right = _pack_lane_grid(
                    other_group, next_x + gap, max_rows=target_rows
                )
                layered.update(o_coords)
            else:
                lane_right = next_x
        else:
            coords, lane_right = _pack_lane_grid(group, cursor_x)
            layered.update(coords)

        lane_ys = [layered[n["id"]][1] for n in group]
        lane_headers.append(
            {
                "role": role_key,
                "label": title,
                "color": color,
                "count": len(group),
                "x": round((lane_left + lane_right) / 2.0, 1),
                "y": round(min(lane_ys) - HALF_H - 28.0, 1),
                "left": round(lane_left - 16.0, 1),
                "right": round(lane_right + 16.0, 1),
            }
        )
        cursor_x = lane_right + LANE_GAP_X

    # Center the entire layered graph horizontally around x = 0.
    if layered:
        min_x = min(x for x, _ in layered.values())
        max_x = max(x for x, _ in layered.values())
        shift_x = (min_x + max_x) / 2.0
        for nid, (x, y) in list(layered.items()):
            layered[nid] = (round(x - shift_x, 1), y)
        for hdr in lane_headers:
            hdr["x"] = round(hdr["x"] - shift_x, 1)
            hdr["left"] = round(hdr["left"] - shift_x, 1)
            hdr["right"] = round(hdr["right"] - shift_x, 1)

    # 2. Blast Orbit (concentric rings scaled dynamically to guarantee zero node overlap).
    radial: dict[str, tuple[float, float]] = {}
    outer_r = 0.0
    ring_idx = 0

    def place_ring_group(group: list[dict[str, Any]], start_r: float, ring_step: float) -> float:
        nonlocal ring_idx
        if not group:
            return start_r
        remaining = list(group)
        r = start_r
        while remaining:
            # Ensure arc separation >= 226px horizontally & >= 74px vertically.
            capacity = max(8, int((2.0 * math.pi * r) / 226.0))
            chunk = remaining[:capacity]
            remaining = remaining[capacity:]
            effective_r = max(r, len(chunk) * 36.0 if len(chunk) > 1 else r)
            offset = -math.pi / 2.0 + (ring_idx * 0.21)
            for idx, node in enumerate(chunk):
                angle = offset + (2.0 * math.pi * idx / len(chunk))
                rx = effective_r * math.cos(angle) * 1.18
                ry = effective_r * math.sin(angle)
                radial[node["id"]] = (round(rx, 1), round(ry, 1))
            ring_idx += 1
            r = effective_r + ring_step
        return r - ring_step

    direct_group = by_lane[2]
    if len(direct_group) == 1:
        radial[direct_group[0]["id"]] = (0.0, 0.0)
        outer_r = 100.0
    elif direct_group:
        r0 = max(165.0, len(direct_group) * 34.0)
        outer_r = place_ring_group(direct_group, r0, 185.0)

    downstream_group = by_lane[1]
    if downstream_group:
        r1 = max(outer_r + 185.0, len(downstream_group) * 34.0)
        outer_r = place_ring_group(downstream_group, r1, 185.0)

    # Inner outer ring: connected tests + blast-adjacent context nodes.
    ctx_connected = [n for n in by_lane[3] if n["id"] in connected_ctx_ids]
    ctx_other = [n for n in by_lane[3] if n["id"] not in connected_ctx_ids]
    mid_ring = by_lane[0] + ctx_connected
    if mid_ring:
        r2 = max(outer_r + 190.0, 300.0)
        outer_r = place_ring_group(mid_ring, r2, 185.0)

    if ctx_other:
        r3 = max(outer_r + 185.0, 340.0)
        place_ring_group(ctx_other, r3, 185.0)

    return layered, radial, lane_headers


def build_interactive_graph_html(impact: Any, height: int = 620) -> str:
    """Return a self-contained interactive HTML/SVG Knowledge Graph explorer."""
    payload = build_graph_payload(impact)
    nodes = payload["nodes"]
    edges = payload["edges"]

    focus_nodes = [n for n in nodes if n["in_focus"]]
    focus_ids = {n["id"] for n in focus_nodes}
    focus_edges = [e for e in edges if e["source"] in focus_ids and e["target"] in focus_ids]

    f_layered, f_radial, f_headers = _compute_scoped_layouts(focus_nodes, focus_edges)
    a_layered, a_radial, a_headers = _compute_scoped_layouts(nodes, edges)

    for node in nodes:
        nid = node["id"]
        alx, aly = a_layered.get(nid, (0.0, 0.0))
        arx, ary = a_radial.get(nid, (0.0, 0.0))
        flx, fly = f_layered.get(nid, (alx, aly))
        frx, fry = f_radial.get(nid, (arx, ary))

        node["layered"] = {"x": alx, "y": aly}
        node["radial"] = {"x": arx, "y": ary}
        node["layouts"] = {
            "focus": {"layered": {"x": flx, "y": fly}, "radial": {"x": frx, "y": fry}},
            "all": {"layered": {"x": alx, "y": aly}, "radial": {"x": arx, "y": ary}},
        }

    payload["lane_headers"] = {"focus": f_headers, "all": a_headers}
    data_json = json.dumps(payload).replace("</", "<\\/")
    default_scope = "focus" if payload["counts"]["total"] > payload["counts"]["focus"] else "all"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<style>
  :root {{
    --bg: #0b0e14;
    --panel: rgba(15, 19, 26, 0.96);
    --sidebar: #0d1117;
    --border: #21262d;
    --text: #e6edf3;
    --muted: #8b949e;
    --direct: #f59e0b;
    --downstream: #38bdf8;
    --test: #34d399;
    --context: #94a3b8;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    padding: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Inter, Roboto, sans-serif;
    overflow: hidden;
    height: {height}px;
  }}
  .shell {{
    display: flex;
    width: 100%;
    height: 100%;
    border: 1px solid var(--border);
    border-radius: 10px;
    overflow: hidden;
    background: var(--bg);
  }}
  .canvas-pane {{
    position: relative;
    flex: 1;
    min-width: 0;
    height: 100%;
    overflow: hidden;
  }}
  .toolbar {{
    position: absolute;
    top: 10px;
    left: 10px;
    right: 10px;
    z-index: 10;
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    align-items: center;
    justify-content: space-between;
    pointer-events: none;
  }}
  .toolbar-group {{
    display: flex;
    gap: 5px;
    align-items: center;
    background: var(--panel);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 4px 7px;
    pointer-events: auto;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
  }}
  .btn {{
    background: #161b22;
    color: var(--text);
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    font-weight: 500;
    cursor: pointer;
    transition: all 0.14s ease;
    white-space: nowrap;
  }}
  .btn:hover {{ background: #1f2630; border-color: #4b5563; }}
  .btn.active {{
    background: #2563eb;
    border-color: #3b82f6;
    color: #fff;
  }}
  .search-wrap {{
    display: flex;
    align-items: center;
    gap: 5px;
  }}
  .search {{
    background: #0b0e14;
    border: 1px solid #30363d;
    border-radius: 6px;
    color: var(--text);
    padding: 5px 9px;
    font-size: 12px;
    width: 160px;
    outline: none;
  }}
  .search:focus {{ border-color: #38bdf8; }}
  .match-count {{
    font-size: 11px;
    color: #93c5fd;
    padding: 0 4px;
    white-space: nowrap;
  }}
  .legend {{
    position: absolute;
    left: 10px;
    bottom: 10px;
    z-index: 10;
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 12px;
    background: var(--panel);
    backdrop-filter: blur(10px);
    border: 1px solid var(--border);
    border-radius: 9px;
    padding: 6px 12px;
    font-size: 11.5px;
    box-shadow: 0 6px 18px rgba(0, 0, 0, 0.35);
  }}
  .legend-item {{ display: flex; align-items: center; gap: 6px; color: #cbd5e1; }}
  .dot {{ width: 9px; height: 9px; border-radius: 50%; display: inline-block; }}
  .scope-pill {{
    color: var(--muted);
    border-left: 1px solid #30363d;
    padding-left: 10px;
    font-variant-numeric: tabular-nums;
  }}
  .inspector-pane {{
    width: 292px;
    flex-shrink: 0;
    height: 100%;
    overflow-y: auto;
    background: var(--sidebar);
    border-left: 1px solid var(--border);
    padding: 14px;
    font-size: 12px;
  }}
  .inspector-pane.collapsed {{ display: none; }}
  .inspector-pane h4 {{
    margin: 4px 0 6px 0;
    font-size: 13px;
    color: #f8fafc;
    word-break: break-all;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }}
  .badge {{
    display: inline-block;
    font-size: 10px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    padding: 2px 8px;
    border-radius: 999px;
    margin-bottom: 6px;
  }}
  .section-title {{
    margin-top: 12px;
    margin-bottom: 5px;
    font-size: 10.5px;
    font-weight: 700;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }}
  .pill-list {{ display: flex; flex-wrap: wrap; gap: 5px; }}
  .file-pill {{
    background: #161b22;
    border: 1px solid #30363d;
    border-radius: 6px;
    padding: 3px 7px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #cbd5e1;
    cursor: pointer;
    text-align: left;
    word-break: break-all;
    transition: border-color 0.12s ease, background 0.12s ease;
  }}
  .file-pill:hover {{
    background: #1f2937;
    border-color: #38bdf8;
    color: #f8fafc;
  }}
  .line-pill {{
    background: rgba(245, 158, 11, 0.14);
    border: 1px solid rgba(245, 158, 11, 0.4);
    border-radius: 6px;
    padding: 2px 7px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    font-size: 11px;
    color: #fcd34d;
  }}
  svg {{
    width: 100%;
    height: 100%;
    cursor: grab;
    display: block;
    user-select: none;
  }}
  svg:active {{ cursor: grabbing; }}
  .edge-line {{
    fill: none;
    transition: opacity 0.18s ease, stroke 0.18s ease;
  }}
  .edge-animated {{
    stroke-dasharray: 6 5;
    animation: flow 1.8s linear infinite;
  }}
  @keyframes flow {{
    from {{ stroke-dashoffset: 22; }}
    to {{ stroke-dashoffset: 0; }}
  }}
  .node-group {{ cursor: pointer; transition: opacity 0.18s ease; }}
  .node-title {{
    font-size: 12.5px;
    font-weight: 600;
    fill: #f8fafc;
    pointer-events: none;
  }}
  .node-sub {{
    font-size: 10.5px;
    fill: #94a3b8;
    pointer-events: none;
  }}
  .lane-title {{
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    pointer-events: none;
  }}
</style>
</head>
<body>
<div class="shell">
  <div class="canvas-pane" id="canvasPane">
    <div class="toolbar">
      <div class="toolbar-group">
        <button class="btn active" id="btn-layered" onclick="setLayout('layered')">Flow Lanes</button>
        <button class="btn" id="btn-radial" onclick="setLayout('radial')">Blast Orbit</button>
        <span style="color:#30363d">|</span>
        <button class="btn" id="btn-focus" onclick="setScope('focus')">Blast Focus</button>
        <button class="btn" id="btn-all" onclick="setScope('all')">Full Repo</button>
      </div>
      <div class="toolbar-group">
        <div class="search-wrap">
          <input class="search" id="searchInput" placeholder="Filter file node..." oninput="onSearchInput()" onkeydown="onSearchKey(event)" />
          <span class="match-count" id="matchCount"></span>
        </div>
        <button class="btn" title="Zoom in (or Ctrl+scroll)" onclick="zoomBy(1.22)">+</button>
        <button class="btn" title="Zoom out (or Ctrl+scroll)" onclick="zoomBy(0.82)">-</button>
        <button class="btn" title="Fit visible nodes" onclick="resetView()">Fit</button>
        <button class="btn active" id="btn-inspector" title="Toggle inspector panel" onclick="toggleInspector()">Inspector</button>
      </div>
    </div>

    <svg id="canvas">
      <defs>
        <pattern id="grid" width="28" height="28" patternUnits="userSpaceOnUse">
          <circle cx="1" cy="1" r="1" fill="rgba(148,163,184,0.14)" />
        </pattern>
        <marker id="arrow-ctx" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#94a3b8" />
        </marker>
        <marker id="arrow-hot" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6.5" markerHeight="6.5" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#38bdf8" />
        </marker>
        <marker id="arrow-sel" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M 0 1.5 L 9 5 L 0 8.5 z" fill="#ffffff" />
        </marker>
      </defs>
      <rect width="100%" height="100%" fill="url(#grid)" />
      <g id="viewport">
        <g id="lanesLayer"></g>
        <g id="edgesLayer"></g>
        <g id="nodesLayer"></g>
      </g>
    </svg>

    <div class="legend">
      <div class="legend-item"><span class="dot" style="background:var(--direct);box-shadow:0 0 6px var(--direct)"></span>Direct Target</div>
      <div class="legend-item"><span class="dot" style="background:var(--downstream);box-shadow:0 0 6px var(--downstream)"></span>Downstream</div>
      <div class="legend-item"><span class="dot" style="background:var(--test);box-shadow:0 0 6px var(--test)"></span>Tests</div>
      <div class="legend-item"><span class="dot" style="background:var(--context)"></span>Context</div>
      <span class="scope-pill" id="scopeStats"></span>
    </div>
  </div>

  <aside class="inspector-pane" id="inspector">
    <h4>Select a node</h4>
    <div style="color:#94a3b8;line-height:1.5">
      Click any file card to inspect its call sites, callers, and imports. Drag to pan, scroll to zoom, and switch between
      <b>Flow Lanes</b> and <b>Blast Orbit</b>.
    </div>
  </aside>
</div>

<script>
const GRAPH = {data_json};
const NODE_W = {NODE_W};
const NODE_H = {NODE_H};
const HALF_W = NODE_W / 2;
const HALF_H = NODE_H / 2;

const COLORS = {{
  direct:     {{ stroke: '#f59e0b', fill: '#2a1606', accent: '#f59e0b', badgeBg: '#f59e0b', badgeText: '#111827' }},
  downstream: {{ stroke: '#38bdf8', fill: '#0b2239', accent: '#38bdf8', badgeBg: '#38bdf8', badgeText: '#082f49' }},
  test:       {{ stroke: '#34d399', fill: '#072a22', accent: '#34d399', badgeBg: '#34d399', badgeText: '#022c22' }},
  context:    {{ stroke: '#64748b', fill: '#151c28', accent: '#94a3b8', badgeBg: '#475569', badgeText: '#f8fafc' }},
}};

let layout = 'layered';
let scope = '{default_scope}';
let selectedId = null;
let scale = 1.0;
let panX = 0.0;
let panY = 0.0;
let dragging = false;
let dragStart = {{ x: 0, y: 0 }};

const svg = document.getElementById('canvas');
const viewport = document.getElementById('viewport');
const lanesLayer = document.getElementById('lanesLayer');
const edgesLayer = document.getElementById('edgesLayer');
const nodesLayer = document.getElementById('nodesLayer');
const inspector = document.getElementById('inspector');
const scopeStats = document.getElementById('scopeStats');
const matchCount = document.getElementById('matchCount');

function canvasSize() {{
  const rect = svg.getBoundingClientRect();
  return {{
    w: rect.width > 40 ? rect.width : 820,
    h: rect.height > 40 ? rect.height : {height},
  }};
}}

function nodePos(node) {{
  if (node.layouts && node.layouts[scope] && node.layouts[scope][layout]) {{
    return node.layouts[scope][layout];
  }}
  return node[layout] || {{ x: 0, y: 0 }};
}}

function applyTransform() {{
  viewport.setAttribute('transform', `translate(${{panX}},${{panY}}) scale(${{scale}})`);
}}

function setLayout(nextLayout) {{
  layout = nextLayout;
  document.getElementById('btn-layered').classList.toggle('active', layout === 'layered');
  document.getElementById('btn-radial').classList.toggle('active', layout === 'radial');
  render();
  fitVisible();
}}

function setScope(nextScope) {{
  scope = nextScope;
  document.getElementById('btn-focus').classList.toggle('active', scope === 'focus');
  document.getElementById('btn-all').classList.toggle('active', scope === 'all');
  const visibleIds = new Set(visibleNodes().map(n => n.id));
  if (selectedId && !visibleIds.has(selectedId)) {{
    selectedId = null;
  }}
  render();
  fitVisible();
}}

function toggleInspector() {{
  const hidden = inspector.classList.toggle('collapsed');
  document.getElementById('btn-inspector').classList.toggle('active', !hidden);
  fitVisible();
}}

function zoomBy(factor, clientX, clientY) {{
  const prevScale = scale;
  const nextScale = Math.max(0.08, Math.min(2.8, scale * factor));
  if (nextScale === prevScale) return;

  const rect = svg.getBoundingClientRect();
  const cx = clientX !== undefined ? clientX - rect.left : rect.width / 2;
  const cy = clientY !== undefined ? clientY - rect.top : rect.height / 2;

  const ratio = nextScale / prevScale;
  panX = cx - (cx - panX) * ratio;
  panY = cy - (cy - panY) * ratio;
  scale = nextScale;
  applyTransform();
}}

function resetView() {{
  fitVisible();
}}

function fitNodes(targetNodes) {{
  const {{ w: viewW, h: viewH }} = canvasSize();
  if (!targetNodes.length) {{
    scale = 1.0;
    panX = viewW / 2;
    panY = viewH / 2;
    applyTransform();
    return;
  }}
  let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
  targetNodes.forEach(n => {{
    const p = nodePos(n);
    minX = Math.min(minX, p.x - HALF_W);
    maxX = Math.max(maxX, p.x + HALF_W);
    minY = Math.min(minY, p.y - HALF_H - (layout === 'layered' ? 42 : 12));
    maxY = Math.max(maxY, p.y + HALF_H + 12);
  }});
  const padX = 48;
  const padTop = 64;
  const padBottom = 56;
  const availW = Math.max(160, viewW - padX * 2);
  const availH = Math.max(140, viewH - padTop - padBottom);
  const contentW = Math.max(220, maxX - minX);
  const contentH = Math.max(120, maxY - minY);

  scale = Math.max(0.12, Math.min(1.12, Math.min(availW / contentW, availH / contentH)));
  const cx = (minX + maxX) / 2;
  const cy = (minY + maxY) / 2;
  const centerScreenY = padTop + availH / 2;
  panX = viewW / 2 - cx * scale;
  panY = centerScreenY - cy * scale;
  applyTransform();
}}

function fitVisible() {{
  fitNodes(visibleNodes());
}}

function visibleNodes() {{
  return GRAPH.nodes.filter(n => scope === 'all' || n.in_focus);
}}

function selectAndFocus(nodeId) {{
  const target = GRAPH.nodes.find(n => n.id === nodeId);
  if (!target) return;
  if (!target.in_focus && scope === 'focus') {{
    scope = 'all';
    document.getElementById('btn-focus').classList.remove('active');
    document.getElementById('btn-all').classList.add('active');
  }}
  selectedId = target.id;
  render();
  renderInspector(target);
  const p = nodePos(target);
  const {{ w: viewW, h: viewH }} = canvasSize();
  if (scale < 0.65) scale = 0.85;
  panX = viewW / 2 - p.x * scale;
  panY = viewH / 2 - p.y * scale;
  applyTransform();
}}

function escapeHtml(text) {{
  return String(text)
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}}

function renderInspector(node) {{
  if (!node) return;
  const theme = COLORS[node.role];
  const linesHtml = node.lines && node.lines.length
    ? `<div class="section-title">Flagged Lines</div><div class="pill-list">${{node.lines.map(l => `<span class="line-pill">Line ${{l}}</span>`).join('')}}</div>`
    : '';
  const incHtml = node.incoming.length
    ? `<div class="section-title">Called By (${{node.incoming.length}})</div><div class="pill-list">${{node.incoming.map(f => `<button class="file-pill" data-node-id="${{escapeHtml(f)}}" onclick="selectAndFocus(this.dataset.nodeId)">${{escapeHtml(f)}}</button>`).join('')}}</div>`
    : '';
  const outHtml = node.outgoing.length
    ? `<div class="section-title">Imports (${{node.outgoing.length}})</div><div class="pill-list">${{node.outgoing.map(f => `<button class="file-pill" data-node-id="${{escapeHtml(f)}}" onclick="selectAndFocus(this.dataset.nodeId)">${{escapeHtml(f)}}</button>`).join('')}}</div>`
    : '';

  inspector.innerHTML = `
    <span class="badge" style="background:${{theme.badgeBg}};color:${{theme.badgeText}}">${{escapeHtml(node.role_label)}}</span>
    <h4>${{escapeHtml(node.id)}}</h4>
    <div style="color:#cbd5e1;line-height:1.45">${{escapeHtml(node.reason)}}</div>
    ${{linesHtml}}
    ${{incHtml}}
    ${{outHtml}}
  `;
}}

function truncateLabel(str, maxLen) {{
  if (str.length <= maxLen) return str;
  return str.slice(0, maxLen - 3) + '...';
}}

function truncateFolder(str, maxLen) {{
  if (str.length <= maxLen) return str;
  return '...' + str.slice(-(maxLen - 3));
}}

function boxIntersection(cx, cy, tx, ty, pad) {{
  const dx = tx - cx;
  const dy = ty - cy;
  if (dx === 0 && dy === 0) return {{ x: cx, y: cy }};
  const hw = HALF_W + pad;
  const hh = HALF_H + pad;
  const sx = dx !== 0 ? hw / Math.abs(dx) : Infinity;
  const sy = dy !== 0 ? hh / Math.abs(dy) : Infinity;
  const t = Math.min(sx, sy);
  return {{ x: cx + dx * t, y: cy + dy * t }};
}}

function edgePathD(p1, p2) {{
  if (layout === 'layered') {{
    const dx = p2.x - p1.x;
    const dy = p2.y - p1.y;
    if (dx > 28) {{
      // Clean left-to-right S-curve between lanes or sub-columns.
      const x1 = p1.x + HALF_W;
      const y1 = p1.y;
      const x2 = p2.x - HALF_W - 4;
      const y2 = p2.y;
      const cOffset = Math.max(44, Math.min(140, Math.abs(x2 - x1) * 0.48));
      return `M ${{x1}} ${{y1}} C ${{x1 + cOffset}} ${{y1}}, ${{x2 - cOffset}} ${{y2}}, ${{x2}} ${{y2}}`;
    }}
    if (dx < -28) {{
      // Backward edge: route gracefully around top or bottom.
      const x1 = p1.x - HALF_W;
      const y1 = p1.y;
      const x2 = p2.x + HALF_W + 4;
      const y2 = p2.y;
      const arch = (dy >= 0 ? -1 : 1) * Math.min(90, Math.max(45, Math.abs(dx) * 0.18));
      const mx = (x1 + x2) / 2;
      const my = (y1 + y2) / 2 + arch;
      return `M ${{x1}} ${{y1}} Q ${{mx}} ${{my}} ${{x2}} ${{y2}}`;
    }}
    // Same-column vertical edge: loop cleanly on the right side so it never hides behind cards.
    const x1 = p1.x + HALF_W;
    const y1 = p1.y;
    const x2 = p2.x + HALF_W + 4;
    const y2 = p2.y;
    const bulge = Math.min(30, Math.max(18, Math.abs(dy) * 0.15));
    return `M ${{x1}} ${{y1}} C ${{x1 + bulge}} ${{y1}}, ${{x2 + bulge}} ${{y2}}, ${{x2}} ${{y2}}`;
  }}

  // Radial (Blast Orbit): exact node-box boundary anchor with gentle curve.
  const start = boxIntersection(p1.x, p1.y, p2.x, p2.y, 0);
  const end = boxIntersection(p2.x, p2.y, p1.x, p1.y, 5);
  const mx = (start.x + end.x) / 2;
  const my = (start.y + end.y) / 2;
  const dx = end.x - start.x;
  const dy = end.y - start.y;
  const dist = Math.hypot(dx, dy) || 1;
  const curve = Math.min(26, dist * 0.08);
  const cx = mx - (dy / dist) * curve;
  const cy = my + (dx / dist) * curve;
  return `M ${{start.x}} ${{start.y}} Q ${{cx}} ${{cy}} ${{end.x}} ${{end.y}}`;
}}

function onSearchInput() {{
  render();
}}

function onSearchKey(event) {{
  if (event.key === 'Enter') {{
    const query = (document.getElementById('searchInput').value || '').trim().toLowerCase();
    if (!query) {{
      fitVisible();
      return;
    }}
    const matches = visibleNodes().filter(n => n.id.toLowerCase().includes(query));
    if (matches.length) {{
      fitNodes(matches);
    }}
  }}
}}

function render() {{
  const query = (document.getElementById('searchInput').value || '').trim().toLowerCase();
  const visible = visibleNodes();
  const visibleSet = new Set(visible.map(n => n.id));
  const nodeMap = new Map(visible.map(n => [n.id, n]));

  scopeStats.textContent = `${{visible.length}} / ${{GRAPH.counts.total}} files`;

  if (query) {{
    const hits = visible.filter(n => n.id.toLowerCase().includes(query)).length;
    matchCount.textContent = `${{hits}} match${{hits === 1 ? '' : 'es'}}`;
  }} else {{
    matchCount.textContent = '';
  }}

  if (!selectedId && visible.length) {{
    const firstHot = visible.find(n => n.role === 'direct') || visible[0];
    selectedId = firstHot.id;
    renderInspector(firstHot);
  }}

  lanesLayer.innerHTML = '';
  edgesLayer.innerHTML = '';
  nodesLayer.innerHTML = '';

  // Render lane headers and subtle lane backdrops in Flow Lanes view.
  if (layout === 'layered' && GRAPH.lane_headers && GRAPH.lane_headers[scope]) {{
    const ys = visible.map(n => nodePos(n).y);
    const minY = ys.length ? Math.min(...ys) - HALF_H - 18 : -100;
    const maxY = ys.length ? Math.max(...ys) + HALF_H + 18 : 100;

    GRAPH.lane_headers[scope].forEach(hdr => {{
      const bg = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      bg.setAttribute('x', hdr.left);
      bg.setAttribute('y', minY - 34);
      bg.setAttribute('width', Math.max(80, hdr.right - hdr.left));
      bg.setAttribute('height', (maxY - minY) + 46);
      bg.setAttribute('rx', '12');
      bg.setAttribute('fill', 'rgba(255,255,255,0.015)');
      bg.setAttribute('stroke', 'rgba(148,163,184,0.10)');
      bg.setAttribute('stroke-width', '1');
      lanesLayer.appendChild(bg);

      const label = document.createElementNS('http://www.w3.org/2000/svg', 'text');
      label.setAttribute('x', hdr.x);
      label.setAttribute('y', minY - 12);
      label.setAttribute('text-anchor', 'middle');
      label.setAttribute('class', 'lane-title');
      label.setAttribute('fill', hdr.color);
      label.textContent = `${{hdr.label}} (${{hdr.count}})`;
      lanesLayer.appendChild(label);
    }});
  }}

  const visibleEdges = GRAPH.edges.filter(e => visibleSet.has(e.source) && visibleSet.has(e.target));
  const animateBlast = visibleEdges.length <= 45;

  visibleEdges.forEach(edge => {{
    const srcNode = nodeMap.get(edge.source);
    const dstNode = nodeMap.get(edge.target);
    const p1 = nodePos(srcNode);
    const p2 = nodePos(dstNode);
    const touchesSelected = selectedId && (edge.source === selectedId || edge.target === selectedId);
    const isHot = srcNode.role !== 'context' && dstNode.role !== 'context';

    const path = document.createElementNS('http://www.w3.org/2000/svg', 'path');
    path.setAttribute('d', edgePathD(p1, p2));

    let stroke = 'rgba(148, 163, 184, 0.50)';
    let marker = 'url(#arrow-ctx)';
    let strokeWidth = '1.35';
    let opacity = selectedId ? '0.32' : '0.68';
    let cls = 'edge-line';

    if (touchesSelected) {{
      stroke = '#ffffff';
      marker = 'url(#arrow-sel)';
      strokeWidth = '2.3';
      opacity = '1';
      cls = 'edge-line edge-animated';
    }} else if (isHot) {{
      stroke = '#38bdf8';
      marker = 'url(#arrow-hot)';
      strokeWidth = '1.85';
      opacity = '0.88';
      if (animateBlast) cls = 'edge-line edge-animated';
    }}

    if (query) {{
      const matchesQuery = edge.source.toLowerCase().includes(query) || edge.target.toLowerCase().includes(query);
      if (!matchesQuery) opacity = '0.12';
    }}

    path.setAttribute('class', cls);
    path.setAttribute('stroke', stroke);
    path.setAttribute('stroke-width', strokeWidth);
    path.setAttribute('opacity', opacity);
    path.setAttribute('marker-end', marker);
    edgesLayer.appendChild(path);
  }});

  visible.forEach(node => {{
    const p = nodePos(node);
    const theme = COLORS[node.role];
    const isMatch = !query || node.id.toLowerCase().includes(query);
    const isSelected = node.id === selectedId;

    const g = document.createElementNS('http://www.w3.org/2000/svg', 'g');
    g.setAttribute('class', 'node-group');
    g.setAttribute('transform', `translate(${{p.x}},${{p.y}})`);
    g.setAttribute('opacity', isMatch ? '1' : '0.20');
    g.onclick = () => {{
      selectedId = node.id;
      renderInspector(node);
      render();
    }};

    const tooltip = document.createElementNS('http://www.w3.org/2000/svg', 'title');
    tooltip.textContent = `${{node.id}} (${{node.role_label}})`;
    g.appendChild(tooltip);

    if (isSelected || node.role === 'direct') {{
      const halo = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
      halo.setAttribute('x', -(HALF_W + 4));
      halo.setAttribute('y', -(HALF_H + 4));
      halo.setAttribute('width', NODE_W + 8);
      halo.setAttribute('height', NODE_H + 8);
      halo.setAttribute('rx', '13');
      halo.setAttribute('fill', 'none');
      halo.setAttribute('stroke', isSelected ? '#ffffff' : theme.stroke);
      halo.setAttribute('stroke-width', isSelected ? '2.2' : '1.2');
      halo.setAttribute('opacity', isSelected ? '0.95' : '0.45');
      g.appendChild(halo);
    }}

    const rect = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    rect.setAttribute('x', -HALF_W);
    rect.setAttribute('y', -HALF_H);
    rect.setAttribute('width', NODE_W);
    rect.setAttribute('height', NODE_H);
    rect.setAttribute('rx', '10');
    rect.setAttribute('fill', theme.fill);
    rect.setAttribute('stroke', theme.stroke);
    rect.setAttribute('stroke-width', isSelected ? '2.4' : '1.6');
    g.appendChild(rect);

    // Subtle left role accent stripe for quick visual scanning.
    const bar = document.createElementNS('http://www.w3.org/2000/svg', 'rect');
    bar.setAttribute('x', -HALF_W + 4);
    bar.setAttribute('y', -HALF_H + 8);
    bar.setAttribute('width', '4');
    bar.setAttribute('height', NODE_H - 16);
    bar.setAttribute('rx', '2');
    bar.setAttribute('fill', theme.accent);
    g.appendChild(bar);

    const shortLabel = truncateLabel(node.label, 24);
    const title = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    title.setAttribute('x', '4');
    title.setAttribute('y', '-4');
    title.setAttribute('text-anchor', 'middle');
    title.setAttribute('class', 'node-title');
    title.textContent = shortLabel;
    g.appendChild(title);

    const subText = node.lines && node.lines.length
      ? `${{node.role_label}} · L${{node.lines.slice(0, 3).join(',')}}${{node.lines.length > 3 ? '+' : ''}}`
      : (node.folder === '.' ? node.role_label : truncateFolder(node.folder, 26));
    const sub = document.createElementNS('http://www.w3.org/2000/svg', 'text');
    sub.setAttribute('x', '4');
    sub.setAttribute('y', '14');
    sub.setAttribute('text-anchor', 'middle');
    sub.setAttribute('class', 'node-sub');
    sub.textContent = subText;
    g.appendChild(sub);

    nodesLayer.appendChild(g);
  }});
}}

svg.addEventListener('mousedown', e => {{
  if (e.target.closest('.node-group')) return;
  dragging = true;
  dragStart = {{ x: e.clientX - panX, y: e.clientY - panY }};
}});
window.addEventListener('mousemove', e => {{
  if (!dragging) return;
  panX = e.clientX - dragStart.x;
  panY = e.clientY - dragStart.y;
  applyTransform();
}});
window.addEventListener('mouseup', () => {{ dragging = false; }});
svg.addEventListener('wheel', e => {{
  if (!e.ctrlKey && !e.metaKey) return;
  e.preventDefault();
  zoomBy(e.deltaY < 0 ? 1.12 : 0.89, e.clientX, e.clientY);
}}, {{ passive: false }});
window.addEventListener('resize', () => fitVisible());

document.getElementById('btn-focus').classList.toggle('active', scope === 'focus');
document.getElementById('btn-all').classList.toggle('active', scope === 'all');
render();
requestAnimationFrame(() => fitVisible());
</script>
</body>
</html>
"""
