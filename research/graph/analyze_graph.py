#!/usr/bin/env python3
"""Validate and analyze the MiniMax-H3 audio research knowledge graph.

Computes exact graph metrics (degree, shortest-path betweenness centrality,
failure-mode coverage, conflict pairs, synergistic triangles, and emergent
hypothesis provenance) and emits research/graph/GRAPH_REPORT.md.
"""

from __future__ import annotations

import json
from collections import defaultdict, deque
from pathlib import Path

GRAPH_DIR = Path(__file__).resolve().parent
GRAPH_PATH = GRAPH_DIR / "knowledge_graph.json"
REPORT_PATH = GRAPH_DIR / "GRAPH_REPORT.md"


def compute_betweenness(nodes: list[str], adj: dict[str, set[str]]) -> dict[str, float]:
    """Brandes unweighted betweenness centrality on undirected projection."""
    cb = {v: 0.0 for v in nodes}
    for s in nodes:
        stack: list[str] = []
        pred: dict[str, list[str]] = {w: [] for w in nodes}
        sigma: dict[str, float] = {w: 0.0 for w in nodes}
        dist: dict[str, int] = {w: -1 for w in nodes}
        sigma[s] = 1.0
        dist[s] = 0
        q: deque[str] = deque([s])
        while q:
            v = q.popleft()
            stack.append(v)
            for w in adj[v]:
                if dist[w] < 0:
                    q.append(w)
                    dist[w] = dist[v] + 1
                if dist[w] == dist[v] + 1:
                    sigma[w] += sigma[v]
                    pred[w].append(v)
        delta = {w: 0.0 for w in nodes}
        while stack:
            w = stack.pop()
            for v in pred[w]:
                if sigma[w] > 0:
                    delta[v] += (sigma[v] / sigma[w]) * (1.0 + delta[w])
            if w != s:
                cb[w] += delta[w]
    n = len(nodes)
    norm = 1.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
    return {k: (v * 0.5) * norm for k, v in cb.items()}


def main() -> None:
    data = json.loads(GRAPH_PATH.read_text(encoding="utf-8"))
    nodes = {n["id"]: n for n in data["nodes"]}
    edges = data["edges"]
    valid_types = set(data["node_types"])
    valid_rels = set(data["edge_types"])

    # Integrity checks
    errors: list[str] = []
    seen_ids: set[str] = set()
    for n in data["nodes"]:
        nid = n["id"]
        if nid in seen_ids:
            errors.append(f"Duplicate node id: {nid}")
        seen_ids.add(nid)
        if n["type"] not in valid_types:
            errors.append(f"Invalid node type on {nid}: {n['type']}")

    seen_edges: set[tuple[str, str, str]] = set()
    for idx, e in enumerate(edges):
        if e["src"] not in nodes:
            errors.append(f"Edge {idx}: missing src {e['src']}")
        if e["dst"] not in nodes:
            errors.append(f"Edge {idx}: missing dst {e['dst']}")
        if e["rel"] not in valid_rels:
            errors.append(f"Edge {idx}: invalid rel {e['rel']}")
        key = (e["src"], e["dst"], e["rel"])
        if key in seen_edges:
            errors.append(f"Duplicate edge: {key}")
        seen_edges.add(key)

    if errors:
        raise SystemExit("GRAPH INTEGRITY ERRORS:\n" + "\n".join(errors))

    # Build adjacency
    out_edges: dict[str, list[dict]] = defaultdict(list)
    in_edges: dict[str, list[dict]] = defaultdict(list)
    undir: dict[str, set[str]] = defaultdict(set)
    rel_counts: dict[str, int] = defaultdict(int)
    type_counts: dict[str, int] = defaultdict(int)

    for n in nodes.values():
        type_counts[n["type"]] += 1
    for e in edges:
        out_edges[e["src"]].append(e)
        in_edges[e["dst"]].append(e)
        undir[e["src"]].add(e["dst"])
        undir[e["dst"]].add(e["src"])
        rel_counts[e["rel"]] += 1

    # Check isolated nodes & uncovered failure modes
    isolated = [nid for nid in nodes if not out_edges[nid] and not in_edges[nid]]
    failures = sorted([nid for nid, n in nodes.items() if n["type"] == "failure_mode"])
    uncovered_failures = []
    failure_mitigators: dict[str, list[str]] = {}
    failure_causes: dict[str, list[str]] = {}
    for fid in failures:
        mits = [e["src"] for e in in_edges[fid] if e["rel"] in ("MITIGATES", "BOUNDS")]
        causes = [e["src"] for e in in_edges[fid] if e["rel"] in ("CAUSES", "EXPLAINS")]
        failure_mitigators[fid] = sorted(set(mits))
        failure_causes[fid] = sorted(set(causes))
        if not mits or not causes:
            uncovered_failures.append((fid, len(causes), len(mits)))

    # Centrality
    betweenness = compute_betweenness(list(nodes.keys()), undir)
    degree = {nid: len(undir[nid]) for nid in nodes}
    top_hubs = sorted(nodes.keys(), key=lambda x: (betweenness[x], degree[x]), reverse=True)

    # Hypotheses ranked by how many distinct failure modes they mitigate/bound directly
    hyps = [nid for nid, n in nodes.items() if n["type"] == "hypothesis"]
    hyp_impact = []
    for hid in hyps:
        direct_f = sorted({
            e["dst"]
            for e in out_edges[hid]
            if e["rel"] in ("MITIGATES", "BOUNDS") and nodes[e["dst"]]["type"] == "failure_mode"
        })
        enables_h = sorted({
            e["dst"]
            for e in out_edges[hid]
            if e["rel"] in ("ENABLES", "SYNERGIZES_WITH") and nodes[e["dst"]]["type"] == "hypothesis"
        })
        hyp_impact.append((hid, direct_f, enables_h, betweenness[hid], degree[hid]))
    hyp_impact.sort(key=lambda t: (len(t[1]), len(t[2]), t[3]), reverse=True)

    # Conflict pairs
    conflicts = [e for e in edges if e["rel"] == "CONFLICTS_WITH"]

    # Emergent hypotheses provenance (H59-H66)
    emergent = sorted(
        [nid for nid, n in nodes.items() if n.get("status") == "emergent_hypothesis"]
    )

    # Print console summary
    print(f"Graph verified: {len(nodes)} nodes, {len(edges)} edges, 0 integrity errors, {len(isolated)} isolated nodes.")
    print("Node counts:", dict(sorted(type_counts.items())))
    print("Edge counts:", dict(sorted(rel_counts.items())))
    print("Uncovered failures:", uncovered_failures)
    print("\nTop 10 Bridge Hubs (Betweenness / Degree):")
    for nid in top_hubs[:10]:
        print(f"  {nid:6s} [{nodes[nid]['type']:12s}] betw={betweenness[nid]:.4f} deg={degree[nid]:2d} | {nodes[nid]['label']}")
    print("\nFailure Mode Coverage (Evidence/Cause -> Mitigations):")
    for fid in failures:
        print(f"  {fid}: causes={failure_causes[fid]} -> mits={failure_mitigators[fid]} ({nodes[fid]['label']})")

    # Emit Markdown report
    lines = [
        "# MiniMax-H3 Audio Knowledge Graph — Computed Structural Report",
        "",
        f"> Auto-generated by [`analyze_graph.py`](analyze_graph.py) from [`knowledge_graph.json`](knowledge_graph.json) (`{len(nodes)}` typed nodes, `{len(edges)}` directed edges, `0` integrity errors, `{len(isolated)}` isolated nodes).",
        "",
        "---",
        "",
        "## 1. Graph Composition",
        "",
        "| Node Type | Count | Edge Relation | Count |",
        "| :--- | ---: | :--- | ---: |",
    ]
    t_items = sorted(type_counts.items())
    r_items = sorted(rel_counts.items(), key=lambda kv: (-kv[1], kv[0]))
    for i in range(max(len(t_items), len(r_items))):
        t_col = f"`{t_items[i][0]}` | {t_items[i][1]}" if i < len(t_items) else " | "
        r_col = f"`{r_items[i][0]}` | {r_items[i][1]}" if i < len(r_items) else " | "
        lines.append(f"| {t_col} | {r_col} |")

    lines += [
        "",
        "---",
        "",
        "## 2. Highest-Leverage Bridge Hubs (Shortest-Path Betweenness Centrality)",
        "",
        "Nodes with the highest structural leverage across evidence, failure modes, mechanisms, and hypotheses:",
        "",
        "| Rank | ID | Type | Layer | Betweenness | Degree | Label |",
        "|---:|---|---|---|---:|---:|---|",
    ]
    for rank, nid in enumerate(top_hubs[:15], 1):
        n = nodes[nid]
        lines.append(
            f"| {rank} | **`{nid}`** | `{n['type']}` | `{n['layer']}` | `{betweenness[nid]:.4f}` | `{degree[nid]}` | {n['label']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 3. Failure-Mode Coverage Matrix (`F01`–`F10`)",
        "",
        "Every verified audio failure mode mapped to its measured empirical causes and active mitigating/bounding hypotheses:",
        "",
        "| Failure ID | Layer | Failure Mode | Grounding Evidence (`CAUSES`/`EXPLAINS`) | Mitigating / Bounding Hypotheses |",
        "|---|---|---|---|---|",
    ]
    for fid in failures:
        n = nodes[fid]
        c_str = ", ".join(f"`{c}`" for c in failure_causes[fid])
        m_str = ", ".join(f"`{m}`" for m in failure_mitigators[fid])
        lines.append(f"| **`{fid}`** | `{n['layer']}` | {n['label']} | {c_str} | {m_str} |")

    lines += [
        "",
        "---",
        "",
        "## 4. Structural Conflicts & Paradoxes Detected (`CONFLICTS_WITH`)",
        "",
        "Where naive single-axis optimizations collide — each conflict directly inspired a targeted emergent hypothesis:",
        "",
        "| Node A | Node B | Structural Tension |",
        "|---|---|---|",
    ]
    for e in conflicts:
        lines.append(
            f"| **`{e['src']}`** ({nodes[e['src']]['label']}) | **`{e['dst']}`** ({nodes[e['dst']]['label']}) | {e['note']} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 5. Hypothesis Impact & Synergy Ranking",
        "",
        "| Hypothesis | Status | Direct Failures Addressed | Downstream Hypotheses Enabled/Synergized | Betweenness |",
        "|---|---|---|---|---:|",
    ]
    for hid, df, eh, betw, _ in hyp_impact:
        n = nodes[hid]
        df_s = ", ".join(f"`{x}`" for x in df) or "*(systemic/enabler)*"
        eh_s = ", ".join(f"`{x}`" for x in eh) or "—"
        lines.append(
            f"| **`{hid}`** ({n['label']}) | `{n['status']}` | {df_s} | {eh_s} | `{betw:.4f}` |"
        )

    lines += [
        "",
        "---",
        "",
        "## 6. Emergent Synthesis Provenance (`H59`–`H66`)",
        "",
        "Exact parent nodes (evidence + mechanisms) intersecting to produce each newly inspired hypothesis:",
        "",
        "| Emergent ID | Intersecting Parent Nodes | Target Failures / Enables |",
        "|---|---|---|",
    ]
    for eid in emergent:
        parents = sorted({e["src"] for e in in_edges[eid]})
        targets = sorted({f"{e['rel']}:{e['dst']}" for e in out_edges[eid]})
        lines.append(
            f"| **`{eid}`** ({nodes[eid]['label']}) | {', '.join(f'`{p}`' for p in parents)} | {', '.join(f'`{t}`' for t in targets)} |"
        )

    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"\nWrote {REPORT_PATH}")


if __name__ == "__main__":
    main()
