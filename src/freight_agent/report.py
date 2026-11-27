"""Compare baseline vs disrupted plans, write a markdown brief and a network map."""
from __future__ import annotations

from pathlib import Path

from .network import Network
from .optimizer import Solution, path_hours


def compare(net: Network, base: Solution, new: Solution) -> dict:
    changed = []
    for s in net.shipments:
        k = s.shipment_id
        before = ["->".join(p) for p, _ in base.paths[k]]
        after = ["->".join(p) for p, _ in new.paths[k]]
        if before != after or new.unmet[k] > 1e-6:
            hrs_b = max((path_hours(net, p) for p, _ in base.paths[k]), default=0)
            hrs_a = max((path_hours(net, p) for p, _ in new.paths[k]), default=0)
            changed.append({
                "shipment": k, "origin": s.origin, "destination": s.destination,
                "truckloads": s.volume, "commodity": s.commodity,
                "before": [f"{'->'.join(p)} ({v:.0f})" for p, v in base.paths[k]],
                "after": [f"{'->'.join(p)} ({v:.0f})" for p, v in new.paths[k]],
                "unmet": round(new.unmet[k], 1),
                "extra_hours": round(hrs_a - hrs_b, 1),
            })
    return {
        "baseline_cost": round(base.total_cost, 0),
        "disrupted_cost": round(new.total_cost, 0),
        "added_cost_per_day": round(new.total_cost - base.total_cost, 0),
        "added_transport_cost_per_day": round(new.transport_cost - base.transport_cost, 0),
        "unmet_truckloads": round(sum(new.unmet.values()), 1),
        "shipments_affected": changed,
        "bottlenecks": sorted(
            [{"edge": net.edges[e].label(), "utilisation": round(u, 2)}
             for e, u in new.edge_util.items()
             if u > 0.95 and new.factors.get(e, 1) > 0 and u > base.edge_util.get(e, 0) + 0.01],
            key=lambda d: -d["utilisation"]),
    }


def markdown_brief(net: Network, disruptions, diff: dict, narrative: str | None = None) -> str:
    L = ["# Freight disruption brief", ""]
    if narrative:
        L += ["## Agent summary", "", narrative.strip(), ""]
    L += ["## Disruptions detected", "", "| Edge | Road | New capacity | Evidence |", "|---|---|---|---|"]
    for d in disruptions:
        e = net.edges[d.edge_id]
        L.append(f"| {e.edge_id} | {e.route} {e.a}-{e.b} | {d.capacity_factor:.0%} | {d.evidence} |")
    L += ["", "## Impact", "",
          f"- Daily network cost: ${diff['baseline_cost']:,.0f} → ${diff['disrupted_cost']:,.0f} "
          f"(+${diff['added_cost_per_day']:,.0f}/day, of which transport +${diff['added_transport_cost_per_day']:,.0f})",
          f"- Undeliverable truckloads/day: {diff['unmet_truckloads']:,.0f}",
          f"- Shipments rerouted or short: {len(diff['shipments_affected'])} of {len(net.shipments)}", ""]
    if diff["bottlenecks"]:
        L += ["**New bottlenecks (≥95% full):** " + ", ".join(
            f"{b['edge']} ({b['utilisation']:.0%})" for b in diff["bottlenecks"]), ""]
    if diff["shipments_affected"]:
        L += ["## Rerouting plan", "", "| Shipment | Lane | Loads/day | Before | After | Unmet | Δ hours |",
              "|---|---|---|---|---|---|---|"]
        for c in diff["shipments_affected"]:
            L.append(f"| {c['shipment']} | {c['origin']}→{c['destination']} | {c['truckloads']:.0f} | "
                     f"{'<br>'.join(c['before'])} | {'<br>'.join(c['after']) or '—'} | "
                     f"{c['unmet']:.0f} | {c['extra_hours']:+.1f} |")
    L += ["", "_Network, capacities and costs are illustrative, not real Caltrans data._", ""]
    return "\n".join(L)


def draw_map(net: Network, sol: Solution, path: Path | str, title: str = "") -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7.5, 8))
    pos = {n: (float(r["lon"]), float(r["lat"])) for n, r in net.nodes.items()}
    for e in net.edges.values():
        (x1, y1), (x2, y2) = pos[e.a], pos[e.b]
        f = sol.factors.get(e.edge_id, 1.0)
        u = sol.edge_util.get(e.edge_id, 0.0)
        if f == 0:
            ax.plot([x1, x2], [y1, y2], color="#c0392b", lw=2.5, ls="--", zorder=1)
        else:
            color = "#d35400" if u > 0.95 else ("#2e86c1" if u > 0.01 else "#b3b6b7")
            ax.plot([x1, x2], [y1, y2], color=color, lw=1 + 4 * min(u, 1), zorder=1)
        ax.text((x1 + x2) / 2, (y1 + y2) / 2, e.route, fontsize=6.5, color="#555", ha="center")
    for n, (x, y) in pos.items():
        kind = net.nodes[n]["type"]
        ax.scatter(x, y, s=60 if kind == "port" else 35,
                   c="#1b2631" if kind == "port" else "#566573", zorder=2)
        ax.text(x + 0.08, y + 0.05, n, fontsize=8, weight="bold")
    from matplotlib.lines import Line2D
    ax.legend(handles=[
        Line2D([], [], color="#c0392b", ls="--", lw=2.5, label="closed"),
        Line2D([], [], color="#d35400", lw=4, label="at capacity"),
        Line2D([], [], color="#2e86c1", lw=3, label="in use (width = load)"),
        Line2D([], [], color="#b3b6b7", lw=1, label="unused")], loc="lower left", fontsize=8)
    ax.set_title(title or "Freight flows", fontsize=11)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    ax.set_aspect(1.15)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
