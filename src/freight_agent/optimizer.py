"""Multi-commodity min-cost flow rerouting model (OR-Tools, GLOP LP solver).

Sets
    K  shipments (commodities), each with origin o_k, destination d_k, volume D_k
    A  directed arcs (every road segment is two arcs, one per direction)
Variables
    x[k,a] >= 0   truckloads/day of shipment k on arc a
    u[k]   >= 0   truckloads/day of shipment k that cannot be delivered
Objective
    min  sum_k sum_a c_a x[k,a]  +  P * sum_k u[k]
Constraints
    flow balance:  out(n) - in(n) = (D_k - u[k]) if n = o_k,
                                    -(D_k - u[k]) if n = d_k, else 0
    capacity:      sum_k x[k,a] <= cap_a * f_a      (f_a = disruption factor)
    u[k] <= D_k
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

from ortools.linear_solver import pywraplp

from .network import AVG_SPEED_MPH, Network

UNMET_PENALTY = 5000.0   # USD per undelivered truckload/day (delay + expedite cost)


@dataclass
class Solution:
    status: str
    total_cost: float
    transport_cost: float
    unmet: dict[str, float]
    paths: dict[str, list[tuple[list[str], float]]]    # shipment -> [(node path, volume)]
    arc_flow: dict[str, float]
    edge_util: dict[str, float]                          # edge_id -> max direction utilisation
    factors: dict[str, float] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "status": self.status,
            "total_cost_per_day": round(self.total_cost, 2),
            "transport_cost_per_day": round(self.transport_cost, 2),
            "unmet_truckloads": {k: round(v, 1) for k, v in self.unmet.items() if v > 1e-6},
            "routes": {
                k: [{"path": "->".join(p), "truckloads": round(v, 1)} for p, v in paths]
                for k, paths in self.paths.items()
            },
            "bottlenecks": {e: round(u, 3) for e, u in self.edge_util.items() if u > 0.95},
        }


def solve(net: Network, factors: dict[str, float] | None = None) -> Solution:
    """Solve the rerouting LP. `factors` maps edge_id -> remaining capacity share (0 = closed)."""
    factors = dict(factors or {})
    solver = pywraplp.Solver.CreateSolver("GLOP")
    if solver is None:
        raise RuntimeError("GLOP solver unavailable")

    arcs = list(net.arcs())
    out_arcs, in_arcs = defaultdict(list), defaultdict(list)
    for arc_id, _e, tail, head in arcs:
        out_arcs[tail].append(arc_id)
        in_arcs[head].append(arc_id)

    x, u = {}, {}
    for s in net.shipments:
        u[s.shipment_id] = solver.NumVar(0, s.volume, f"u_{s.shipment_id}")
        for arc_id, *_ in arcs:
            x[s.shipment_id, arc_id] = solver.NumVar(0, solver.infinity(), f"x_{s.shipment_id}_{arc_id}")

    # flow balance
    for s in net.shipments:
        k = s.shipment_id
        for n in net.nodes:
            flow_out = sum(x[k, a] for a in out_arcs[n])
            flow_in = sum(x[k, a] for a in in_arcs[n])
            if n == s.origin:
                solver.Add(flow_out - flow_in == s.volume - u[k])
            elif n == s.destination:
                solver.Add(flow_out - flow_in == -(s.volume - u[k]))
            else:
                solver.Add(flow_out - flow_in == 0)

    # capacity (shared by all shipments)
    for arc_id, e, *_ in arcs:
        f = min(max(factors.get(e.edge_id, 1.0), 0.0), 1.0)
        solver.Add(sum(x[s.shipment_id, arc_id] for s in net.shipments) <= e.capacity * f)

    cost = {arc_id: e.cost for arc_id, e, *_ in arcs}
    transport = sum(cost[a] * x[k, a] for (k, a) in x)
    solver.Minimize(transport + UNMET_PENALTY * sum(u.values()))

    status = solver.Solve()
    names = {pywraplp.Solver.OPTIMAL: "optimal", pywraplp.Solver.FEASIBLE: "feasible",
             pywraplp.Solver.INFEASIBLE: "infeasible"}
    status_name = names.get(status, f"status_{status}")
    if status not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
        raise RuntimeError(f"Solver failed: {status_name}")

    flows = {key: var.solution_value() for key, var in x.items()}
    arc_flow = defaultdict(float)
    for (k, a), v in flows.items():
        arc_flow[a] += v

    edge_util = {}
    for arc_id, e, *_ in arcs:
        cap = e.capacity * min(max(factors.get(e.edge_id, 1.0), 0.0), 1.0)
        util = arc_flow[arc_id] / cap if cap > 1e-9 else (0.0 if arc_flow[arc_id] < 1e-6 else float("inf"))
        edge_util[e.edge_id] = max(edge_util.get(e.edge_id, 0.0), util)

    tail_head = {arc_id: (t, h) for arc_id, _e, t, h in arcs}
    paths = {s.shipment_id: _decompose(s.origin, s.destination,
                                       {a: flows[s.shipment_id, a] for a, *_ in arcs}, tail_head)
             for s in net.shipments}

    transport_val = sum(cost[a] * v for (k, a), v in flows.items())
    return Solution(
        status=status_name,
        total_cost=solver.Objective().Value(),
        transport_cost=transport_val,
        unmet={k: var.solution_value() for k, var in u.items()},
        paths=paths,
        arc_flow=dict(arc_flow),
        edge_util=edge_util,
        factors=factors,
    )


def _decompose(origin, dest, flow, tail_head, eps=1e-6):
    """Split one shipment's arc flows into origin->destination paths."""
    flow = {a: v for a, v in flow.items() if v > eps}
    paths = []
    for _ in range(50):
        path, node, used, seen = [origin], origin, [], {origin}
        while node != dest:
            nxt = next((a for a, v in flow.items() if v > eps and tail_head[a][0] == node
                        and tail_head[a][1] not in seen), None)
            if nxt is None:
                break
            used.append(nxt)
            node = tail_head[nxt][1]
            seen.add(node)
            path.append(node)
        if node != dest or not used:
            break
        vol = min(flow[a] for a in used)
        for a in used:
            flow[a] -= vol
        paths.append((path, vol))
    paths.sort(key=lambda p: -p[1])
    return paths


def path_miles(net: Network, path: list[str]) -> float:
    lookup = {}
    for e in net.edges.values():
        lookup[(e.a, e.b)] = lookup[(e.b, e.a)] = e.miles
    return sum(lookup[(path[i], path[i + 1])] for i in range(len(path) - 1))


def path_hours(net: Network, path: list[str]) -> float:
    return path_miles(net, path) / AVG_SPEED_MPH
