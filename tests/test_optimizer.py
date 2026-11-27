import pytest

from freight_agent.network import load_network
from freight_agent.optimizer import solve


@pytest.fixture(scope="module")
def net():
    return load_network()


def test_baseline_delivers_everything(net):
    sol = solve(net)
    assert sol.status == "optimal"
    assert sum(sol.unmet.values()) == pytest.approx(0, abs=1e-6)


def test_paths_carry_full_volume(net):
    sol = solve(net)
    for s in net.shipments:
        moved = sum(v for _, v in sol.paths[s.shipment_id])
        assert moved == pytest.approx(s.volume - sol.unmet[s.shipment_id], abs=1e-4)
        for path, _ in sol.paths[s.shipment_id]:
            assert path[0] == s.origin and path[-1] == s.destination


def test_capacity_respected(net):
    sol = solve(net, {"E08": 0.0, "E02": 0.5})
    for arc_id, e, *_ in net.arcs():
        cap = e.capacity * {"E08": 0.0, "E02": 0.5}.get(e.edge_id, 1.0)
        assert sol.arc_flow.get(arc_id, 0) <= cap + 1e-6


def test_closure_never_lowers_cost(net):
    base = solve(net).total_cost
    assert solve(net, {"E08": 0.0}).total_cost >= base - 1e-6
    assert solve(net, {"E08": 0.0, "E10": 0.0}).total_cost >= solve(net, {"E08": 0.0}).total_cost - 1e-6


def test_double_closure_strands_loads(net):
    sol = solve(net, {"E08": 0.0, "E10": 0.0})
    assert sum(sol.unmet.values()) > 0
