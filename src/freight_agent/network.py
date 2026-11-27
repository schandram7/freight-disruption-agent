"""Load the freight network and shipment demand from CSV files."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parents[2] / "data"

COST_PER_MILE = 2.40      # USD per truckload-mile (illustrative)
AVG_SPEED_MPH = 50.0      # used only for reporting travel time


@dataclass
class Edge:
    edge_id: str
    a: str
    b: str
    route: str
    miles: float
    capacity: float               # truckloads/day, each direction
    keywords: list[str] = field(default_factory=list)

    @property
    def cost(self) -> float:
        return self.miles * COST_PER_MILE

    def label(self) -> str:
        return f"{self.edge_id} {self.route} {self.a}-{self.b}"


@dataclass
class Shipment:
    shipment_id: str
    origin: str
    destination: str
    volume: float                 # truckloads/day
    commodity: str


@dataclass
class Network:
    nodes: dict[str, dict]
    edges: dict[str, Edge]
    shipments: list[Shipment]

    def arcs(self):
        """Yield directed arcs (arc_id, edge, tail, head). Each edge is two-way."""
        for e in self.edges.values():
            yield f"{e.edge_id}+", e, e.a, e.b
            yield f"{e.edge_id}-", e, e.b, e.a

    def summary(self) -> list[dict]:
        """Compact edge table that an LLM can read."""
        return [
            {
                "edge_id": e.edge_id,
                "route": e.route,
                "between": f"{self.nodes[e.a]['name']} <-> {self.nodes[e.b]['name']}",
                "miles": e.miles,
                "capacity_per_day": e.capacity,
                "landmarks": e.keywords,
            }
            for e in self.edges.values()
        ]


def load_network(data_dir: Path | str = DATA_DIR) -> Network:
    data_dir = Path(data_dir)
    with open(data_dir / "nodes.csv", newline="") as f:
        nodes = {r["node_id"]: r for r in csv.DictReader(f)}
    edges = {}
    with open(data_dir / "edges.csv", newline="") as f:
        for r in csv.DictReader(f):
            edges[r["edge_id"]] = Edge(
                edge_id=r["edge_id"], a=r["from"], b=r["to"], route=r["route"],
                miles=float(r["miles"]), capacity=float(r["capacity"]),
                keywords=[k.strip() for k in r["keywords"].split("|") if k.strip()],
            )
    shipments = []
    with open(data_dir / "shipments.csv", newline="") as f:
        for r in csv.DictReader(f):
            shipments.append(Shipment(
                r["shipment_id"], r["origin"], r["destination"],
                float(r["truckloads_per_day"]), r["commodity"],
            ))
    for e in edges.values():
        if e.a not in nodes or e.b not in nodes:
            raise ValueError(f"Edge {e.edge_id} uses an unknown node")
    return Network(nodes, edges, shipments)
