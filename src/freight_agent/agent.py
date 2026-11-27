"""The agent: read a bulletin, update the network, re-optimise, explain.

LLMAgent     - a tool-calling LLM decides which tools to call.
RuleAgent    - same tools, fixed order, no API key needed.
Both log every step to a JSONL trace for observability.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

from .extractor import DEFAULT_MODEL, Disruption, RuleExtractor, evidence_is_grounded
from .network import Network
from .optimizer import solve
from .report import compare

MAX_TURNS = 12

SYSTEM_PROMPT = """You are a freight operations agent for a California truck network.
Given a disruption bulletin you must:
1. Call list_network to see the road segments (edge_ids).
2. For every segment whose capacity the bulletin changes, call set_edge_capacity with
   capacity_factor 0 (closed), a fraction such as 0.5 (lanes lost), or 1 (reopened).
   Quote the supporting sentence exactly as evidence. Do not touch roads that are only
   mentioned as open.
3. Call solve_and_compare to re-optimise routes and compare with the normal plan.
4. Finish with a short operations brief (under 200 words): what closed, added cost per day,
   which lanes are rerouted and how, any loads that cannot move, and one recommendation.
Never invent numbers; use only tool outputs."""

TOOLS = [
    {"name": "list_network", "description": "List road segments with edge_id, route, endpoints, "
     "capacity and landmark keywords.", "input_schema": {"type": "object", "properties": {}}},
    {"name": "set_edge_capacity", "description": "Set the share of normal capacity left on a segment.",
     "input_schema": {"type": "object", "properties": {
         "edge_id": {"type": "string"},
         "capacity_factor": {"type": "number", "minimum": 0, "maximum": 1},
         "evidence": {"type": "string", "description": "exact sentence from the bulletin"}},
         "required": ["edge_id", "capacity_factor", "evidence"]}},
    {"name": "solve_and_compare", "description": "Re-optimise all shipments with current capacities "
     "and compare with the undisrupted plan.", "input_schema": {"type": "object", "properties": {}}},
]


class Tracer:
    def __init__(self, path: Path | str | None):
        self.path = Path(path) if path else None
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text("")

    def log(self, event: str, **data):
        if self.path:
            with open(self.path, "a") as f:
                f.write(json.dumps({"t": round(time.time(), 3), "event": event, **data}, default=str) + "\n")


class _Tools:
    """State shared by both agents."""

    def __init__(self, net: Network, bulletin: str, tracer: Tracer):
        self.net, self.bulletin, self.tracer = net, bulletin, tracer
        self.disruptions: dict[str, Disruption] = {}
        self.baseline = solve(net)
        self.current = None
        self.diff = None

    def list_network(self):
        return self.net.summary()

    def set_edge_capacity(self, edge_id, capacity_factor, evidence, source="llm"):
        if edge_id not in self.net.edges:
            return {"error": f"unknown edge_id {edge_id}"}
        if not evidence_is_grounded(evidence, self.bulletin):
            return {"error": "evidence not found in bulletin; quote the sentence exactly"}
        f = min(max(float(capacity_factor), 0.0), 1.0)
        self.disruptions[edge_id] = Disruption(edge_id, f, evidence, source)
        return {"ok": True, "edge": self.net.edges[edge_id].label(), "capacity_factor": f}

    def solve_and_compare(self):
        factors = {k: d.capacity_factor for k, d in self.disruptions.items()}
        self.current = solve(self.net, factors)
        self.diff = compare(self.net, self.baseline, self.current)
        return self.diff

    def call(self, name, args):
        fn = {"list_network": self.list_network, "set_edge_capacity": self.set_edge_capacity,
              "solve_and_compare": self.solve_and_compare}.get(name)
        out = fn(**args) if fn else {"error": f"unknown tool {name}"}
        self.tracer.log("tool", name=name, args=args, result_preview=str(out)[:300])
        return out


class RuleAgent:
    """Deterministic pipeline using the rule-based extractor."""

    name = "rules"

    def __init__(self, net: Network, trace_path=None):
        self.net, self.trace_path = net, trace_path

    def run(self, bulletin: str) -> dict:
        tracer = Tracer(self.trace_path)
        tools = _Tools(self.net, bulletin, tracer)
        for d in RuleExtractor(self.net).extract(bulletin):
            tools.call("set_edge_capacity", {"edge_id": d.edge_id, "capacity_factor": d.capacity_factor,
                                             "evidence": d.evidence, "source": "rules"})
        diff = tools.call("solve_and_compare", {})
        return {"disruptions": list(tools.disruptions.values()), "solution": tools.current,
                "baseline": tools.baseline, "diff": diff, "narrative": _template_brief(self.net, tools)}


class LLMAgent:
    """The LLM chooses the tool calls; we validate and execute them."""

    name = "llm"

    def __init__(self, net: Network, client=None, model: str = DEFAULT_MODEL, trace_path=None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.net, self.client, self.model, self.trace_path = net, client, model, trace_path

    def run(self, bulletin: str) -> dict:
        tracer = Tracer(self.trace_path)
        tools = _Tools(self.net, bulletin, tracer)
        messages = [{"role": "user", "content": f"BULLETIN:\n{bulletin}"}]
        narrative = ""
        for turn in range(MAX_TURNS):
            resp = self.client.messages.create(model=self.model, max_tokens=2000,
                                               system=SYSTEM_PROMPT, tools=TOOLS, messages=messages)
            tracer.log("llm", turn=turn, stop_reason=resp.stop_reason,
                       usage=getattr(resp, "usage", None))
            messages.append({"role": "assistant", "content": resp.content})
            calls = [b for b in resp.content if getattr(b, "type", None) == "tool_use"]
            if not calls:
                narrative = "\n".join(b.text for b in resp.content if getattr(b, "type", None) == "text")
                break
            results = []
            for b in calls:
                out = tools.call(b.name, dict(b.input))
                results.append({"type": "tool_result", "tool_use_id": b.id,
                                "content": json.dumps(out, default=str)[:12000],
                                "is_error": isinstance(out, dict) and "error" in out})
            messages.append({"role": "user", "content": results})
        if tools.current is None:                         # guardrail: always end with a solved plan
            tools.call("solve_and_compare", {})
        return {"disruptions": list(tools.disruptions.values()), "solution": tools.current,
                "baseline": tools.baseline, "diff": tools.diff,
                "narrative": narrative or _template_brief(self.net, tools)}


def _template_brief(net: Network, tools: _Tools) -> str:
    d = tools.diff
    if not tools.disruptions:
        return "No capacity changes found in the bulletin; the normal plan stands."
    roads = ", ".join(f"{net.edges[k].route} ({net.edges[k].a}-{net.edges[k].b}) at {v.capacity_factor:.0%}"
                      for k, v in tools.disruptions.items())
    lines = [f"Capacity changes: {roads}.",
             f"Re-optimised plan adds ${d['added_cost_per_day']:,.0f}/day; "
             f"{len(d['shipments_affected'])} shipments rerouted."]
    if d["unmet_truckloads"] > 0:
        lines.append(f"{d['unmet_truckloads']:,.0f} truckloads/day cannot move and need holding, "
                     "rail diversion or rescheduling.")
    if d["bottlenecks"]:
        lines.append("Now at capacity: " + ", ".join(b["edge"] for b in d["bottlenecks"][:3]) + ".")
    return " ".join(lines)


def make_agent(net: Network, mode: str = "auto", trace_path=None):
    if mode == "rules" or (mode == "auto" and not os.environ.get("ANTHROPIC_API_KEY")):
        return RuleAgent(net, trace_path)
    return LLMAgent(net, trace_path=trace_path)
