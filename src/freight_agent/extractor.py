"""Turn a free-text disruption bulletin into edge capacity changes.

Two extractors share one output format:
  * RuleExtractor - keyword matching, no API key needed (baseline + fallback)
  * LLMExtractor  - an LLM with a forced tool call returning structured JSON
"""
from __future__ import annotations

import json
import os
import re
from dataclasses import asdict, dataclass

from .network import Network

# LLM provider: Anthropic API (set ANTHROPIC_API_KEY). Override the model with FREIGHT_AGENT_MODEL.
DEFAULT_MODEL = os.environ.get("FREIGHT_AGENT_MODEL", "claude-sonnet-5-5")


@dataclass
class Disruption:
    edge_id: str
    capacity_factor: float      # 0 = closed, 0.5 = half capacity, 1 = reopened
    evidence: str               # sentence from the bulletin that supports it
    source: str = "rules"

    def to_dict(self):
        return asdict(self)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip().lower()


def evidence_is_grounded(evidence: str, bulletin: str) -> bool:
    """Guardrail: the quoted evidence must actually appear in the bulletin."""
    ev = _norm(evidence).strip(" .\"'")
    return len(ev) >= 8 and ev in _norm(bulletin)


# ---------------------------------------------------------------- rules
_REOPEN = re.compile(r"\b(reopen(ed|s)?|all clear|flowing normally|lifted)\b", re.I)
_TO_PCT = re.compile(r"\bto (?:roughly |about |approximately )?(\d{1,3}) ?(?:%|percent)", re.I)
_BY_PCT = re.compile(r"\bby (?:roughly |about |approximately )?(\d{1,3}) ?(?:%|percent)", re.I)
_HALF = re.compile(r"\b(one lane|single lane|by (?:about |roughly )?half|half (?:of )?capacity)\b", re.I)
_CLOSED = re.compile(r"\b(closed|closure|shut|impassable|blocked)\b", re.I)


def _factor_from_sentence(s: str) -> float | None:
    if _REOPEN.search(s):
        return 1.0
    if m := _TO_PCT.search(s):
        return min(int(m.group(1)), 100) / 100
    if m := _BY_PCT.search(s):
        return max(0.0, 1 - min(int(m.group(1)), 100) / 100)
    if _HALF.search(s):
        return 0.5
    if _CLOSED.search(s):
        return 0.0
    return None


class RuleExtractor:
    def __init__(self, net: Network):
        self.net = net

    def _edges_in(self, sentence: str) -> list[str]:
        s = sentence.lower()
        return [e.edge_id for e in self.net.edges.values()
                if any(k.lower() in s for k in e.keywords)]

    def extract(self, bulletin: str) -> list[Disruption]:
        sentences = []
        for para in re.split(r"\n\s*\n", bulletin):           # blank line = new paragraph
            text = re.sub(r"\s+", " ", para).strip()
            sentences += [x for x in re.split(r"(?<=[.!?])\s+", text) if x]
        found: dict[str, Disruption] = {}
        last_edges: list[str] = []
        for s in sentences:
            edges = self._edges_in(s)
            factor = _factor_from_sentence(s)
            if not edges and factor is not None and factor < 1.0:
                edges = last_edges           # "...capacity is reduced" refers to the last road named
            if edges and factor is not None:
                for eid in edges:            # later statements override earlier ones
                    found[eid] = Disruption(eid, factor, s.strip())
            if edges:
                last_edges = edges
        return list(found.values())


# ---------------------------------------------------------------- LLM
EXTRACT_TOOL = {
    "name": "report_disruptions",
    "description": "Report every road segment in the network whose capacity the bulletin changes.",
    "input_schema": {
        "type": "object",
        "properties": {
            "disruptions": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "edge_id": {"type": "string", "description": "edge_id from the network table"},
                        "capacity_factor": {"type": "number", "minimum": 0, "maximum": 1,
                                            "description": "0 closed, 0.5 half, 1 reopened/normal"},
                        "evidence": {"type": "string",
                                     "description": "exact sentence copied from the bulletin"},
                    },
                    "required": ["edge_id", "capacity_factor", "evidence"],
                },
            }
        },
        "required": ["disruptions"],
    },
}


class LLMExtractor:
    def __init__(self, net: Network, client=None, model: str = DEFAULT_MODEL):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.net, self.client, self.model = net, client, model

    def extract(self, bulletin: str) -> list[Disruption]:
        system = (
            "You map freight disruption bulletins onto a road network. Only use edge_ids from "
            "this table. Ignore roads that are mentioned as open or unaffected. Copy the evidence "
            "sentence word for word.\n\nNETWORK:\n" + json.dumps(self.net.summary(), indent=1)
        )
        resp = self.client.messages.create(
            model=self.model, max_tokens=1500, system=system,
            tools=[EXTRACT_TOOL], tool_choice={"type": "tool", "name": "report_disruptions"},
            messages=[{"role": "user", "content": bulletin}],
        )
        block = next(b for b in resp.content if getattr(b, "type", None) == "tool_use")
        out = []
        for d in block.input.get("disruptions", []):
            if d.get("edge_id") not in self.net.edges:
                continue                                   # guardrail: unknown edge
            if not evidence_is_grounded(d.get("evidence", ""), bulletin):
                continue                                   # guardrail: hallucinated evidence
            f = min(max(float(d["capacity_factor"]), 0.0), 1.0)
            out.append(Disruption(d["edge_id"], f, d["evidence"], source="llm"))
        return out
