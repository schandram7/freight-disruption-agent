"""Run the LLM agent loop against a scripted fake client (no API key needed)."""
from types import SimpleNamespace as NS

from freight_agent.agent import LLMAgent, RuleAgent
from freight_agent.network import load_network

BULLETIN = "I-5 is closed over the Grapevine due to snow. US-101 remains open."


def _tool(id_, name, args):
    return NS(type="tool_use", id=id_, name=name, input=args)


class FakeClient:
    """Replays a fixed sequence of model turns, recording what the agent sends back."""

    def __init__(self, turns):
        self.turns, self.sent = list(turns), []
        self.messages = self

    def create(self, **kw):
        self.sent.append(kw["messages"][-1])
        content = self.turns.pop(0)
        stop = "tool_use" if any(b.type == "tool_use" for b in content) else "end_turn"
        return NS(content=content, stop_reason=stop, usage=None)


def test_llm_agent_loop_and_guardrails(tmp_path):
    client = FakeClient([
        [_tool("t1", "list_network", {})],
        [_tool("t2", "set_edge_capacity", {"edge_id": "E99", "capacity_factor": 0, "evidence": "I-5 is closed"}),
         _tool("t3", "set_edge_capacity", {"edge_id": "E10", "capacity_factor": 0,
                                           "evidence": "SR-58 closed at Tehachapi"}),
         _tool("t4", "set_edge_capacity", {"edge_id": "E08", "capacity_factor": 0,
                                           "evidence": "I-5 is closed over the Grapevine due to snow."})],
        [_tool("t5", "solve_and_compare", {})],
        [NS(type="text", text="I-5 Grapevine closed; traffic shifted to SR-14/SR-58.")],
    ])
    trace = tmp_path / "trace.jsonl"
    out = LLMAgent(load_network(), client=client, trace_path=trace).run(BULLETIN)

    assert [d.edge_id for d in out["disruptions"]] == ["E08"]       # bad edge + hallucination rejected
    errors = [r for r in client.sent[2]["content"] if r["is_error"]]
    assert len(errors) == 2
    assert out["diff"]["added_cost_per_day"] > 0
    assert out["narrative"].startswith("I-5 Grapevine closed")
    assert trace.read_text().count('"event": "tool"') == 5


def test_rule_agent_matches_llm_plan():
    out = RuleAgent(load_network()).run(BULLETIN)
    assert [d.edge_id for d in out["disruptions"]] == ["E08"]
    assert out["diff"]["unmet_truckloads"] == 0
