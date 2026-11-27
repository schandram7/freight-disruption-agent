from evaluate import evaluate
from freight_agent.extractor import RuleExtractor, evidence_is_grounded
from freight_agent.network import load_network


def test_rule_extractor_scores():
    scores = evaluate(RuleExtractor(load_network()), verbose=False)
    assert scores["precision"] == 1.0          # never flags a road that is fine
    assert scores["factor_accuracy"] == 1.0
    assert scores["recall"] < 1.0               # misses the paraphrased bulletin (06): the LLM's job


def test_open_roads_are_ignored():
    ex = RuleExtractor(load_network())
    assert ex.extract("US-101 Ventura remains open. Traffic is light on I-880.") == []


def test_percentage_by_and_to():
    ex = RuleExtractor(load_network())
    (d,) = ex.extract("Cajon Pass capacity is cut by 25 percent.")
    assert d.edge_id == "E06" and d.capacity_factor == 0.75
    (d,) = ex.extract("Altamont Pass is reduced to 30% of normal.")
    assert d.edge_id == "E16" and d.capacity_factor == 0.30


def test_grounding_guardrail():
    text = "I-5 is closed over the Grapevine due to snow."
    assert evidence_is_grounded("I-5 is closed over the Grapevine", text)
    assert not evidence_is_grounded("SR-58 is closed at Tehachapi", text)
