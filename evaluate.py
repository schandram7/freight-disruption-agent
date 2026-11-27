#!/usr/bin/env python3
"""Score an extractor against data/eval/labels.json (precision, recall, factor accuracy).

    python evaluate.py                # rule-based extractor
    python evaluate.py --mode llm     # LLM extractor (needs ANTHROPIC_API_KEY)
"""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT / "src"))
from freight_agent.extractor import LLMExtractor, RuleExtractor  # noqa: E402
from freight_agent.network import load_network  # noqa: E402


def evaluate(extractor, tol=0.1, verbose=True):
    labels = json.loads((ROOT / "data/eval/labels.json").read_text())
    tp = fp = fn = factor_ok = 0
    for fname, gold in labels.items():
        if fname.startswith("_"):
            continue
        pred = {d.edge_id: d.capacity_factor for d in extractor.extract((ROOT / "data/news" / fname).read_text())}
        hits = set(pred) & set(gold)
        tp += len(hits); fp += len(set(pred) - set(gold)); fn += len(set(gold) - set(pred))
        factor_ok += sum(abs(pred[e] - gold[e]) <= tol for e in hits)
        if verbose:
            print(f"{fname:34s} gold={gold}  pred={pred}")
    precision = tp / (tp + fp) if tp + fp else 1.0
    recall = tp / (tp + fn) if tp + fn else 1.0
    factor_acc = factor_ok / tp if tp else 0.0
    return {"precision": precision, "recall": recall, "factor_accuracy": factor_acc}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm"], default="rules")
    a = ap.parse_args()
    net = load_network()
    ex = RuleExtractor(net) if a.mode == "rules" else LLMExtractor(net)
    print(json.dumps(evaluate(ex), indent=2))
