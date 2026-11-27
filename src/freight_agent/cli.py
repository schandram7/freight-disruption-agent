"""Command line entry point.

    python run.py data/news/01_grapevine_snow.txt            # auto: LLM agent if an API key is set
    python run.py data/news/01_grapevine_snow.txt --mode rules
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .agent import make_agent
from .network import load_network
from .report import draw_map, markdown_brief


def main(argv=None):
    p = argparse.ArgumentParser(description="Read a freight disruption bulletin and reroute shipments.")
    p.add_argument("bulletin", help="path to a text file with the bulletin")
    p.add_argument("--mode", choices=["auto", "llm", "rules"], default="auto")
    p.add_argument("--out", default="outputs", help="output folder")
    a = p.parse_args(argv)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stem = Path(a.bulletin).stem
    net = load_network()
    agent = make_agent(net, a.mode, trace_path=out / f"{stem}_trace.jsonl")
    result = agent.run(Path(a.bulletin).read_text())

    brief = markdown_brief(net, result["disruptions"], result["diff"], result["narrative"])
    (out / f"{stem}_brief.md").write_text(brief)
    (out / f"{stem}_result.json").write_text(json.dumps(
        {"agent": agent.name, "disruptions": [d.to_dict() for d in result["disruptions"]],
         "diff": result["diff"], "plan": result["solution"].to_dict()}, indent=2))
    draw_map(net, result["baseline"], out / "baseline_map.png", "Normal day: optimal flows")
    draw_map(net, result["solution"], out / f"{stem}_map.png", f"After disruption: {stem}")

    print(brief)
    print(f"[{agent.name} agent] wrote {out}/{stem}_brief.md, _result.json, _map.png, _trace.jsonl")


if __name__ == "__main__":
    main()
