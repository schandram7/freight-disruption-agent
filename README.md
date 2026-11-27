# Freight Disruption Agent

**An LLM agent that reads road-closure bulletins and reroutes truck freight using an optimization model.**

When a winter storm shuts I-5 over the Grapevine, someone has to work out which loads go where and what it costs. This project automates that loop:

1. **Read.** An LLM reads a free-text bulletin (Caltrans alert, news item, dispatcher chatter) and maps it onto the road network.
2. **Update.** Affected road segments get a new capacity: 0 if closed, a fraction if lanes are lost, 1 if reopened.
3. **Optimize.** A multi-commodity min-cost flow LP (Google OR-Tools) reroutes every shipment around the damage.
4. **Explain.** The agent writes an operations brief covering the added cost per day, rerouted lanes, stranded loads and new bottlenecks.

It runs with or without an API key. Without one, a rule-based extractor follows the same pipeline.

| Normal day | I-5 Grapevine closed | Grapevine **and** Tehachapi closed |
|---|---|---|
| ![](docs/baseline_map.png) | ![](docs/grapevine_map.png) | ![](docs/two_pass_map.png) |

## Quick start

```bash
pip install -r requirements.txt

# No API key needed: rule-based agent
python run.py data/news/01_grapevine_snow.txt --mode rules

# LLM agent (tool-calling loop); uses the Anthropic API
export ANTHROPIC_API_KEY=sk-...
python run.py data/news/06_hard_paraphrase.txt --mode llm

python -m pytest -q          # 11 tests
python evaluate.py           # extractor precision / recall
```

Each run writes the following to `outputs/`: `*_brief.md` (the ops brief), `*_result.json` (the full plan), `*_map.png`, and `*_trace.jsonl` (every tool call, for observability).

## Example: I-5 Grapevine closed by snow

| Metric | Value |
|---|---|
| Daily network cost | $4,526,400 → $5,074,800 (**+$548,400/day**) |
| Shipments rerouted | 6 of 12, all still delivered |
| New bottleneck | SR-58 Tehachapi Pass at 100% |

Northbound loads shift to SR-14 → SR-58 until Tehachapi fills. The rest go up US-101 to San Jose and around through Oakland. If Tehachapi closes too (bulletin 02), US-101 saturates, **700 truckloads/day cannot move**, and cost nearly doubles. That signals a need to hold freight at the ports or move it by rail.

## How it works

```mermaid
flowchart LR
    B[Bulletin text] --> A{Agent}
    A -- list_network --> N[(Network: 15 nodes, 22 segments, 12 shipment lanes)]
    A -- set_edge_capacity --> G[Guardrails: valid edge? evidence quoted from bulletin? factor in 0..1]
    G --> N
    A -- solve_and_compare --> O[OR-Tools LP: multi-commodity min-cost flow]
    O --> C[Diff vs normal plan]
    C --> A
    A --> R[Ops brief + map + JSON + trace]
```

### Optimization model

For shipments *k* (origin *o_k*, destination *d_k*, volume *D_k*) and directed arcs *a* with cost *c_a*, capacity *cap_a* and disruption factor *f_a*:

```
min   Σ_k Σ_a c_a · x[k,a]  +  P · Σ_k u[k]

s.t.  Σ_out x[k,a] − Σ_in x[k,a] = (D_k − u[k])   at o_k
                                 = −(D_k − u[k])  at d_k
                                 = 0              elsewhere
      Σ_k x[k,a] ≤ f_a · cap_a                    for every arc a
      0 ≤ u[k] ≤ D_k,   x ≥ 0
```

`u[k]` is the unmet demand, with penalty *P* = $5,000 per truckload. This keeps the model feasible even when a region is cut off, and the size of `u` measures how much freight the disruption strands. Arc flows are then decomposed into origin-to-destination paths for the brief.

### Agent design

- **Tool use.** The LLM chooses the calls (`list_network`, `set_edge_capacity`, `solve_and_compare`) in a bounded loop of at most 12 turns. See `src/freight_agent/agent.py`.
- **Guardrails.** Unknown edge IDs are rejected. So is any evidence that does not appear word for word in the bulletin, which is a cheap hallucination check. Capacity factors are clipped to [0, 1], and a plan is always solved even if the model stops early.
- **Grounded numbers.** The system prompt forbids invented figures. Every number in the brief comes from the solver.
- **Observability.** Each LLM turn and tool call is written to a JSONL trace.

### Evaluation

`data/eval/labels.json` holds gold labels for six bulletins. `evaluate.py` scores precision, recall and factor accuracy.

| Extractor | Precision | Recall | Factor accuracy |
|---|---|---|---|
| Rule-based | 1.00 | 0.78 | 1.00 |
| LLM | run `python evaluate.py --mode llm` | | |

The rule extractor never flags a road wrongly, but it misses bulletin 06. That one says "the Ridge Route" and "the Carquinez span" and never names a keyword. This is the case for the LLM. The label set is small, and the rules were written alongside it, so treat these numbers as a test harness, not a benchmark.

## Project layout

```
data/        nodes.csv, edges.csv, shipments.csv, news/*.txt, eval/labels.json
src/freight_agent/
  network.py    load network and demand
  optimizer.py  OR-Tools LP and path decomposition
  extractor.py  rule-based and LLM extractors, grounding check
  agent.py      LLM tool-use agent, rule agent, tracing
  report.py     plan comparison, markdown brief, map
  cli.py
tests/       optimizer invariants, extractor, agent loop with a scripted fake client
```

## Limitations and next steps

- The network, capacities and costs are **illustrative**, not Caltrans data. Next step: load the real CA State Highway Network and FAF5 freight flows.
- Steady-state daily flows only. A time-expanded network would capture when a closure starts and ends.
- Rail (BNSF/UP intermodal) as an alternative mode for stranded loads.
- Live feeds: Caltrans QuickMap / CHP incident APIs in place of text files.
- Bridge vulnerability scores, so the agent can flag at-risk segments before they fail.

## License

MIT
