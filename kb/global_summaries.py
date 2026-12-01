"""Bonus — GraphRAG *global* search with community summaries (Edge et al., 2024, arXiv:2404.16130).

Local GraphRAG (graph_rag.py) starts from entities named in the question. Questions that ask
about the whole corpus ("which measures...", "name five languages...") have no single good seed.
Global search instead:

  1. index   - Louvain communities over the page/concept part of the knowledge graph
               (structural edges dropped), one summary per community (strong model, cached)
  2. map     - every community summary is asked for the points it can contribute to the
               question, with a 0-100 helpfulness score (fast model)
  3. reduce  - the best-scored partial answers are merged into the final answer (strong model,
               same ANSWER_SYSTEM as every other system)

    python -m kb.global_summaries --build                  # communities + summaries
    python -m kb.global_summaries "Which centrality measures ...?"
    python -m kb.global_summaries --eval                   # judge on the aggregation questions
"""
from __future__ import annotations

import argparse
import json
from collections import Counter

import networkx as nx

from . import config, llm
from .crawl import load_pages
from .flat_rag import generate

COMMUNITIES = config.OUT / "communities.json"
GLOBAL_RESULTS = config.OUT / "global_results.json"
SEMANTIC = {"MENTIONS", "MENTIONED_IN", "RELATED", "LINKS_TO"}   # + every llm-layer relation
MAX_FACTS_PER_COMMUNITY = 60
MIN_HELP = 20            # map answers scored below this are dropped before reduce
MAX_REDUCE = 8

SUMMARY_SYSTEM = """You write a community report for a knowledge graph built from the Graph Nexus SDK docs.
You get the pages of one community and the facts extracted from them. Reply in markdown:
# <short title naming the shared theme>
<3-5 sentence summary of what this group of pages covers>
## Key facts
- <up to 15 bullets; keep exact API names, option names, values, lists and limitations; end every
  bullet with its source slug in square brackets, e.g. [graph-nexus-integrations-webgl]>
Use ONLY the given facts."""

MAP_SYSTEM = """You help answer a question about the Graph Nexus SDK from ONE community report.
Reply with one JSON object and nothing else:
{"score": <0-100, how much this report helps answer the question; 0 if irrelevant>,
 "points": ["<fact from the report that helps, with its [slug] citation>", ...]}
Use only the report. Keep exact names and values."""


def _semantic_graph(g: nx.MultiDiGraph) -> nx.Graph:
    """Undirected weighted graph over pages and concepts; structure (sections, NEXT, objects) dropped."""
    h = nx.Graph()
    for u, v, d in g.edges(data=True):
        if d.get("layer") != "llm" and d.get("relation") not in SEMANTIC:
            continue
        if any(g.nodes[n].get("type") in ("Section", "Object") for n in (u, v)):
            continue
        w = float(d.get("weight", 1.0)) if d.get("relation") == "RELATED" else 1.0
        h.add_edge(u, v, weight=h[u][v]["weight"] + w if h.has_edge(u, v) else w)
    return h


def build(seed: int = 42, min_pages: int = 2) -> list[dict]:
    from .graph_build import load
    g = load()
    h = _semantic_graph(g)
    comms = nx.community.louvain_communities(h, weight="weight", seed=seed)
    notes_path = config.OUT / "page_notes.json"
    notes = json.loads(notes_path.read_text(encoding="utf-8")) if notes_path.exists() else {}
    titles = {p["slug"]: p["title"] for p in load_pages()}
    jobs = []
    for nodes in sorted(comms, key=len, reverse=True):
        pages = sorted(n[5:] for n in nodes if n.startswith("page:"))
        if len(pages) < min_pages:
            continue
        facts = []
        for u, v, d in g.edges(data=True):          # llm triples whose source page is in the community
            if d.get("layer") == "llm" and d.get("source") in pages:
                facts.append(f"[{d['source']}] {g.nodes[u].get('label', u)} {d['relation']} "
                             f"{g.nodes[v].get('label', v)}: \"{d.get('evidence', '')}\"")
        for s in pages:                              # page notes from the wiki enrichment step
            facts += [f"[{s}] {f}" for f in notes.get(s, {}).get("facts", [])]
        jobs.append({"pages": pages, "size": len(nodes), "facts": facts[:MAX_FACTS_PER_COMMUNITY]})

    def summarise(job):
        page_list = "\n".join(f"- {s}: {titles.get(s, s)}" for s in job["pages"])
        prompt = f"Pages in this community:\n{page_list}\n\nFacts:\n" + "\n".join(job["facts"])
        return llm.chat(prompt, system=SUMMARY_SYSTEM, tier="strong", max_tokens=1500).strip()

    llm.reset_usage()
    summaries = llm.pmap(summarise, jobs)
    u = llm.reset_usage()
    out = [{"id": i, "pages": j["pages"], "nodes": j["size"], "summary": s} for i, (j, s) in enumerate(zip(jobs, summaries))]
    COMMUNITIES.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
    from .compile_wiki import _save_index_cost
    _save_index_cost("global_summaries", {
        "communities_total": len(comms), "communities_summarised": len(out),
        "graph_nodes": h.number_of_nodes(), "graph_edges": h.number_of_edges(),
        "calls": u.calls, "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
        "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 4)})
    return out


def _communities() -> list[dict]:
    if not COMMUNITIES.exists():
        raise SystemExit("out/communities.json missing: run `python -m kb.global_summaries --build` first")
    return json.loads(COMMUNITIES.read_text(encoding="utf-8"))


def answer(question: str) -> dict:
    comms = _communities()

    def map_one(c):
        raw = llm.chat(f"Question: {question}\n\nCommunity report:\n{c['summary']}",
                       system=MAP_SYSTEM, tier="fast", max_tokens=600)
        data = llm.parse_json(raw, default={})
        data = data if isinstance(data, dict) else {}
        try:
            score = float(data.get("score", 0))
        except (TypeError, ValueError):
            score = 0.0
        points = [str(p) for p in (data.get("points") or []) if str(p).strip()]
        return {"id": c["id"], "score": score, "points": points, "pages": c["pages"]}

    mapped = llm.pmap(map_one, comms)
    useful = sorted((m for m in mapped if m["score"] >= MIN_HELP and m["points"]), key=lambda m: -m["score"])[:MAX_REDUCE]
    context = "\n\n".join(f"Community {m['id']} (helpfulness {m['score']:.0f}):\n" + "\n".join(f"- {p}" for p in m["points"])
                          for m in useful)
    cited = [p for m in useful for p in m["pages"] if f"[{p}]" in context]
    return {"answer": generate(question, context or "(no community report is relevant)"),
            "pages": list(dict.fromkeys(cited)), "communities_used": [m["id"] for m in useful],
            "context_tokens": llm.approx_tokens(context)}


def evaluate(types=("aggregation",)) -> dict:
    """Run global search on the chosen question types with the benchmark judge and metrics."""
    from .benchmark import judge, load_questions, page_recall
    rows = []
    for q in [q for q in load_questions() if q["type"] in types]:
        llm.reset_usage()
        out = answer(q["question"])
        u = llm.reset_usage()
        v = judge(q, out["answer"])
        llm.reset_usage()
        rows.append({"id": q["id"], "type": q["type"], "score": v["score"], "reason": v["reason"],
                     "recall": page_recall(out["pages"], q["gold_pages"]), "answer": out["answer"],
                     "communities_used": out["communities_used"], "calls": u.calls,
                     "input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                     "llm_seconds": round(u.seconds, 1), "cost_usd": round(u.cost_usd(), 5)})
    GLOBAL_RESULTS.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"n": len(rows), "accuracy": sum(r["score"] for r in rows) / max(1, len(rows)),
            "by_id": {r["id"]: r["score"] for r in rows},
            "calls_per_q": sum(r["calls"] for r in rows) / max(1, len(rows))}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("question", nargs="*")
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--eval", action="store_true")
    ap.add_argument("--types", default="aggregation")
    args = ap.parse_args()
    if args.build:
        cs = build()
        print(f"{len(cs)} community summaries; sizes:", Counter(len(c["pages"]) for c in cs))
    if args.eval:
        print(json.dumps(evaluate(tuple(args.types.split(","))), indent=2))
    if args.question:
        out = answer(" ".join(args.question))
        print(out["answer"], "\n\ncommunities:", out["communities_used"], "\npages:", ", ".join(out["pages"]))
