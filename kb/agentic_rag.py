"""Part 3 — Agentic retrieval with a *sufficient context* check.

Flat RAG retrieves once and hopes. Here a cheap controller model looks at the evidence
gathered so far and decides (Joren et al., "Sufficient Context", ICLR 2025):

    sufficient?  -> answer
    otherwise    -> one more action: search(new query) | open_page(slug) | follow_links(slug)

until the evidence is sufficient or the step budget runs out.

    python -m kb.agentic_rag "Can I use the 3D view together with map mode?"
"""
from __future__ import annotations

import json
import sys
from functools import lru_cache

from . import llm
from .crawl import load_pages
from .flat_rag import format_chunks, generate
from .retriever import get_retriever

MAX_EVIDENCE_CHARS = 14000      # what the controller and the generator get to see
PAGE_CHARS = 5000               # open_page truncates long pages

JUDGE_SYSTEM = """You control retrieval for a question-answering agent over the Graph Nexus SDK docs.
Look at the question and the evidence collected so far. Evidence is SUFFICIENT only if a careful reader
could answer EVERY part of the question from it alone, without guessing.

Reply with one JSON object and nothing else:
{"sufficient": true|false,
 "missing": "<which part of the question is not yet supported; empty if sufficient>",
 "action": "answer" | "search" | "open_page" | "follow_links",
 "arg": "<search query, or a page slug from the evidence>"}

Actions:
- search: keyword search with a NEW query (name the API symbol or feature for the missing part).
- open_page: read the full page when a snippet is cut off or a section is clearly relevant.
- follow_links: list the pages a given page links to, when the answer is probably one hop away.
- answer: only when sufficient.
Tips: multi-part questions usually need one search per part. For "does X need / support Y" questions,
look for a second page that confirms or contradicts the first. Never repeat a previous action."""


@lru_cache(maxsize=1)
def _pages() -> dict[str, dict]:
    return {p["slug"]: p for p in load_pages()}


# --------------------------------------------------------------------------- tools
def tool_search(query: str, k: int = 4) -> list[dict]:
    return [{"id": c["id"], "slug": c["slug"], "text": c["text"]} for c in get_retriever().search(query, k)]


def tool_open_page(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    return [{"id": f"{page['slug']}#page", "slug": page["slug"],
             "text": f"{page['title']} (full page)\n\n{page['markdown'][:PAGE_CHARS]}"}]


def tool_follow_links(slug: str) -> list[dict]:
    page = _pages().get(slug.strip().strip("[]"))
    if not page:
        return []
    lines = [f"- {s}: {_pages()[s]['title']}" for s in page["links"] if s in _pages()]
    if page.get("next") in _pages():
        lines.append(f"- {page['next']}: {_pages()[page['next']]['title']} (next page)")
    return [{"id": f"{page['slug']}#links", "slug": page["slug"],
             "text": f"Pages linked from {page['slug']}:\n" + "\n".join(lines)}]


TOOLS = {"search": tool_search, "open_page": tool_open_page, "follow_links": tool_follow_links}


def _context(evidence: dict[str, dict]) -> str:
    text = format_chunks(list(evidence.values()))
    return text[-MAX_EVIDENCE_CHARS:] if len(text) > MAX_EVIDENCE_CHARS else text


# --------------------------------------------------------------------------- agent
def judge(question: str, evidence: dict[str, dict], history: list[dict]) -> dict:
    """Ask the fast model for a sufficiency verdict + next action. Always returns a dict with
    keys sufficient (bool), missing (str), action (str), arg (str)."""
    slugs = list(dict.fromkeys(it["slug"] for it in evidence.values()))
    done = "\n".join(f"- {h.get('action')}({h.get('arg', '')})" for h in history) or "- search(<the question itself>)"
    prompt = (f"Question: {question}\n\n"
              f"Evidence collected so far:\n{_context(evidence) or '(none)'}\n\n"
              f"Pages already in the evidence: {', '.join(slugs) or '(none)'}\n"
              f"Previous actions (do NOT repeat any of them):\n{done}\n\n"
              "Reply with the JSON object only.")
    raw = llm.chat(prompt, system=JUDGE_SYSTEM, tier="fast", max_tokens=300)
    return _normalise_verdict(llm.parse_json(raw, default={}))


def _normalise_verdict(v) -> dict:
    """Coerce whatever the controller said into a safe verdict. Anything unusable -> answer."""
    if not isinstance(v, dict):
        v = {}
    suff = v.get("sufficient", False)
    if isinstance(suff, str):
        suff = suff.strip().lower() in ("true", "yes", "1")
    suff = bool(suff)
    action = str(v.get("action") or "").strip().lower()
    arg = v.get("arg")
    arg = "" if arg is None else str(arg).strip()
    if suff or action not in TOOLS or not arg:   # sufficient, unknown action or nothing to act on
        action = "answer"
    if action == "answer":
        arg = ""
    return {"sufficient": suff, "missing": str(v.get("missing") or ""), "action": action, "arg": arg}


def answer(question: str, max_steps: int = 4) -> dict:
    """Run the loop. Returns {answer, pages, steps, sufficient, trace, context_tokens}.

    1. Start with tool_search(question).
    2. Up to max_steps times: verdict = judge(...); append it to the trace; stop if it says answer;
       otherwise run TOOLS[action](arg) and add new items to the evidence (dedupe by id).
       If an action adds nothing new, stop (the agent is stuck).
    3. generate(question, context). Record whether the last verdict was sufficient: that is the
       signal for *selective generation* (you may abstain when it is False).
    """
    evidence: dict[str, dict] = {it["id"]: it for it in tool_search(question)}
    trace: list[dict] = []
    stop = "max_steps"
    for _ in range(max_steps):
        verdict = judge(question, evidence, trace)
        trace.append(verdict)
        if verdict["action"] == "answer":
            stop = "sufficient" if verdict["sufficient"] else "judge_answer"
            verdict["added"] = []
            break
        new = [it for it in TOOLS[verdict["action"]](verdict["arg"]) if it["id"] not in evidence]
        verdict["added"] = [it["id"] for it in new]
        if not new:                                  # the action brought nothing new: stuck
            stop = "stuck"
            break
        evidence.update({it["id"]: it for it in new})
    context = _context(evidence)
    sufficient = bool(trace and trace[-1]["sufficient"])
    return {"answer": generate(question, context),
            # only pages that survived the MAX_EVIDENCE_CHARS cut actually reached the generator
            "pages": list(dict.fromkeys(it["slug"] for it in evidence.values() if f"[{it['slug']}]" in context)),
            "steps": len(trace), "sufficient": sufficient, "stop": stop, "trace": trace,
            "context_tokens": llm.approx_tokens(context)}


if __name__ == "__main__":
    q = " ".join(sys.argv[1:]) or "Can I use the 3D view together with map mode?"
    out = answer(q)
    for i, t in enumerate(out["trace"], 1):
        print(f"step {i}: sufficient={t['sufficient']} -> {t['action']}({t['arg']})  missing: {t['missing'][:80]}")
    print("\n" + out["answer"])
    print("\npages:", ", ".join(out["pages"]))
    print(json.dumps({k: out[k] for k in ("steps", "sufficient", "context_tokens")}))
