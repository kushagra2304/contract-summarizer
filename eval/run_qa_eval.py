"""End-to-end Q&A evaluation: retrieval + model + verification (Phase 7, Day 26).

    python -m eval.run_qa_eval                     # sample set, configured model
    python -m eval.run_qa_eval --judge             # + LLM-as-judge faithfulness
    python -m eval.run_qa_eval --fake              # smoke test, no API calls

Metrics
- found accuracy: answerable -> found=True, unanswerable -> found=False.
  The second half matters most: it measures "does it admit not knowing?".
- false-answer rate: unanswerable questions that got an answer anyway.
- citation precision: share of verified citations pointing at a GOLD section.
- verified-quote rate: share of citations whose quote really is in the clause
  (Phase 6 check). Low = the model paraphrases instead of copying.
- downgraded: answers replaced by "couldn't verify" (model said found, no quote
  verified). High = the prompt or model needs work.
- faithfulness (--judge): a second LLM call checks every claim is supported.
  WHY optional: it doubles the cost, and a judge is itself a model that can be
  wrong. Spot-check its verdicts by hand before trusting the number.

Uses app/qa.py: exactly the code the API runs.
"""
import asyncio
import csv
import json
from pathlib import Path

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from app.qa import run_qa
from eval.common import EVAL_USER, RESULTS_DIR, base_args, build_index, retriever_for
from eval.dataset import load


class Faithfulness(BaseModel):
    faithful: bool = Field(description="true if every claim in the answer is supported by the sources")
    unsupported_claims: list[str] = Field(default_factory=list, description="Claims not supported, quoted")
    reason: str = Field(description="One sentence explaining the verdict")


def build_judge():
    from app.structured import build_structured_chain
    system = (Path(__file__).parent / "prompts" / "judge_faithfulness_v1.md").read_text(encoding="utf-8")
    prompt = ChatPromptTemplate.from_messages([
        ("system", system),
        ("human", "<sources>\n{sources}\n</sources>\n\nQuestion: {question}\n\nAnswer to judge: {answer}"),
    ])
    return build_structured_chain(prompt, Faithfulness)


async def evaluate(args) -> None:
    data = load(args.dataset, args.cuad, args.max_contracts)
    store, reranker, settings = build_index(data.documents, args.fake)
    retriever = retriever_for(store, reranker, settings)
    if args.fake:
        from eval.fakes import fake_chains
        qa = fake_chains()["qa"]
    else:
        from app.chains.qa_chain import build_qa_chain
        qa = build_qa_chain()
    judge = build_judge() if args.judge and not args.fake else None
    from app.chains.qa_chain import format_sources

    rows = []
    for i, c in enumerate(data.cases[: args.limit], start=1):
        try:
            r = await run_qa(c.question, EVAL_USER, [c.doc_id], {}, qa, retriever,
                             run_config={"run_name": "eval_qa", "tags": ["eval", args.dataset]})
        except Exception as exc:  # one failure must not kill a 200-question run
            rows.append({"question": c.question, "answerable": c.answerable, "error": str(exc)[:200]})
            continue
        cits = r.citations
        row = {
            "question": c.question, "answerable": c.answerable, "found": r.found,
            "model_said_found": r.model_said_found, "answer": r.answer,
            "citations": len(cits), "verified": sum(x.verified for x in cits),
            "verified_on_gold": sum(x.verified and x.clause.section_id in c.relevant for x in cits),
            "retrieved_gold": any(s.clause.section_id in c.relevant for s in r.sources),
        }
        if judge and r.found:
            verdict: Faithfulness = await judge.ainvoke(
                {"sources": format_sources(r.sources), "question": c.question, "answer": r.answer})
            row["faithful"] = verdict.faithful
            row["judge_reason"] = verdict.reason
        rows.append(row)
        print(f"[{i}/{min(len(data.cases), args.limit)}] found={r.found} gold={c.answerable}  {c.question[:60]}")

    ok = [r for r in rows if "error" not in r]
    ans = [r for r in ok if r["answerable"]]
    unans = [r for r in ok if not r["answerable"]]
    n_cit = sum(r["citations"] for r in ok)
    n_ver = sum(r["verified"] for r in ok)
    judged = [r for r in ok if "faithful" in r]

    def pct(a, b):
        return f"{100 * a / b:.1f}%" if b else "n/a"

    summary = {
        "questions": len(rows), "errors": len(rows) - len(ok),
        "found accuracy": pct(sum(r["found"] == r["answerable"] for r in ok), len(ok)),
        "answerable answered": pct(sum(r["found"] for r in ans), len(ans)),
        "unanswerable refused": pct(sum(not r["found"] for r in unans), len(unans)),
        "false-answer rate": pct(sum(r["found"] for r in unans), len(unans)),
        "retrieval hit (answerable)": pct(sum(r["retrieved_gold"] for r in ans), len(ans)),
        "verified-quote rate": pct(n_ver, n_cit),
        "citation precision (verified on gold)": pct(sum(r["verified_on_gold"] for r in ans), sum(r["verified"] for r in ans)),
        "downgraded to 'couldn't verify'": pct(sum(r["model_said_found"] and not r["found"] for r in ok), len(ok)),
        "faithfulness (judge)": pct(sum(r["faithful"] for r in judged), len(judged)) if judged else "not run",
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"qa_{args.dataset}{'_fake' if args.fake else ''}"
    fields = sorted({k for r in rows for k in r}, key=lambda k: list(rows[0]).index(k) if k in rows[0] else 99)
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    md = "\n".join(f"| {k} | {v} |" for k, v in summary.items())
    Path(f"{stem}.md").write_text(
        f"# Q&A evaluation: {args.dataset}{' (FAKE model)' if args.fake else ''}\n\n| metric | value |\n|---|---|\n{md}\n",
        encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSaved {stem}.md and per-question rows in {stem}.csv (read the failures!)")


def main() -> None:
    p = base_args(__doc__.splitlines()[0])
    p.add_argument("--judge", action="store_true", help="Also score faithfulness with an LLM judge")
    p.add_argument("--limit", type=int, default=200, help="Max questions (each costs a model call)")
    asyncio.run(evaluate(p.parse_args()))


if __name__ == "__main__":
    main()
