"""Risk-detection evaluation against labelled categories (Phase 7).

    python -m eval.run_risk_eval                       # sample set
    python -m eval.run_risk_eval --dataset cuad --cuad data/CUAD_v1.json --max-contracts 5

The risk chain runs on every clause of every contract (that's many model calls
on CUAD: start with --max-contracts 2-5). For each risk category we compare:
  gold      = sections that the labels say contain that risk
  predicted = sections where the model reported a finding of that category
and report precision / recall / F1 per category.

Reading the numbers: low precision = false alarms (users stop trusting the
red flags); low recall = missed risks (the dangerous failure for this app).
"""
import asyncio
from collections import defaultdict
from pathlib import Path

from app.config import get_settings
from eval.common import RESULTS_DIR, base_args
from eval.dataset import load
from eval.metrics import prf


async def evaluate(args) -> None:
    data = load(args.dataset, args.cuad, args.max_contracts)
    if args.fake:
        from eval.fakes import fake_chains
        chain = fake_chains()["risk"]
    else:
        from app.chains.risk_chain import build_risk_chain
        chain = build_risk_chain()

    gold: dict[str, set[str]] = defaultdict(set)
    for c in data.cases:
        if c.risk_category:
            gold[c.risk_category] |= c.relevant
    categories = sorted(gold)

    clauses = [cl for d in data.documents for cl in d.clauses]
    print(f"Running the risk chain on {len(clauses)} clauses...")
    reports = await chain.abatch([{"clause": cl.text_for_model()} for cl in clauses],
                                 config={"max_concurrency": get_settings().max_concurrency,
                                         "run_name": "eval_risk", "tags": ["eval"]},
                                 return_exceptions=True)
    predicted: dict[str, set[str]] = defaultdict(set)
    errors = 0
    for cl, rep in zip(clauses, reports):
        if isinstance(rep, Exception):
            errors += 1
            continue
        for f in rep.findings:
            predicted[f.category].add(cl.section_id)

    lines = ["| category | gold | predicted | precision | recall | F1 |", "|---|---|---|---|---|---|"]
    for cat in categories:
        tp = len(gold[cat] & predicted[cat])
        p, r, f1 = prf(tp, len(predicted[cat] - gold[cat]), len(gold[cat] - predicted[cat]))
        lines.append(f"| {cat} | {len(gold[cat])} | {len(predicted[cat])} | {p:.2f} | {r:.2f} | {f1:.2f} |")
    other = sorted(set(predicted) - set(categories))
    note = (f"\nAlso predicted (no labels to score against): {', '.join(other)}\n" if other else "")
    table = "\n".join(lines)
    RESULTS_DIR.mkdir(exist_ok=True)
    out = RESULTS_DIR / f"risk_{args.dataset}{'_fake' if args.fake else ''}.md"
    Path(out).write_text(f"# Risk evaluation: {args.dataset}\n\n{len(clauses)} clauses, {errors} errors\n\n"
                         f"{table}\n{note}", encoding="utf-8")
    print(table + note)
    print(f"Saved {out}")


def main() -> None:
    asyncio.run(evaluate(base_args(__doc__.splitlines()[0]).parse_args()))


if __name__ == "__main__":
    main()
