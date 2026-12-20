"""Compare retrieval set-ups on a labelled dataset (Phase 7, Days 24-26).

    python -m eval.run_retrieval_eval                      # sample set, real models
    python -m eval.run_retrieval_eval --dataset cuad --cuad data/CUAD_v1.json
    python -m eval.run_retrieval_eval --fake               # smoke test

For every answerable question, each configuration returns a ranked list of
sections; we score it against the gold sections. Output: a table in the
terminal plus eval/results/retrieval_<dataset>.md and .csv.

WHY compare configurations: "hybrid + rerank is better" is a claim. This
script turns it into a number on YOUR data, and tells you whether the extra
latency of the reranker buys anything.
"""
import csv
import time

from eval.common import EVAL_USER, RESULTS_DIR, base_args, build_index, retriever_for
from eval.dataset import load
from eval.metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank

CONFIGS = {
    "dense":         {"retrieval_mode": "dense",  "rerank_enabled": False},
    "sparse (BM25)": {"retrieval_mode": "sparse", "rerank_enabled": False},
    "hybrid (RRF)":  {"retrieval_mode": "hybrid", "rerank_enabled": False},
    "hybrid+rerank": {"retrieval_mode": "hybrid", "rerank_enabled": True},
}


def ranked_sections(retriever, question: str, doc_id: str) -> list[str]:
    """Section ids in rank order, duplicates removed (parts of one clause count once)."""
    seen, out = set(), []
    for s in retriever.retrieve(question, EVAL_USER, [doc_id]):
        sid = s.clause.section_id or s.clause.clause_id
        if sid not in seen:
            seen.add(sid)
            out.append(sid)
    return out


def main() -> None:
    p = base_args(__doc__.splitlines()[0])
    p.add_argument("--k", type=int, default=5)
    args = p.parse_args()

    data = load(args.dataset, args.cuad, args.max_contracts)
    cases = [c for c in data.cases if c.answerable]
    print(f"{len(data.documents)} contracts, {len(cases)} answerable questions")
    store, reranker, settings = build_index(data.documents, args.fake)
    k = args.k

    rows = []
    for name, overrides in CONFIGS.items():
        # top_n = k and no expansion: we score exactly what the ranker returns.
        r = retriever_for(store, reranker, settings, retrieval_top_n=k, expand_split_clauses=False,
                          rerank_min_score=None, **overrides)
        totals = {"P": 0.0, "R": 0.0, "Hit": 0.0, "MRR": 0.0, "NDCG": 0.0}
        start = time.perf_counter()
        for c in cases:
            ranked = ranked_sections(r, c.question, c.doc_id)
            totals["P"] += precision_at_k(ranked, c.relevant, k)
            totals["R"] += recall_at_k(ranked, c.relevant, k)
            totals["Hit"] += hit_rate_at_k(ranked, c.relevant, k)
            totals["MRR"] += reciprocal_rank(ranked, c.relevant)
            totals["NDCG"] += ndcg_at_k(ranked, c.relevant, k)
        ms = (time.perf_counter() - start) * 1000 / max(len(cases), 1)
        n = max(len(cases), 1)
        rows.append({"config": name, **{f"{m}@{k}" if m != "MRR" else m: round(v / n, 3) for m, v in totals.items()},
                     "ms/query": round(ms, 1)})

    RESULTS_DIR.mkdir(exist_ok=True)
    stem = RESULTS_DIR / f"retrieval_{args.dataset}{'_fake' if args.fake else ''}"
    with open(f"{stem}.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    header = "| " + " | ".join(rows[0]) + " |"
    lines = [header, "|" + "---|" * len(rows[0])] + ["| " + " | ".join(str(v) for v in r.values()) + " |" for r in rows]
    table = "\n".join(lines)
    (stem.with_suffix(".md")).write_text(
        f"# Retrieval evaluation: {args.dataset}\n\n{len(cases)} questions, k={k}"
        f"{' (FAKE models: smoke test only)' if args.fake else ''}\n\n{table}\n", encoding="utf-8")
    print(table)
    print(f"\nSaved {stem}.md and .csv")


if __name__ == "__main__":
    main()
