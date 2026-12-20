# Evaluation (Phase 7)

"It looks right on my test PDF" is not evidence. These scripts give numbers
you can compare before and after every change (a new prompt, a different
embedding model, reranker on/off).

Run everything from the project root, with the venv active.

| Script | Measures | Costs model calls? |
|---|---|---|
| `python -m eval.run_retrieval_eval` | precision@k, recall@k, hit rate, MRR, NDCG for dense / BM25 / hybrid / hybrid+rerank | No (embeddings only) |
| `python -m eval.run_qa_eval` | found accuracy, false-answer rate, verified-quote rate, citation precision; `--judge` adds LLM-judged faithfulness | Yes, 1 per question (2 with `--judge`) |
| `python -m eval.run_risk_eval` | precision / recall / F1 per risk category | Yes, 1 per clause |

Add `--fake` to any script to check that it runs, without models or API calls
(the numbers are meaningless then). Results are written to `eval/results/`.

## Datasets

- `--dataset sample` (default): `eval/sample/`, one hand-labelled contract
  with 13 questions, including 2 that the contract does NOT answer.
  Open `questions.json`: this is what a golden dataset looks like.
- `--dataset cuad --cuad eval/data/CUAD_v1.json`: CUAD, about 510 real
  contracts labelled by lawyers across 41 clause types.
  1. Download `data.zip` from https://github.com/TheAtticusProject/cuad
     (or the Zenodo record linked there) and unzip `CUAD_v1.json` into
     `eval/data/` (git-ignored).
  2. Check the licence on the dataset page before reusing it (CC BY 4.0 at
     the time of writing).
  3. Start small: `--max-contracts 5`. CUAD contracts are long.

`eval/cuad.py` rewrites CUAD's "Highlight the parts related to X" prompts into
questions a user would ask (`CATEGORY_QUESTIONS`), and maps 7 CUAD categories
to this app's risk categories (`RISK_MAP`).

## Suggested experiments

1. Retrieval: is hybrid better than dense on your data? Does the reranker
   earn its latency? (`ms/query` column)
2. Set `RERANK_MIN_SCORE`: look at reranker scores of gold vs non-gold hits in
   the Q&A CSV, pick a threshold, re-run, watch the false-answer rate.
3. Prompts: copy `app/prompts/qa_v2.md` to `qa_v3.md`, change it, point
   `QA_PROMPT_VERSION` at it, re-run `run_qa_eval`, compare.
4. Models: change `PRIMARY_MODEL` in `.env` and compare the same numbers.

## Tracing

Set `LANGSMITH_TRACING=true` and `LANGSMITH_API_KEY` in `.env` to see every
chain call (prompt, output, latency) at https://smith.langchain.com. Eval runs
are tagged `eval`, API runs by task (`ask`, `risks`, `simplify`...).
