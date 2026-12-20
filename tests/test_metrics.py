"""Phase 7: the evaluation metrics and dataset loaders.

Metrics are checked against values worked out by hand, because a wrong metric
silently makes every comparison wrong.
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest

from eval.cuad import load_cuad, span_in_clause
from eval.dataset import load_cuad_set, load_sample
from eval.metrics import hit_rate_at_k, ndcg_at_k, precision_at_k, prf, recall_at_k, reciprocal_rank

RANKED = ["a", "b", "c", "d", "e"]


def test_precision_recall_hit():
    assert precision_at_k(RANKED, {"b", "z"}, 5) == 0.2
    assert recall_at_k(RANKED, {"b", "z"}, 5) == 0.5
    assert hit_rate_at_k(RANKED, {"b"}, 1) == 0.0
    assert hit_rate_at_k(RANKED, {"b"}, 2) == 1.0


def test_reciprocal_rank():
    assert reciprocal_rank(RANKED, {"c"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(RANKED, {"z"}) == 0.0


def test_ndcg():
    assert ndcg_at_k(RANKED, {"a"}, 5) == 1.0                      # best possible
    assert ndcg_at_k(RANKED, {"c"}, 5) == pytest.approx(1 / math.log2(4))  # rank 3 -> 0.5
    assert ndcg_at_k(RANKED, {"z"}, 5) == 0.0


def test_prf():
    assert prf(2, 2, 0) == (0.5, 1.0, pytest.approx(2 / 3))
    assert prf(0, 0, 0) == (0.0, 0.0, 0.0)


def test_sample_set_labels_point_at_real_sections():
    data = load_sample()
    sections = {c.section_id for c in data.documents[0].clauses}
    for case in data.cases:
        assert case.relevant <= sections
        assert case.answerable == bool(case.relevant)


def test_cuad_loader(tmp_path):
    text = "1. Governing Law\nThis Agreement is governed by the laws of the State of New York.\n\n" \
           "2. Term\nThe term is two years from the Effective Date."
    data = {"data": [{"title": "Test", "paragraphs": [{"context": text, "qas": [
        {"question": 'Highlight the parts (if any) of this contract related to "Governing Law" that should be reviewed',
         "answers": [{"text": "governed by the laws of the State of New York", "answer_start": 0}]},
        {"question": 'Highlight the parts (if any) of this contract related to "Non-Compete" that should be reviewed',
         "answers": []},
    ]}]}]}
    path = tmp_path / "cuad.json"
    path.write_text(json.dumps(data))
    c = load_cuad(path)[0]
    assert c.spans["Governing Law"] and c.spans["Non-Compete"] == []
    assert span_in_clause("governed by  the LAWS", "This Agreement is governed by the laws of")

    s = load_cuad_set(str(path))
    law = next(x for x in s.cases if "law" in x.question.lower())
    assert law.answerable and len(law.relevant) == 1
    nc = next(x for x in s.cases if "non-compete" in x.question.lower())
    assert not nc.answerable and not nc.relevant


@pytest.mark.parametrize("script", ["run_retrieval_eval", "run_qa_eval", "run_risk_eval"])
def test_eval_scripts_run_with_fakes(script, tmp_path):
    """Smoke test: the scripts run end to end (fake models, no network)."""
    root = Path(__file__).resolve().parents[1]
    env = {"SQLITE_PATH": ":memory:", "QDRANT_PATH": ":memory:", "HUGGINGFACEHUB_API_TOKEN": "x",
           "LANGSMITH_TRACING": "false", "PATH": "", "SYSTEMROOT": __import__("os").environ.get("SYSTEMROOT", "")}
    out = subprocess.run([sys.executable, "-m", f"eval.{script}", "--fake"], cwd=root, env=env,
                         capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "Saved" in out.stdout
