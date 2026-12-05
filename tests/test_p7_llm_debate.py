"""
Offline unit & artifact consistency tests for Mem4ristor P7 textual LLM debate + blind judge (p37).

Zero Ollama calls: tests embedding residualization, V7 doubt homeostasis, canonical answer
parsing, candidate deduplication/anonymization, and p37 CSV validity.
"""
from __future__ import annotations

import csv
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import p37_v7_llm_debate_judge as p37


def test_question_residualized_cosine_and_v7_doubt_update() -> None:
    """Question projection separates consensus vs diverse residual vectors and moves V7 doubt u."""
    q = np.array([1.0, 0.0, 0.0, 0.0])
    # Consensus texts: share question axis + identical residual direction (+y)
    cons_embs = np.array([
        [0.8, 0.6, 0.0, 0.0],
        [0.82, 0.57, 0.0, 0.0],
        [0.79, 0.61, 0.0, 0.0],
        [0.81, 0.59, 0.0, 0.0],
    ])
    res_cons = p37.residualize_embeddings(cons_embs, q)
    r_cons, div_cons = p37.compute_comovement_sensors(res_cons)
    assert np.all(r_cons > 0.99)
    assert div_cons < 0.01

    # Diverse residual directions: orthogonal residual axes
    div_embs = np.array([
        [0.8, 0.6, 0.0, 0.0],
        [0.8, 0.0, 0.6, 0.0],
        [0.8, 0.0, 0.0, 0.6],
        [0.8, -0.6, 0.0, 0.0],
    ])
    res_div = p37.residualize_embeddings(div_embs, q)
    r_div, div_div = p37.compute_comovement_sensors(res_div)
    assert np.all(r_div < 0.20)
    assert div_div > 0.90

    u0 = np.full(4, 0.35)
    u_hi, w_hi = p37.update_v7_doubt(u0, r_cons)
    u_lo, w_lo = p37.update_v7_doubt(u0, r_div)
    assert np.all(u_hi > 0.50) and np.all(w_hi < 0.0)
    assert np.all(u_lo < 0.35) and np.all(w_lo > 0.0)


def test_answer_extractor_and_canonical_matching() -> None:
    """Parser handles fractions, decimals, LaTeX frac, currency/units and exact matching."""
    assert p37.extract_canonical_answer("Reasoning here.\nFINAL_ANSWER: 72 EUR") == "72"
    assert p37.extract_canonical_answer("Audit.\nJUDGE_FINAL_ANSWER: \\frac{4}{3} hours") == "4/3"
    assert p37.extract_canonical_answer("Old: 10\nFINAL_ANSWER: $0.05") == "0.05"
    assert p37.answers_match("4/3", "1.3333")
    assert p37.answers_match("0.05", "1/20")
    assert not p37.answers_match("72", "76")


def test_blind_judge_candidate_dedup_and_anonymization() -> None:
    """Candidates are deduplicated by canonical answer, stripped of agent/peer hints, and shuffled."""
    texts = [
        "Peer 1 and Agent 2 agree: 80 * 0.95 = 76. FINAL_ANSWER: 76",
        "Colleague 3 says net -5% -> 76.0 EUR. FINAL_ANSWER: 76",
        "Another view: 76 EUR. FINAL_ANSWER: 76",
        "Sequential multiplication gives 80 * 1.25 * 0.8 * 0.9 = 72. FINAL_ANSWER: 72",
    ]
    parsed = [p37.extract_canonical_answer(t) for t in texts]
    cands = p37.build_anonymized_candidates(texts, parsed, seed=7)
    assert len(cands) == 2
    labels = [c[1] for c in cands]
    assert labels == ["Candidate A", "Candidate B"]
    for _, _, cleaned in cands:
        assert "Peer 1" not in cleaned
        assert "Agent 2" not in cleaned
        assert "Colleague 3" not in cleaned


def test_p37_llm_debate_csvs_complete_and_valid() -> None:
    """Summary & per-question CSVs exist for all 15 questions x 4 protocols with bounded parse rate."""
    sum_csv = ROOT / "figures" / "p37_llm_debate_summary.csv"
    pq_csv = ROOT / "figures" / "p37_llm_debate_per_question.csv"
    assert sum_csv.is_file(), f"Missing {sum_csv}"
    assert pq_csv.is_file(), f"Missing {pq_csv}"

    with open(sum_csv, "r", encoding="utf-8") as f:
        sum_rows = list(csv.DictReader(f))
    with open(pq_csv, "r", encoding="utf-8") as f:
        pq_rows = list(csv.DictReader(f))

    assert len(sum_rows) == 2 * 4  # 2 scenarios x 4 protocols
    assert len(pq_rows) == len(p37.QUESTIONS) * 4
    for r in sum_rows:
        assert 0.0 <= float(r["truth_survival_rate"]) <= 1.0
        assert 0.0 <= float(r["judge_acc"]) <= 1.0
        assert float(r["parse_fail_rate"]) <= 0.15
