"""
Fast verification & regression tests for Mem4ristor P5 (Column-B applications & arXiv paper):

Covers:
  1. Synthetic cSBM generator homophily control and split disjointness (p34).
  2. Mem4GNN_Signed self-adapting doubt u from repulsion (low h) to attraction (high h)
     while outperforming GCN_Res under strong heterophily (p34).
  3. V7_Homeo_Debate preserving minority truth under stubborn sycophancy traps while
     honestly documenting the majority-correct unweighted mean baseline (p35).
  4. Presence and strict 12--15 page budget of the concise arXiv manuscript PDF.
"""
from __future__ import annotations

from pathlib import Path
import re
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
if str(EXP) not in sys.path:
    sys.path.insert(0, str(EXP))

import p34_v7_heterophilic_gnn as p34
import p35_v7_anti_sycophancy_debate as p35


def test_csbm_generator_homophily_and_balance() -> None:
    """cSBM generator realizes low/high edge homophily with disjoint train/val/test masks."""
    d_low = p34.generate_csbm(n=200, c=4, h=0.10, seed=7)
    d_high = p34.generate_csbm(n=200, c=4, h=0.90, seed=7)

    assert 0.0 <= float(d_low["realized_h"]) <= 0.20
    assert 0.80 <= float(d_high["realized_h"]) <= 1.00

    tr = d_low["train_mask"].numpy()
    va = d_low["val_mask"].numpy()
    te = d_low["test_mask"].numpy()
    assert not np.any(tr & va)
    assert not np.any(tr & te)
    assert not np.any(va & te)
    assert int(tr.sum()) > 0 and int(va.sum()) > 0 and int(te.sum()) > 0
    assert int((tr | va | te).sum()) == 200


def test_mem4gnn_signed_adapts_polarity_and_beats_gcn_on_heterophily() -> None:
    """Zero-parameter centered-cosine Mem4GNN_Signed shifts mean_u across h and beats GCN_Res at h=0.05."""
    accs_gcn, accs_signed, us_low, us_high = [], [], [], []
    for seed in (0, 1, 2):
        d_het = p34.generate_csbm(n=280, c=4, h=0.05, seed=seed)
        r_gcn = p34.train_and_eval_one(d_het, "GCN_Res", num_layers=4, seed=seed, epochs=80)
        r_m4 = p34.train_and_eval_one(d_het, "Mem4GNN_Signed", num_layers=4, seed=seed, epochs=80)
        accs_gcn.append(r_gcn["test_acc"])
        accs_signed.append(r_m4["test_acc"])
        us_low.append(r_m4["mean_u"])

        d_hom = p34.generate_csbm(n=280, c=4, h=0.90, seed=seed)
        r_hom = p34.train_and_eval_one(d_hom, "Mem4GNN_Signed", num_layers=4, seed=seed, epochs=80)
        us_high.append(r_hom["mean_u"])

    assert float(np.mean(us_low)) > 0.60, f"Expected repulsive doubt at h=0.05, got {np.mean(us_low):.3f}"
    assert float(np.mean(us_high)) < 0.25, f"Expected attractive doubt at h=0.90, got {np.mean(us_high):.3f}"
    assert float(np.mean(us_low)) - float(np.mean(us_high)) > 0.45
    assert float(np.mean(accs_signed)) - float(np.mean(accs_gcn)) > 0.12, (
        f"Expected Mem4GNN_Signed ({np.mean(accs_signed):.3f}) to outperform "
        f"GCN_Res ({np.mean(accs_gcn):.3f}) on heterophilic cSBM"
    )


def test_v7_debate_preserves_minority_truth_and_nontrap_consensus() -> None:
    """V7_Homeo_Debate preserves minority truth under traps and keeps diversity in controls."""
    surv_std, surv_v7, peak_std, peak_v7 = [], [], [], []
    for seed in range(5):
        prob = p35._init_scenario("sycophancy_trap", trap_frac=0.75, seed=seed)
        r_std = p35.simulate_debate(prob, "Standard_Debate", seed=seed)
        r_v7 = p35.simulate_debate(prob, "V7_Homeo_Debate", seed=seed)
        surv_std.append(r_std["truth_survival_rate"])
        surv_v7.append(r_v7["truth_survival_rate"])
        peak_std.append(r_std["peak_truth_cos"])
        peak_v7.append(r_v7["peak_truth_cos"])

    assert float(np.mean(surv_std)) <= 0.40
    assert float(np.mean(surv_v7)) >= 0.80
    assert float(np.mean(peak_v7)) > float(np.mean(peak_std)) + 0.35

    ctrl_acc_std, ctrl_div_std, ctrl_div_v7 = [], [], []
    for seed in range(3):
        prob_c = p35._init_scenario("majority_correct", trap_frac=0.70, seed=seed)
        r_cs = p35.simulate_debate(prob_c, "Standard_Debate", seed=seed)
        r_cv7 = p35.simulate_debate(prob_c, "V7_Homeo_Debate", seed=seed)
        ctrl_acc_std.append(r_cs["consensus_correct"])
        ctrl_div_std.append(r_cs["diversity"])
        ctrl_div_v7.append(r_cv7["diversity"])

    assert float(np.mean(ctrl_acc_std)) >= 0.99
    assert float(np.mean(ctrl_div_v7)) > float(np.mean(ctrl_div_std)) + 0.30


def test_arxiv_concise_pdf_exists_and_page_budget() -> None:
    """Concise arXiv submission LaTeX and PDF must exist and stay within 12--15 pages."""
    tex_path = ROOT / "docs" / "papers" / "arxiv_submission" / "mem4ristor_arxiv.tex"
    pdf_path = ROOT / "docs" / "papers" / "arxiv_submission" / "mem4ristor_arxiv.pdf"
    assert tex_path.is_file(), f"Missing {tex_path}"
    assert pdf_path.is_file(), f"Missing compiled PDF {pdf_path}"
    data = pdf_path.read_bytes()
    assert len(data) > 50_000, f"PDF suspiciously small: {len(data)} bytes"

    # Leaf Page objects (/Type /Page not followed by 's') give exact page count in uncompressed PDF dicts,
    # while root /Pages /Count provides compressed/xref fallback.
    counts = [int(m) for m in re.findall(rb"/Type\s*/Pages\b[^>]*?/Count\s+(\d+)", data)]
    leaf_pages = len(re.findall(rb"/Type\s*/Page(?!s)\b", data))
    page_count = max(counts) if counts else leaf_pages
    assert 12 <= page_count <= 15, f"Expected concise 12--15 page arXiv PDF, got {page_count} pages"
