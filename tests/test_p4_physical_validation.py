"""
Unit & physical-integration tests for Mem4ristor P4 validation (STNO B6, RC baselines,
and real 2N2222 transistor-level NGSpice 46 simulations).

Covers:
  1. Zero-gain V7 bandpass co-movement breaking the STNO B6 factor-41 barrier.
  2. Non-stationary STNO cycle: V7 drops u when oscillators unlock, while V6_CALIB inverts.
  3. Fair train/test selection of passive LEAKY RC filter on pure noise (~0.50, zero leakage).
  4. Real 6-BJT 2N2222 four-quadrant Gilbert cell in NGSpice 46 matching tanh(pi*(0.5-u))*dV.
  5. Short transient of 16-node 32-BJT 2N2222 + passive RC bandpass dynamic-u network in NGSpice 46.
"""
from __future__ import annotations

from pathlib import Path
import subprocess
import sys

import networkx as nx
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "experiments"
SRC = ROOT / "src"
for p in (str(SRC), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mem4ristor.graph_utils import make_ba
import p32_v7_stno_b6_and_rc as p32
import p33_spice_gilbert_v7 as p33


def test_stno_v7_comove_zero_gain_breaks_b6_barrier() -> None:
    """With zero sensor gain amplification, V7_RF activates u and reduces R vs FROZEN_LOW."""
    adj = make_ba(40, 3, seed=42)
    W_mean = adj / np.maximum(adj.sum(axis=1), 1.0)[:, None]
    r_fl = p32._run_stno_arm(W_mean, "FROZEN_LOW", seed=42, n_nonlin=3.0)["phases"]["STAT"]
    r_v6 = p32._run_stno_arm(W_mean, "V6_RAW", seed=42, n_nonlin=3.0)["phases"]["STAT"]
    r_v7 = p32._run_stno_arm(W_mean, "V7_RF", seed=42, n_nonlin=3.0)["phases"]["STAT"]

    assert r_v6["u_mean"] < 0.12, f"Expected V6_RAW pinned low near 0.06, got {r_v6['u_mean']:.4f}"
    assert r_v7["u_mean"] > 0.30, f"Expected V7_RF zero-gain ignition, got {r_v7['u_mean']:.4f}"
    assert r_fl["R_mean"] - r_v7["R_mean"] > 0.10, (
        f"Expected V7_RF desynchronization vs FROZEN_LOW: fl={r_fl['R_mean']:.3f}, v7={r_v7['R_mean']:.3f}"
    )


def test_stno_nonstationary_v7_vs_v6_sign_inversion() -> None:
    """
    On K = 0.45 -> 0.05 -> 0.45 (BA m=3, N_nonlin=3), V6_CALIB stays locked at u~0.10 in P1,
    jumps upward on unlock in P2, and locks out irreversibly at u~1.00 in P3.
    V7_RF regulates inside the interior band across P1 and P3 without V6's u=1.0 lockout.
    """
    adj = make_ba(40, 3, seed=42)
    W_mean = adj / np.maximum(adj.sum(axis=1), 1.0)[:, None]
    sched = [
        ("P1_LOCK", 0.45, 0.08, 0, 6000),
        ("P2_FREE", 0.05, 0.08, 6000, 12000),
        ("P3_RELOCK", 0.45, 0.08, 12000, 18000),
    ]
    p_v7 = p32._run_stno_arm(W_mean, "V7_RF", seed=42, n_nonlin=3.0, phase_schedule=sched)["phases"]
    p_v6 = p32._run_stno_arm(W_mean, "V6_CALIB", seed=42, n_nonlin=3.0, phase_schedule=sched)["phases"]

    assert p_v6["P1_LOCK"]["R_mean"] > 0.70 and p_v6["P1_LOCK"]["u_mean"] < 0.25
    assert p_v6["P2_FREE"]["u_mean"] > p_v6["P1_LOCK"]["u_mean"] + 0.30
    assert p_v6["P3_RELOCK"]["u_mean"] > 0.95 and p_v6["P3_RELOCK"]["u_mid_frac"] < 0.05

    assert p_v7["P1_LOCK"]["R_mean"] < 0.50
    assert 0.25 < p_v7["P3_RELOCK"]["u_mean"] < 0.75
    assert p_v7["P1_LOCK"]["u_mid_frac"] > 0.10 and p_v7["P3_RELOCK"]["u_mid_frac"] > 0.10


def test_rc_leaky_pure_noise_control_unbiased() -> None:
    """Train/test hyperparameter selection of passive LEAKY RC on pure noise yields ~0.50 accuracy."""
    rng = np.random.RandomState(1234)
    n = 100
    ys = [0.05 * rng.randn(500) for _ in range(n)]
    ds = [1 if rng.rand() < 0.5 else -1 for _ in range(n)]
    grid = [(a, thr, W) for a in (0.005, 0.02, 0.05) for thr in (0.0, 0.02) for W in (50, 200)]

    best = max(
        grid,
        key=lambda p: np.mean([int(p32._run_leaky_rc(ys[i], *p)[0] == ds[i]) for i in range(50)]),
    )
    test_acc = float(
        np.mean([int(p32._run_leaky_rc(ys[i], *best)[0] == ds[i]) for i in range(50, 100)])
    )
    assert 0.30 <= test_acc <= 0.70, f"Suspected oracle leakage on pure noise: acc={test_acc:.3f}"


@pytest.mark.skipif(not p33.NGSPICE.exists(), reason="ngspice executable not installed")
def test_spice_gilbert_cell_matches_tanh_kernel() -> None:
    """Real 6-BJT 2N2222 Gilbert cell in NGSpice 46 matches tanh(pi*(0.5-u))*dV with R^2 >= 0.99."""
    p33.RESULTS.mkdir(parents=True, exist_ok=True)
    dat_path = p33.RESULTS / "test_p4_gilbert.dat"
    cir_text = p33.build_gilbert_netlist(dat_path, temp_c=27.0, dv_vals=[-1.0, 1.0]).read_text(encoding="utf-8")
    test_cir = p33.RESULTS / "test_p4_gilbert.cir"
    test_cir.write_text(cir_text, encoding="utf-8")

    p33._run_ngspice(test_cir)
    rows = p33._parse_gilbert_wrdata(dat_path)
    v_u = np.array([r["V_u"] for r in rows])
    v_dv = np.array([r["V_dv"] for r in rows])
    v_out = np.array([r["V_out_diff"] for r in rows])

    ideal = np.tanh(np.pi * (0.5 - v_u)) * v_dv
    gain = float(np.dot(ideal, v_out) / np.dot(ideal, ideal))
    pred = gain * ideal
    r2 = 1.0 - float(np.sum((v_out - pred) ** 2) / np.sum((v_out - np.mean(v_out)) ** 2))
    assert r2 >= 0.99, f"Expected Gilbert R^2 >= 0.99, got {r2:.5f}"

    pos_low_u = [r["V_out_diff"] for r in rows if abs(r["V_dv"] - 1.0) < 1e-3 and abs(r["V_u"] - 0.05) < 1e-3][0]
    pos_high_u = [r["V_out_diff"] for r in rows if abs(r["V_dv"] - 1.0) < 1e-3 and abs(r["V_u"] - 0.95) < 1e-3][0]
    assert pos_low_u > 0.0 and pos_high_u < 0.0


@pytest.mark.skipif(not p33.NGSPICE.exists(), reason="ngspice executable not installed")
def test_spice_16node_dynamic_u_netlist_runs() -> None:
    """Short transient of 16-node 32-BJT 2N2222 + passive RC bandpass dynamic-u network exits 0 and drives V(u) > 0.05."""
    p33.RESULTS.mkdir(parents=True, exist_ok=True)
    adj = nx.to_numpy_array(nx.barabasi_albert_graph(p33.N_NODES, p33.M_BA, seed=42), dtype=float)
    hr_mask = np.zeros(p33.N_NODES, dtype=bool)
    hr_mask[:3] = True
    t_knots, noise_knots = p33._make_pwl_noise_knots(42)

    orig_cir = p33.build_network_16node_netlist(
        adj, hr_mask, t_knots, noise_knots, "SPICE_DYNAMIC_V7", t_end=25.0
    )
    txt = orig_cir.read_text(encoding="utf-8")
    test_u_dat = (p33.RESULTS / "test_p4_16node_u.dat").as_posix()
    test_v_dat = (p33.RESULTS / "test_p4_16node_v.dat").as_posix()
    txt = txt.replace(
        (p33.RESULTS / "p33_16node_spice_dynamic_v7_v.dat").as_posix(), test_v_dat
    ).replace(
        (p33.RESULTS / "p33_16node_spice_dynamic_v7_u.dat").as_posix(), test_u_dat
    )
    test_cir = p33.RESULTS / "test_p4_16node_dyn.cir"
    test_cir.write_text(txt, encoding="utf-8")

    p33._run_ngspice(test_cir)
    _, V = p33._parse_wrdata(Path(test_v_dat), p33.N_NODES)
    _, U = p33._parse_wrdata(Path(test_u_dat), p33.N_NODES)
    assert np.all(np.isfinite(V))
    assert np.all(np.isfinite(U))
    assert float(U[-1].mean()) > 0.15, f"Expected dynamic V(u) activation > 0.15, got {U[-1].mean():.4f}"
