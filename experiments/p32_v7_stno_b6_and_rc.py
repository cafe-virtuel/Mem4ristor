"""
P4-A Validation — V7 Homeostatic Co-Movement on STNO (B6) & Fair RC Baselines (p32).

Runs 4 benchmark suites and saves 4 CSVs + a 2x2 figure:
  1A. Stationary STNO B6 (Slavin-Tiberkevich complex auto-oscillators, N=100,
      BA_m3 & LATTICE_10x10, N_nonlin in {0, 3, 10}, 10 seeds): tests whether V7's
      scale-invariant bandpass co-movement breaks the factor-41 raw-sensor barrier
      with ZERO gain_u tuning (V7_RF, V7_POW vs V6_RAW, V6_CALIB, FROZEN_*).
  1B. Non-stationary STNO 3-phase cycle (BA_m3, N_nonlin=3.0, K=0.45 -> 0.05 -> 0.45):
      tests V7_RF bidirectional tracking vs V6_CALIB sign inversion on unlock.
  2A. Fair 1D deceptive-pulse face-off (train seeds 0..19, disjoint test seeds 20..39,
      pure-noise sanity check ~0.50): V6_DOUBT, V7_DOUBT_LV, V7_DOUBT_COMOVE vs
      LEAKY_RC_FLUX, LEAKY_RC_V7SIG, and FIXED_BUDGET.
  2B. Non-stationary network control (BA_m3, I=0.5 -> 0.0 -> 1.2): V7_HOMEO vs
      open-loop passive RC bandpass-amplitude controller RC_AMP_PASSIVE (k_rc=0.5..4.0).
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXP = ROOT / "experiments"
for p in (str(SRC), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mem4ristor.core import Mem4Network
from mem4ristor.graph_utils import make_ba, make_lattice_adj
from mem4ristor.metrics import calculate_continuous_entropy, calculate_pairwise_synchrony
from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network

FIG_DIR = ROOT / "figures"
SEEDS_10 = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]

# --- Exact STNO Slavin-Tiberkevich physics from b2_stno_amplitude_phase_poc.py ---
N_STNO = 100
DT_STNO = 0.005
WARMUP_STNO = 4000
STEPS_STNO = 8000
GAMMA_MINUS = 1.0
GAMMA_PLUS = 1.2
Q_STNO = 1.0
OMEGA0 = 1.0
SIGMA_OMEGA = 0.15
K_COUPLING = 0.3
SIGMA_NOISE_STNO = 0.02
EPSILON_U = 0.02
K_U = 1.0
SIGMA_BASELINE = 0.05
TAU_U = 10.0
ALPHA_SURPRISE = 2.0
SURPRISE_CAP = 5.0
SOCIAL_LEAKAGE = 0.01

G0_REF_BA_RAW = 0.0608
G0_REF_BA_CAL = 0.5034
G0_REF_LAT_RAW = 0.0607
G0_REF_LAT_CAL = 0.5252

# --- Exact B1d deceptive task constants from deceptive_task_poc.py & expB ---
SIDE_DEC = 10
N_DEC = 100
N_DISTRACT = 26
N_TRUE = 14
E_TRUE = 0.6
E_DISTRACT = 1.0
MAX_BUDGET_DEC = 2000
WARMUP_DEC = 30
T_PULSE_LEVELS = [350, 700]
SEEDS_TRAIN = list(range(20))
SEEDS_TEST = list(range(20, 40))
SIGMA_OBS_FLUX = 0.05


def _run_stno_arm(
    W_mean: np.ndarray,
    arm: str,
    seed: int,
    n_nonlin: float,
    phase_schedule: list[tuple[str, float, float, int, int]] | None = None,
) -> dict[str, object]:
    """Run Slavin-Tiberkevich STNO network for either stationary or 3-phase protocol."""
    rng = np.random.RandomState(seed)
    n = W_mean.shape[0]
    if phase_schedule is None:
        omega_base = rng.normal(0.0, 1.0, n)
        a = 0.05 * (rng.randn(n) + 1j * rng.randn(n))
        total_steps = WARMUP_STNO + STEPS_STNO
        schedule = [("STAT", K_COUPLING, SIGMA_OMEGA, 0, total_steps)]
    else:
        omega_base = rng.normal(0.0, 1.0, n)
        a = 0.05 * (rng.randn(n) + 1j * rng.randn(n))
        total_steps = phase_schedule[-1][4]
        schedule = phase_schedule

    u = np.full(n, 0.99 if arm == "FROZEN_HIGH" else SIGMA_BASELINE, dtype=float)

    # V7 bandpass co-movement filter with unmodified physical time constants
    v_fast = np.zeros(n, dtype=float)
    v_slow = np.zeros(n, dtype=float)
    ema_p = np.zeros(n, dtype=float)
    ema_x2 = np.zeros(n, dtype=float)
    ema_y2 = np.zeros(n, dtype=float)
    tau_fast, tau_slow = 0.5, 5.0
    beta_ema = DT_STNO / 2.5  # identical physical memory horizon (2.5 u.t.) to V7 (0.05/0.02)
    corr_eps = 1e-6
    k_homeo = 0.4
    r_target = 0.05

    per_phase: dict[str, dict[str, list[float]]] = {
        name: {"R": [], "p": [], "u": [], "u_mid": []} for name, *_ in schedule
    }
    trace = {"t": [], "u_mean": []} if phase_schedule is not None and seed == 42 else None

    sqrt_dt = math.sqrt(DT_STNO)
    gain_u = 10.0 if arm == "V6_CALIB" else 1.0

    for name, k_coup, sig_om, t_start, t_end in schedule:
        omega = OMEGA0 + sig_om * omega_base
        half = t_start + (t_end - t_start) // 2 if phase_schedule is not None else WARMUP_STNO
        for t in range(t_start, t_end):
            S = W_mean @ a - a
            sigma_social = np.abs(S)
            u_filter = np.tanh(math.pi * (0.5 - u)) + SOCIAL_LEAKAGE

            p = np.abs(a) ** 2
            growth = GAMMA_PLUS - GAMMA_MINUS * (1.0 + Q_STNO * p)
            domega = omega + n_nonlin * p
            eta = (
                rng.normal(0.0, SIGMA_NOISE_STNO, n) + 1j * rng.normal(0.0, SIGMA_NOISE_STNO, n)
            ) / sqrt_dt
            da = (growth + 1j * domega) * a + k_coup * u_filter * S + eta
            a_next = a + da * DT_STNO

            if arm in ("V6_RAW", "V6_CALIB"):
                sig_for_u = sigma_social * gain_u
                sig_safe = np.clip(sig_for_u, 0.0, 100.0)
                eps_ad = EPSILON_U * np.clip(1.0 + ALPHA_SURPRISE * sig_safe, 1.0, SURPRISE_CAP)
                du = eps_ad * (K_U * sig_for_u + SIGMA_BASELINE - u) / TAU_U
                u = np.clip(u + du * DT_STNO, 0.0, 1.0)
            elif arm in ("V7_RF", "V7_POW"):
                obs = np.real(a_next) if arm == "V7_RF" else (np.abs(a_next) ** 2)
                v_fast, v_slow, ema_p, ema_x2, ema_y2, local_r = HomeostaticMem4Network.comove_filter_step(
                    obs,
                    W_mean,
                    v_fast,
                    v_slow,
                    ema_p,
                    ema_x2,
                    ema_y2,
                    dt=DT_STNO,
                    tau_fast=tau_fast,
                    tau_slow=tau_slow,
                    beta_ema=beta_ema,
                    corr_eps=corr_eps,
                )
                u = np.clip(u + k_homeo * (local_r - r_target) * DT_STNO, 0.0, 1.0)

            a = a_next
            if t >= half:
                if phase_schedule is None or (t - half) % 10 == 0:
                    phi = np.angle(a)
                    per_phase[name]["R"].append(float(np.abs(np.mean(np.exp(1j * phi)))))
                    per_phase[name]["p"].append(float(p.mean()))
                    per_phase[name]["u"].append(float(u.mean()))
                    per_phase[name]["u_mid"].append(float(np.mean((u >= 0.2) & (u <= 0.8))))
            if trace is not None and t % 60 == 0:
                trace["t"].append(t * DT_STNO)
                trace["u_mean"].append(float(u.mean()))

    summary: dict[str, dict[str, float]] = {}
    for name, *_ in schedule:
        d = per_phase[name]
        summary[name] = {
            "R_mean": float(np.mean(d["R"])),
            "p_mean": float(np.mean(d["p"])),
            "u_mean": float(np.mean(d["u"])),
            "u_mid_frac": float(np.mean(d["u_mid"])),
        }
    return {"phases": summary, "trace": trace}


def _run_stno_batch(
    W_mean: np.ndarray,
    arm: str,
    seeds: list[int],
    n_nonlin: float,
    phase_schedule: list[tuple] | None = None,
) -> list[dict[str, dict[str, float]]]:
    """
    Vectorized multi-seed Slavin-Tiberkevich STNO runner over shape (len(seeds), N).
    Preserves bit-for-bit identical per-seed RNG draw ordering to _run_stno_arm / b2.
    """
    n = W_mean.shape[0]
    m_seeds = len(seeds)
    rngs = [np.random.RandomState(s) for s in seeds]
    omega_base = np.stack([r.normal(0.0, 1.0, n) for r in rngs], axis=0)
    a = np.stack([0.05 * (r.randn(n) + 1j * r.randn(n)) for r in rngs], axis=0)
    u = np.full((m_seeds, n), 0.99 if arm == "FROZEN_HIGH" else SIGMA_BASELINE, dtype=float)

    if phase_schedule is None:
        total_steps = WARMUP_STNO + STEPS_STNO
        schedule = [("STAT", K_COUPLING, SIGMA_OMEGA, GAMMA_PLUS, 0, total_steps)]
        is_stat = True
    else:
        schedule = [
            (s[0], s[1], s[2], s[3] if len(s) == 6 else GAMMA_PLUS, s[-2], s[-1])
            for s in phase_schedule
        ]
        is_stat = False

    v_fast = np.zeros((m_seeds, n), dtype=float)
    v_slow = np.zeros((m_seeds, n), dtype=float)
    ema_p = np.zeros((m_seeds, n), dtype=float)
    ema_x2 = np.zeros((m_seeds, n), dtype=float)
    ema_y2 = np.zeros((m_seeds, n), dtype=float)
    tau_fast, tau_slow = 0.5, 5.0
    beta_ema = DT_STNO / 2.5
    corr_eps = 1e-6
    k_homeo = 0.4
    r_target = 0.05

    W_T = W_mean.T
    sqrt_dt = math.sqrt(DT_STNO)
    gain_u = 10.0 if arm == "V6_CALIB" else 1.0

    per_phase: dict[str, dict[str, list[np.ndarray]]] = {
        s[0]: {"R": [], "p": [], "u": [], "u_mid": []} for s in schedule
    }

    chunk_size = 1000
    for name, k_coup, sig_om, gp, t_start, t_end in schedule:
        omega = OMEGA0 + sig_om * omega_base
        half = WARMUP_STNO if is_stat else (t_start + (t_end - t_start) // 2)
        for c_start in range(t_start, t_end, chunk_size):
            c_end = min(c_start + chunk_size, t_end)
            clen = c_end - c_start
            noise_re = np.empty((clen, m_seeds, n), dtype=float)
            noise_im = np.empty((clen, m_seeds, n), dtype=float)
            for s_idx, r in enumerate(rngs):
                # Alternating re, im per step preserves exact RNG draw sequence
                draws = r.normal(0.0, SIGMA_NOISE_STNO, size=(clen, 2, n))
                noise_re[:, s_idx, :] = draws[:, 0, :]
                noise_im[:, s_idx, :] = draws[:, 1, :]
            noise_chunk = (noise_re + 1j * noise_im) / sqrt_dt

            for local_t, t in enumerate(range(c_start, c_end)):
                S = a @ W_T - a
                sigma_social = np.abs(S)
                u_filter = np.tanh(math.pi * (0.5 - u)) + SOCIAL_LEAKAGE

                p = (a.real * a.real) + (a.imag * a.imag)
                growth = gp - GAMMA_MINUS * (1.0 + Q_STNO * p)
                domega = omega + n_nonlin * p
                da = (growth + 1j * domega) * a + k_coup * u_filter * S + noise_chunk[local_t]
                a_next = a + da * DT_STNO

                if arm in ("V6_RAW", "V6_CALIB"):
                    sig_for_u = sigma_social * gain_u
                    sig_safe = np.clip(sig_for_u, 0.0, 100.0)
                    eps_ad = EPSILON_U * np.clip(1.0 + ALPHA_SURPRISE * sig_safe, 1.0, SURPRISE_CAP)
                    du = eps_ad * (K_U * sig_for_u + SIGMA_BASELINE - u) / TAU_U
                    u = np.clip(u + du * DT_STNO, 0.0, 1.0)
                elif arm in ("V7_RF", "V7_POW"):
                    obs = a_next.real if arm == "V7_RF" else (a_next.real ** 2 + a_next.imag ** 2)
                    v_fast = v_fast + (obs - v_fast) * (DT_STNO / tau_fast)
                    v_slow = v_slow + (obs - v_slow) * (DT_STNO / tau_slow)
                    bp = v_fast - v_slow
                    bp_nb = bp @ W_T
                    ema_p = (1.0 - beta_ema) * ema_p + beta_ema * (bp * bp_nb)
                    ema_x2 = (1.0 - beta_ema) * ema_x2 + beta_ema * (bp ** 2)
                    ema_y2 = (1.0 - beta_ema) * ema_y2 + beta_ema * (bp_nb ** 2)
                    local_r = ema_p / (np.sqrt(ema_x2 * ema_y2) + corr_eps)
                    u = np.clip(u + k_homeo * (local_r - r_target) * DT_STNO, 0.0, 1.0)

                a = a_next
                if t >= half and (is_stat or (t - half) % 10 == 0):
                    phi = np.angle(a)
                    per_phase[name]["R"].append(np.abs(np.mean(np.exp(1j * phi), axis=1)))
                    per_phase[name]["p"].append(p.mean(axis=1))
                    per_phase[name]["u"].append(u.mean(axis=1))
                    per_phase[name]["u_mid"].append(np.mean((u >= 0.2) & (u <= 0.8), axis=1))

    out: list[dict[str, dict[str, float]]] = [{} for _ in range(m_seeds)]
    for name, *_ in schedule:
        R_mat = np.asarray(per_phase[name]["R"])
        p_mat = np.asarray(per_phase[name]["p"])
        u_mat = np.asarray(per_phase[name]["u"])
        m_mat = np.asarray(per_phase[name]["u_mid"])
        for s_idx in range(m_seeds):
            out[s_idx][name] = {
                "R_mean": float(R_mat[:, s_idx].mean()),
                "p_mean": float(p_mat[:, s_idx].mean()),
                "u_mean": float(u_mat[:, s_idx].mean()),
                "u_mid_frac": float(m_mat[:, s_idx].mean()),
            }
    return out


def run_part1a_stno_stationary() -> list[dict]:
    topologies = {
        "BA_m3": make_ba(N_STNO, 3, seed=42),
        "LATTICE_10x10": make_lattice_adj(10, periodic=True),
    }
    arms = ["FROZEN_LOW", "FROZEN_HIGH", "V6_RAW", "V6_CALIB", "V7_RF", "V7_POW"]
    rows: list[dict] = []

    for topo_name, adj in topologies.items():
        deg = adj.sum(axis=1)
        W_mean = adj / np.maximum(deg, 1.0)[:, None]
        for n_nl in (0.0, 3.0, 10.0):
            arm_runs: dict[str, list[dict[str, float]]] = {}
            for arm in arms:
                batch = _run_stno_batch(W_mean, arm, SEEDS_10, n_nl)
                arm_runs[arm] = [b["STAT"] for b in batch]

            frozen_low_R = np.array([r["R_mean"] for r in arm_runs["FROZEN_LOW"]])
            for arm in arms:
                R_arr = np.array([r["R_mean"] for r in arm_runs[arm]])
                u_arr = np.array([r["u_mean"] for r in arm_runs[arm]])
                mid_arr = np.array([r["u_mid_frac"] for r in arm_runs[arm]])
                p_arr = np.array([r["p_mean"] for r in arm_runs[arm]])
                diff = float(frozen_low_R.mean() - R_arr.mean())
                pooled = float(np.sqrt(0.5 * (R_arr.var(ddof=1) + frozen_low_R.var(ddof=1))))
                cohen_d = diff / pooled if pooled > 1e-12 else 0.0

                if n_nl == 0.0:
                    if topo_name == "BA_m3" and arm == "V6_RAW":
                        assert abs(u_arr.mean() - G0_REF_BA_RAW) < 0.005, f"BA RAW u={u_arr.mean()}"
                    elif topo_name == "BA_m3" and arm == "V6_CALIB":
                        assert abs(u_arr.mean() - G0_REF_BA_CAL) < 0.005, f"BA CAL u={u_arr.mean()}"
                    elif topo_name == "LATTICE_10x10" and arm == "V6_RAW":
                        assert abs(u_arr.mean() - G0_REF_LAT_RAW) < 0.005, f"LAT RAW u={u_arr.mean()}"
                    elif topo_name == "LATTICE_10x10" and arm == "V6_CALIB":
                        assert abs(u_arr.mean() - G0_REF_LAT_CAL) < 0.005, f"LAT CAL u={u_arr.mean()}"

                rows.append(
                    {
                        "topology": topo_name,
                        "N_nonlin": n_nl,
                        "arm": arm,
                        "R_mean": round(float(R_arr.mean()), 6),
                        "R_std": round(float(R_arr.std(ddof=1)), 6),
                        "u_mean": round(float(u_arr.mean()), 6),
                        "u_std": round(float(u_arr.std(ddof=1)), 6),
                        "u_mid_frac": round(float(mid_arr.mean()), 6),
                        "p_mean": round(float(p_arr.mean()), 6),
                        "diff_vs_frozen_low": round(diff, 6),
                        "cohen_d_vs_frozen_low": round(float(cohen_d), 4),
                    }
                )

    csv_path = FIG_DIR / "p32_stno_b6_stationary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_part1b_stno_nonstationary() -> tuple[list[dict], dict[str, np.ndarray]]:
    adj = make_ba(N_STNO, 3, seed=42)
    deg = adj.sum(axis=1)
    W_mean = adj / np.maximum(deg, 1.0)[:, None]
    regimes = [
        (
            "coupling_switch",
            [
                ("P1_LOCK", 0.45, 0.08, GAMMA_PLUS, 0, 6000),
                ("P2_FREE", 0.05, 0.08, GAMMA_PLUS, 6000, 12000),
                ("P3_RELOCK", 0.45, 0.08, GAMMA_PLUS, 12000, 18000),
            ],
            ["FROZEN_LOW", "FROZEN_HIGH", "V6_CALIB", "V7_RF"],
        ),
        (
            "bias_current_switch",
            [
                ("P1_ON", 0.30, 0.15, 1.2, 0, 6000),
                ("P2_SUB", 0.30, 0.15, 0.8, 6000, 12000),
                ("P3_ON", 0.30, 0.15, 1.4, 12000, 18000),
            ],
            ["FROZEN_LOW", "FROZEN_HIGH", "V6_CALIB", "V7_RF"],
        ),
    ]
    rows: list[dict] = []
    traces: dict[str, np.ndarray] = {}

    for regime_name, schedule, arms in regimes:
        for arm in arms:
            batch = _run_stno_batch(W_mean, arm, SEEDS_10, n_nonlin=3.0, phase_schedule=schedule)
            for pname, k_c, sig_o, gp, _, _ in schedule:
                items = [b[pname] for b in batch]
                rows.append(
                    {
                        "regime": regime_name,
                        "arm": arm,
                        "phase": pname,
                        "K_coupling": k_c,
                        "sigma_omega": sig_o,
                        "Gamma_plus": gp,
                        "R_mean": round(float(np.mean([d["R_mean"] for d in items])), 6),
                        "R_std": round(float(np.std([d["R_mean"] for d in items], ddof=1)), 6),
                        "u_mean": round(float(np.mean([d["u_mean"] for d in items])), 6),
                        "u_std": round(float(np.std([d["u_mean"] for d in items], ddof=1)), 6),
                        "u_mid_frac": round(float(np.mean([d["u_mid_frac"] for d in items])), 6),
                    }
                )

    # Record clean single-seed trajectory for coupling_switch (V6_CALIB vs V7_RF) for Panel (b)
    sched_plot = [("P1_LOCK", 0.45, 0.08, 0, 6000), ("P2_FREE", 0.05, 0.08, 6000, 12000), ("P3_RELOCK", 0.45, 0.08, 12000, 18000)]
    for arm in ("V6_CALIB", "V7_RF"):
        res_42 = _run_stno_arm(W_mean, arm, 42, n_nonlin=3.0, phase_schedule=sched_plot)
        traces[f"{arm}_t"] = np.asarray(res_42["trace"]["t"], dtype=float)
        traces[f"{arm}_u"] = np.asarray(res_42["trace"]["u_mean"], dtype=float)

    csv_path = FIG_DIR / "p32_stno_b6_nonstationary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows, traces


# --- Part 2A: Fair 1D deceptive-pulse face-off vs passive LEAKY RC ---
def _make_deceptive_problem(rng: np.random.RandomState) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    adj = make_lattice_adj(SIDE_DEC, periodic=True)
    dstar = int(rng.choice([-1, 1]))
    nodes = rng.choice(N_DEC, size=N_DISTRACT + N_TRUE, replace=False)
    d_nodes, t_nodes = nodes[:N_DISTRACT], nodes[N_DISTRACT:]
    stim_on = np.zeros(N_DEC, dtype=float)
    stim_on[d_nodes] = -dstar * E_DISTRACT
    stim_on[t_nodes] = +dstar * E_TRUE
    stim_off = np.zeros(N_DEC, dtype=float)
    stim_off[t_nodes] = +dstar * E_TRUE
    return adj, stim_on, stim_off, dstar


def _sim_v6_pair(adj: np.ndarray, stim_on: np.ndarray, stim_off: np.ndarray, seed: int, t_pulse: int):
    net = Mem4Network(size=SIDE_DEC, heretic_ratio=0.0, seed=seed, adjacency_matrix=adj)
    ref = Mem4Network(size=SIDE_DEC, heretic_ratio=0.0, seed=seed, adjacency_matrix=adj)
    L = net.L
    zero = np.zeros(N_DEC)
    sig = np.empty(MAX_BUDGET_DEC)
    dec = np.empty(MAX_BUDGET_DEC, dtype=int)
    d_var = np.empty(MAX_BUDGET_DEC)
    for t in range(MAX_BUDGET_DEC):
        stim = stim_on if t < t_pulse else stim_off
        net.step(I_stimulus=stim)
        ref.step(I_stimulus=zero)
        v = net.model.v
        sig[t] = float(np.mean(np.abs(L @ v)))
        d = float(np.mean(v) - np.mean(ref.model.v))
        d_var[t] = d
        dec[t] = 1 if d >= 0 else -1
    return sig, dec, d_var


def _sim_v7_pair(adj: np.ndarray, stim_on: np.ndarray, stim_off: np.ndarray, seed: int, t_pulse: int):
    cfg = HomeostaticConfig(heretic_ratio=0.0)
    net = HomeostaticMem4Network(adj, config=cfg, seed=seed, cold_start=False)
    ref = HomeostaticMem4Network(adj, config=cfg, seed=seed, cold_start=False)
    zero = np.zeros(N_DEC)
    lv_sig = np.empty(MAX_BUDGET_DEC)
    comove_sig = np.empty(MAX_BUDGET_DEC)
    u_sig = np.empty(MAX_BUDGET_DEC)
    dec = np.empty(MAX_BUDGET_DEC, dtype=int)
    d_var = np.empty(MAX_BUDGET_DEC)
    for t in range(MAX_BUDGET_DEC):
        stim = stim_on if t < t_pulse else stim_off
        net.step(I_stimulus=stim)
        ref.step(I_stimulus=zero)
        v = net.v
        lv_sig[t] = float(np.mean(np.abs(cfg.coupling_gain * (net._W_mean @ v - v))))
        comove_sig[t] = float(np.mean(np.abs(net.local_r)))
        u_sig[t] = float(np.mean(net.u))
        d = float(np.mean(v) - np.mean(ref.v))
        d_var[t] = d
        dec[t] = 1 if d >= 0 else -1
    return lv_sig, comove_sig, u_sig, dec, d_var


def _run_leaky_rc(y: np.ndarray, alpha: float, thr: float, patience: int) -> tuple[int, int]:
    m = 0.0
    s_prev = 0
    stable = 0
    for t in range(len(y)):
        m += alpha * (y[t] - m)
        s = 1 if m >= 0 else -1
        stable = stable + 1 if (s == s_prev and abs(m) > thr) else 0
        s_prev = s
        if stable >= patience:
            return s, t + 1
    return s_prev, len(y)


def _stop_drop(sig: np.ndarray, drop_frac: float, min_t: int) -> int:
    peak = float(np.max(sig[: WARMUP_DEC + 50]))
    thr = drop_frac * peak
    for t in range(max(WARMUP_DEC, min_t), len(sig)):
        if sig[t] < thr:
            return t + 1
    return len(sig)


def run_part2a_rc_deceptive() -> list[dict]:
    # Pure-noise sanity check (matching expB methodology: train selects, test evaluates)
    rng_ns = np.random.RandomState(1234)
    n_ns = 120
    ys_ns = [SIGMA_OBS_FLUX * rng_ns.randn(MAX_BUDGET_DEC) for _ in range(n_ns)]
    ds_ns = [1 if rng_ns.rand() < 0.5 else -1 for _ in range(n_ns)]
    leaky_grid = [(a, thr, W) for a in (0.005, 0.02, 0.05) for thr in (0.0, 0.02) for W in (50, 200, 800)]
    best_ns_leaky = max(
        leaky_grid,
        key=lambda p: np.mean([int(_run_leaky_rc(ys_ns[i], *p)[0] == ds_ns[i]) for i in range(60)]),
    )
    ns_acc_leaky = float(np.mean([int(_run_leaky_rc(ys_ns[i], *best_ns_leaky)[0] == ds_ns[i]) for i in range(60, 120)]))

    drop_grid = [(frac, min_t) for frac in (0.20, 0.30, 0.45, 0.65) for min_t in (100, 400)]
    best_ns_drop = max(
        drop_grid,
        key=lambda p: np.mean([
            int((1 if ys_ns[i][_stop_drop(np.abs(ys_ns[i]), *p) - 1] >= 0 else -1) == ds_ns[i])
            for i in range(60)
        ]),
    )
    ns_acc_drop = float(np.mean([
        int((1 if ys_ns[i][_stop_drop(np.abs(ys_ns[i]), *best_ns_drop) - 1] >= 0 else -1) == ds_ns[i])
        for i in range(60, 120)
    ]))

    data_groups: dict[str, list[dict]] = {"train": [], "test": []}
    for grp, seeds in (("train", SEEDS_TRAIN), ("test", SEEDS_TEST)):
        for seed in seeds:
            for t_pulse in T_PULSE_LEVELS:
                rng = np.random.RandomState(3000 + seed)
                adj, s_on, s_off, dstar = _make_deceptive_problem(rng)
                v6_sig, v6_dec, v6_dv = _sim_v6_pair(adj, s_on, s_off, seed * 10 + 1, t_pulse)
                v7_lv, v7_cm, v7_u, v7_dec, v7_dv = _sim_v7_pair(adj, s_on, s_off, seed * 10 + 1, t_pulse)

                obs_rng = np.random.RandomState(9000 + seed)
                base_flux = np.where(np.arange(MAX_BUDGET_DEC) < t_pulse, s_on.mean(), s_off.mean())
                y_flux = base_flux + SIGMA_OBS_FLUX * obs_rng.randn(MAX_BUDGET_DEC)

                data_groups[grp].append(
                    {
                        "dstar": dstar,
                        "v6_sig": v6_sig,
                        "v6_dec": v6_dec,
                        "v7_lv": v7_lv,
                        "v7_cm": v7_cm,
                        "v7_u": v7_u,
                        "v7_dec": v7_dec,
                        "v7_dv": v7_dv,
                        "y_flux": y_flux,
                    }
                )

    def _eval_fixed_or_rule(items: list[dict], dec_key: str, stop_fn) -> tuple[float, float]:
        accs, costs = [], []
        for it in items:
            c = stop_fn(it)
            d = int(it[dec_key][min(c, MAX_BUDGET_DEC) - 1])
            accs.append(int(d == it["dstar"]))
            costs.append(c)
        return float(np.mean(accs)), float(np.mean(costs))

    rows: list[dict] = []

    # 1. Fixed canonical V6_DOUBT rule (exact 0.30 drop from deceptive_task_poc)
    acc_tr, cost_tr = _eval_fixed_or_rule(
        data_groups["train"], "v6_dec", lambda it: _stop_drop(it["v6_sig"], 0.30, WARMUP_DEC)
    )
    acc_te, cost_te = _eval_fixed_or_rule(
        data_groups["test"], "v6_dec", lambda it: _stop_drop(it["v6_sig"], 0.30, WARMUP_DEC)
    )
    rows.append(
        {
            "method": "V6_DOUBT",
            "train_acc": round(acc_tr, 4),
            "test_acc": round(acc_te, 4),
            "test_cost": round(cost_te, 2),
            "best_params": "drop=0.30",
            "noise_sanity_acc": round(ns_acc_drop, 4),
        }
    )

    # 2. V7_DOUBT_LV (tuned on train seeds only)
    best_lv = max(
        drop_grid,
        key=lambda p: (
            _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it, p=p: _stop_drop(it["v7_lv"], *p))[0],
            -_eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it, p=p: _stop_drop(it["v7_lv"], *p))[1],
        ),
    )
    acc_tr, _ = _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it: _stop_drop(it["v7_lv"], *best_lv))
    acc_te, cost_te = _eval_fixed_or_rule(data_groups["test"], "v7_dec", lambda it: _stop_drop(it["v7_lv"], *best_lv))
    rows.append(
        {
            "method": "V7_DOUBT_LV",
            "train_acc": round(acc_tr, 4),
            "test_acc": round(acc_te, 4),
            "test_cost": round(cost_te, 2),
            "best_params": str(best_lv),
            "noise_sanity_acc": round(ns_acc_drop, 4),
        }
    )

    # 3. V7_DOUBT_COMOVE (threshold + patience on u_mean after warmup)
    u_grid = [(thr, pat, min_t) for thr in (0.15, 0.25, 0.40) for pat in (50, 150, 300) for min_t in (400, 800)]

    def _stop_u_recovery(u_sig: np.ndarray, thr: float, pat: int, min_t: int) -> int:
        below = 0
        for t in range(min_t, len(u_sig)):
            below = below + 1 if u_sig[t] < thr else 0
            if below >= pat:
                return t + 1
        return len(u_sig)

    best_cm = max(
        u_grid,
        key=lambda p: (
            _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it, p=p: _stop_u_recovery(it["v7_u"], *p))[0],
            -_eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it, p=p: _stop_u_recovery(it["v7_u"], *p))[1],
        ),
    )
    acc_tr, _ = _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda it: _stop_u_recovery(it["v7_u"], *best_cm))
    acc_te, cost_te = _eval_fixed_or_rule(data_groups["test"], "v7_dec", lambda it: _stop_u_recovery(it["v7_u"], *best_cm))
    rows.append(
        {
            "method": "V7_DOUBT_COMOVE",
            "train_acc": round(acc_tr, 4),
            "test_acc": round(acc_te, 4),
            "test_cost": round(cost_te, 2),
            "best_params": str(best_cm),
            "noise_sanity_acc": round(ns_acc_drop, 4),
        }
    )

    # 4. LEAKY_RC_FLUX and 5. LEAKY_RC_V7SIG
    for m_name, key in (("LEAKY_RC_FLUX", "y_flux"), ("LEAKY_RC_V7SIG", "v7_dv")):
        best_l = max(
            leaky_grid,
            key=lambda p: (
                np.mean([int(_run_leaky_rc(it[key], *p)[0] == it["dstar"]) for it in data_groups["train"]]),
                -np.mean([_run_leaky_rc(it[key], *p)[1] for it in data_groups["train"]]),
            ),
        )
        tr_acc = float(np.mean([int(_run_leaky_rc(it[key], *best_l)[0] == it["dstar"]) for it in data_groups["train"]]))
        te_res = [_run_leaky_rc(it[key], *best_l) for it in data_groups["test"]]
        te_acc = float(np.mean([int(d == it["dstar"]) for (d, _), it in zip(te_res, data_groups["test"])]))
        te_cost = float(np.mean([c for _, c in te_res]))
        rows.append(
            {
                "method": m_name,
                "train_acc": round(tr_acc, 4),
                "test_acc": round(te_acc, 4),
                "test_cost": round(te_cost, 2),
                "best_params": str(best_l),
                "noise_sanity_acc": round(ns_acc_leaky, 4),
            }
        )

    # 6. FIXED_BUDGET on V7 readout
    budget_grid = list(range(200, MAX_BUDGET_DEC + 1, 200))
    best_b = max(
        budget_grid,
        key=lambda B: (
            _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda _it, B=B: B)[0],
            -B,
        ),
    )
    acc_tr, _ = _eval_fixed_or_rule(data_groups["train"], "v7_dec", lambda _it: best_b)
    acc_te, cost_te = _eval_fixed_or_rule(data_groups["test"], "v7_dec", lambda _it: best_b)
    rows.append(
        {
            "method": "FIXED_BUDGET",
            "train_acc": round(acc_tr, 4),
            "test_acc": round(acc_te, 4),
            "test_cost": round(cost_te, 2),
            "best_params": f"B={best_b}",
            "noise_sanity_acc": round(ns_acc_leaky, 4),
        }
    )

    csv_path = FIG_DIR / "p32_rc_deceptive_faceoff.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


# --- Part 2B: Non-stationary BA_m3 control: V7 co-movement vs passive RC amplitude ---
def _run_network_controller(
    adj: np.ndarray,
    mode: str,
    seed: int,
    k_rc: float = 1.0,
) -> dict[str, dict[str, float]]:
    phases = [("P1_I0.5", 0.5, 0, 3000), ("P2_I0.0", 0.0, 3000, 6000), ("P3_I1.2", 1.2, 6000, 9000)]
    rng = np.random.RandomState(seed)
    n = adj.shape[0]
    hr_mask = np.zeros(n, dtype=bool)
    hr_mask[rng.choice(n, int(0.15 * n), replace=False)] = True
    noise_stream = rng.normal(0.0, 0.05, size=(9000, n)) / math.sqrt(0.05)

    if mode in ("frozen_low", "frozen_high", "v7_homeo"):
        u0 = 0.99 if mode == "frozen_high" else 0.05
        dmode = "homeostatic_comove" if mode == "v7_homeo" else "frozen"
        net = HomeostaticMem4Network(
            adj,
            config=HomeostaticConfig(doubt_mode=dmode, u_init=u0),
            seed=seed,
            cold_start=True,
            heretic_mask=hr_mask,
        )
    else:
        net = HomeostaticMem4Network(
            adj,
            config=HomeostaticConfig(doubt_mode="frozen", u_init=0.05),
            seed=seed,
            cold_start=True,
            heretic_mask=hr_mask,
        )

    ema_amp = np.zeros(n, dtype=float)
    snaps = {p[0]: {"v": [], "u": []} for p in phases}
    dt = net.cfg.dt

    for pname, i_stim, t_start, t_end in phases:
        half = t_start + (t_end - t_start) // 2
        for t in range(t_start, t_end):
            net.step(I_stimulus=i_stim, noise=noise_stream[t])
            if mode == "rc_amp_passive":
                bp = net.v_fast - net.v_slow
                ema_amp = 0.98 * ema_amp + 0.02 * np.abs(bp)
                net.u = np.clip(net.u + 0.4 * (k_rc * ema_amp - 0.05) * dt, 0.0, 1.0)
            if t >= half and (t - half) % 10 == 0:
                snaps[pname]["v"].append(net.v.copy())
                snaps[pname]["u"].append(net.u.copy())

    out = {}
    for pname, _, _, _ in phases:
        V = np.asarray(snaps[pname]["v"])
        U = np.asarray(snaps[pname]["u"])
        out[pname] = {
            "sync": float(calculate_pairwise_synchrony(V)),
            "u_mean": float(U.mean()),
            "u_mid_frac": float(np.mean((U >= 0.2) & (U <= 0.8))),
            "sd_x": float(V.std(axis=1).mean()),
            "H_cont": float(np.mean([calculate_continuous_entropy(x) for x in V])),
        }
    return out


def run_part2b_rc_nonstationary() -> list[dict]:
    arms: list[tuple[str, str, float]] = [
        ("frozen_low", "frozen_low", 0.0),
        ("frozen_high", "frozen_high", 0.0),
        ("v7_homeo", "v7_homeo", 0.0),
        ("rc_amp_k0.5", "rc_amp_passive", 0.5),
        ("rc_amp_k1.0", "rc_amp_passive", 1.0),
        ("rc_amp_k2.0", "rc_amp_passive", 2.0),
        ("rc_amp_k4.0", "rc_amp_passive", 4.0),
    ]
    raw_res: dict[str, dict[str, list[dict[str, float]]]] = {
        label: {"P1_I0.5": [], "P2_I0.0": [], "P3_I1.2": []} for label, *_ in arms
    }
    for seed in SEEDS_10:
        adj = make_ba(N_STNO, 3, seed=seed)
        for label, mode, k_rc in arms:
            res = _run_network_controller(adj, mode, seed, k_rc=k_rc)
            for pname in raw_res[label]:
                raw_res[label][pname].append(res[pname])

    agg = {
        label: {
            pname: {k: float(np.mean([d[k] for d in raw_res[label][pname]])) for k in raw_res[label][pname][0]}
            for pname in raw_res[label]
        }
        for label, *_ in arms
    }
    fl1 = agg["frozen_low"]["P1_I0.5"]
    fl3 = agg["frozen_low"]["P3_I1.2"]
    fh2 = agg["frozen_high"]["P2_I0.0"]

    rows: list[dict] = []
    for label, _, k_rc in arms:
        p1, p2, p3 = agg[label]["P1_I0.5"], agg[label]["P2_I0.0"], agg[label]["P3_I1.2"]
        g1 = (fl1["sync"] - p1["sync"] >= 0.35) and (fl3["sync"] - p3["sync"] >= 0.35)
        g2 = (p1["u_mean"] - p2["u_mean"] >= 0.20) and (p2["sd_x"] <= 0.60 * fh2["sd_x"])
        g3 = sum(px["u_mid_frac"] >= 0.10 for px in (p1, p2, p3)) >= 2
        g4 = (p3["u_mean"] - p2["u_mean"]) >= 0.15
        rows.append(
            {
                "controller": label,
                "k_rc": k_rc,
                "P1_sync": round(p1["sync"], 5),
                "P1_u": round(p1["u_mean"], 5),
                "P2_u": round(p2["u_mean"], 5),
                "P3_u": round(p3["u_mean"], 5),
                "P2_sd_x": round(p2["sd_x"], 5),
                "P1_H_cont": round(p1["H_cont"], 5),
                "G1": bool(g1),
                "G2": bool(g2),
                "G3": bool(g3),
                "G4": bool(g4),
                "gates_passed": int(sum([g1, g2, g3, g4])),
            }
        )

    csv_path = FIG_DIR / "p32_rc_nonstationary_control.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def make_figure(
    stno_stat: list[dict],
    stno_traces: dict[str, np.ndarray],
    rc_dec: list[dict],
    rc_net: list[dict],
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=220)
    plt.rcParams.update({"font.size": 9.3})

    # Panel (a): STNO B6 BA_m3 Cohen d across N_nonlin
    ax = axes[0, 0]
    nls = [0.0, 3.0, 10.0]
    for arm, label, color, marker, ls in [
        ("V6_RAW", "V6_RAW (gain=1)", "#c0392b", "s", "--"),
        ("V6_CALIB", "V6_CALIB (gain=10)", "#e67e22", "^", ":"),
        ("V7_RF", "V7_RF (zero gain)", "#1f6feb", "o", "-"),
        ("V7_POW", "V7_POW (diode p, zero gain)", "#2e8b57", "D", "-."),
    ]:
        vals = [
            next(r["cohen_d_vs_frozen_low"] for r in stno_stat if r["topology"] == "BA_m3" and r["N_nonlin"] == nl and r["arm"] == arm)
            for nl in nls
        ]
        ax.plot(nls, vals, marker=marker, ls=ls, color=color, lw=2.0, label=label)
    ax.axhline(0.0, color="#555", lw=0.9, ls=":")
    ax.set_xticks(nls)
    ax.set_xlabel("Non-isochronicity N_nonlin")
    ax.set_ylabel("Cohen's d vs FROZEN_LOW (BA m=3)")
    ax.set_title("(a) STNO B6 stationary effect with zero sensor gain")
    ax.legend(loc="best", fontsize=8.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): Non-stationary STNO 3-phase u(t)
    ax = axes[0, 1]
    t = stno_traces["V7_RF_t"]
    ax.axvspan(0, 30, color="#e8f4f8", alpha=0.6)
    ax.axvspan(30, 60, color="#f6f6f6", alpha=0.8)
    ax.axvspan(60, 90, color="#fdf0e6", alpha=0.6)
    ax.plot(t, stno_traces["V6_CALIB_u"], color="#c0392b", ls="--", lw=1.9, label="V6_CALIB (inverted sign)")
    ax.plot(t, stno_traces["V7_RF_u"], color="#1f6feb", lw=2.2, label="V7_RF (co-movement)")
    ax.text(15, 0.96, "P1: K=0.45", ha="center", fontsize=8.5)
    ax.text(45, 0.96, "P2: K=0.05", ha="center", fontsize=8.5)
    ax.text(75, 0.96, "P3: K=0.45", ha="center", fontsize=8.5)
    ax.set_ylim(0.0, 1.05)
    ax.set_xlim(0, 90)
    ax.set_xlabel("STNO time (u.t.)")
    ax.set_ylabel("Mean doubt u(t)")
    ax.set_title("(b) Non-stationary STNO cycle (BA m=3, seed=42)")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (c): 1D deceptive pulse face-off on test seeds
    ax = axes[1, 0]
    methods = [r["method"] for r in rc_dec]
    accs = [r["test_acc"] for r in rc_dec]
    costs = [r["test_cost"] for r in rc_dec]
    x = np.arange(len(methods))
    bars = ax.bar(x, accs, color=["#c0392b" if "V6" in m else ("#1f6feb" if "V7" in m else ("#2e8b57" if "LEAKY" in m else "#7f8c8d")) for m in methods], alpha=0.88)
    for rect, c_val in zip(bars, costs):
        ax.text(rect.get_x() + rect.get_width() / 2.0, rect.get_height() + 0.02, f"{c_val:.0f}", ha="center", fontsize=7.6)
    ax.axhline(0.5, color="#555", ls=":", lw=0.9)
    ax.set_ylim(0.0, 1.15)
    ax.set_xticks(x)
    ax.set_xticklabels(methods, rotation=24, ha="right", fontsize=8.0)
    ax.set_ylabel("Test accuracy (bar label = stopping step)")
    ax.set_title("(c) 1D deceptive pulse face-off (disjoint test seeds)")
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Non-stationary BA_m3 control: V7 vs RC_AMP_PASSIVE
    ax = axes[1, 1]
    ctrls = [r for r in rc_net if not r["controller"].startswith("frozen")]
    labels = [r["controller"] for r in ctrls]
    xc = np.arange(len(labels))
    w = 0.26
    ax.bar(xc - w, [r["P2_sd_x"] for r in ctrls], width=w, color="#c0392b", label="P2 quiet sd_x")
    ax.bar(xc, [r["P1_sync"] for r in ctrls], width=w, color="#1f6feb", label="P1 active sync")
    ax.bar(xc + w, [r["P2_u"] for r in ctrls], width=w, color="#2e8b57", label="P2 resting u")
    for idx, r in enumerate(ctrls):
        ax.text(xc[idx], max(r["P2_sd_x"], r["P1_sync"], r["P2_u"]) + 0.03, f"{r['gates_passed']}/4", ha="center", fontsize=8.0, fontweight="bold")
    ax.set_ylim(0.0, 1.66)
    ax.set_xticks(xc)
    ax.set_xticklabels(labels, rotation=18, ha="right", fontsize=8.2)
    ax.set_ylabel("Metric value (label = P29 gates)")
    ax.set_title("(d) Network control: V7 co-movement vs passive RC amp")
    ax.legend(loc="upper center", ncol=3, fontsize=7.6, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p32_v7_stno_and_rc.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv(path: Path, float_cols: tuple[str, ...]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for col in float_cols:
            if col in r and r[col] != "":
                r[col] = float(r[col])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P32 STNO B6 & fair RC baseline benchmark")
    parser.add_argument("--replot", action="store_true", help="Replot figure from existing CSVs + single seed trace")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        stno_stat = _load_csv(FIG_DIR / "p32_stno_b6_stationary.csv", ("N_nonlin", "cohen_d_vs_frozen_low"))
        rc_dec = _load_csv(FIG_DIR / "p32_rc_deceptive_faceoff.csv", ("test_acc", "test_cost"))
        rc_net = _load_csv(FIG_DIR / "p32_rc_nonstationary_control.csv", ("P2_sd_x", "P1_sync", "P2_u", "gates_passed"))
        adj = make_ba(N_STNO, 3, seed=42)
        W_mean = adj / np.maximum(adj.sum(axis=1), 1.0)[:, None]
        sched = [("P1_LOCK", 0.45, 0.08, 0, 6000), ("P2_FREE", 0.05, 0.08, 6000, 12000), ("P3_RELOCK", 0.45, 0.08, 12000, 18000)]
        stno_traces = {}
        for arm in ("V6_CALIB", "V7_RF"):
            res = _run_stno_arm(W_mean, arm, 42, 3.0, phase_schedule=sched)
            stno_traces[f"{arm}_t"] = np.asarray(res["trace"]["t"], dtype=float)
            stno_traces[f"{arm}_u"] = np.asarray(res["trace"]["u_mean"], dtype=float)
    else:
        stno_stat = run_part1a_stno_stationary()
        _, stno_traces = run_part1b_stno_nonstationary()
        rc_dec = run_part2a_rc_deceptive()
        rc_net = run_part2b_rc_nonstationary()

    png = make_figure(stno_stat, stno_traces, rc_dec, rc_net)
    print(f"P32 complete. Figure saved to {png}")


if __name__ == "__main__":
    main()
