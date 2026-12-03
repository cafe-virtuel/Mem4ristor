"""
P3 Benchmark & Validation — Mem4ristor V7 Homeostatic Co-Movement Architecture (p31).

Runs 4 quantitative benchmark suites across 10 seeds (N=100) and generates
4 CSV datasets + a 2x2 high-DPI summary figure:
  1. Multi-topology 3-phase non-stationary cycle (BA m=3,5,10; Ring k=8) across
     frozen_low, frozen_high, v6_positive, and homeostatic_comove, verifying P29 G1..G4.
  2. Amplitude scale-invariance of the causal double-RC bandpass Pearson detector
     across S in {1e-2, 1e-1, 1, 10, 1e2} vs linear scaling of V6 |lv|.
  3. Dense Barabasi-Albert survival sweep (m in {1, 2, 3, 5, 8, 10, 15, 20}) comparing
     real V6 Mem4Network(coupling_norm='degree_linear', rewire_threshold=999.0) vs
     V7 HomeostaticMem4Network at I=0.0 and I=0.5.
  4. Homeostatic setpoint r_target Pareto trade-off on BA m=3 across
     {-0.10, -0.05, 0.00, 0.05, 0.15, 0.30}.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import sys
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from mem4ristor.core import Mem4Network
from mem4ristor.metrics import calculate_continuous_entropy, calculate_pairwise_synchrony
from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network

SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]
N = 100
DT = 0.05
SIGMA_V = 0.05
PHASES = [
    ("P1_I0.5", 0.5, 0, 3000),
    ("P2_I0.0", 0.0, 3000, 6000),
    ("P3_I1.2", 1.2, 6000, 9000),
]
FIG_DIR = ROOT / "figures"


def _make_topology(name: str, seed: int) -> np.ndarray:
    if name == "BA_m3":
        g = nx.barabasi_albert_graph(N, 3, seed=seed)
    elif name == "BA_m5":
        g = nx.barabasi_albert_graph(N, 5, seed=seed)
    elif name == "BA_m10":
        g = nx.barabasi_albert_graph(N, 10, seed=seed)
    elif name == "Ring_k8":
        g = nx.watts_strogatz_graph(N, 8, 0.0, seed=seed)
    else:
        raise ValueError(f"Unknown topology: {name}")
    return nx.to_numpy_array(g, dtype=float)


def _run_three_phase_v7(
    adj: np.ndarray,
    arm: str,
    seed: int,
    *,
    r_target: float = 0.05,
    record_trace: bool = False,
) -> tuple[dict[str, dict[str, float]], dict[str, np.ndarray] | None]:
    rng = np.random.RandomState(seed)
    hr_mask = np.zeros(N, dtype=bool)
    hr_mask[rng.choice(N, int(0.15 * N), replace=False)] = True

    total_steps = 9000
    noise_stream = rng.normal(0.0, SIGMA_V, size=(total_steps, N)) / math.sqrt(DT)

    if arm == "frozen_low":
        cfg = HomeostaticConfig(doubt_mode="frozen", u_init=0.05)
    elif arm == "frozen_high":
        cfg = HomeostaticConfig(doubt_mode="frozen", u_init=0.99)
    elif arm == "v6_positive":
        cfg = HomeostaticConfig(doubt_mode="v6_positive", u_init=0.05)
    elif arm == "homeostatic_comove":
        cfg = HomeostaticConfig(doubt_mode="homeostatic_comove", u_init=0.05, r_target=r_target)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    net = HomeostaticMem4Network(adj, config=cfg, seed=seed, cold_start=True, heretic_mask=hr_mask)

    snaps = {p[0]: {"v": [], "u": []} for p in PHASES}
    trace = {"t": [], "u_mean": [], "local_r_mean": []} if record_trace else None

    for pname, i_stim, t_start, t_end in PHASES:
        half = t_start + (t_end - t_start) // 2
        for t in range(t_start, t_end):
            net.step(I_stimulus=i_stim, noise=noise_stream[t])
            if t >= half and (t - half) % 10 == 0:
                snaps[pname]["v"].append(net.v.copy())
                snaps[pname]["u"].append(net.u.copy())
            if trace is not None and t % 20 == 0:
                trace["t"].append(t)
                trace["u_mean"].append(float(net.u.mean()))
                trace["local_r_mean"].append(float(net.local_r.mean()))

    metrics: dict[str, dict[str, float]] = {}
    for pname, _, _, _ in PHASES:
        V = np.asarray(snaps[pname]["v"])
        U = np.asarray(snaps[pname]["u"])
        metrics[pname] = {
            "sync": float(calculate_pairwise_synchrony(V)),
            "u_mean": float(U.mean()),
            "u_mid_frac": float(np.mean((U >= 0.2) & (U <= 0.8))),
            "sd_x": float(V.std(axis=1).mean()),
            "H_cont": float(np.mean([calculate_continuous_entropy(x) for x in V])),
        }

    if trace is not None:
        trace_arr = {k: np.asarray(v, dtype=float) for k, v in trace.items()}
        return metrics, trace_arr
    return metrics, None


def _evaluate_p29_gates(agg_topo: dict[str, dict[str, dict[str, float]]]) -> dict[str, bool]:
    fl1 = agg_topo["frozen_low"]["P1_I0.5"]
    fl3 = agg_topo["frozen_low"]["P3_I1.2"]
    fh2 = agg_topo["frozen_high"]["P2_I0.0"]
    p1 = agg_topo["homeostatic_comove"]["P1_I0.5"]
    p2 = agg_topo["homeostatic_comove"]["P2_I0.0"]
    p3 = agg_topo["homeostatic_comove"]["P3_I1.2"]

    g1 = (fl1["sync"] - p1["sync"] >= 0.35) and (fl3["sync"] - p3["sync"] >= 0.35)
    g2 = (p1["u_mean"] - p2["u_mean"] >= 0.20) and (p2["sd_x"] <= 0.60 * fh2["sd_x"])
    g3 = sum(px["u_mid_frac"] >= 0.10 for px in (p1, p2, p3)) >= 2
    g4 = (p3["u_mean"] - p2["u_mean"]) >= 0.15
    return {"G1": bool(g1), "G2": bool(g2), "G3": bool(g3), "G4": bool(g4)}


def run_part1_topologies() -> tuple[list[dict], dict[str, np.ndarray]]:
    topologies = ["BA_m3", "BA_m5", "BA_m10", "Ring_k8"]
    arms = ["frozen_low", "frozen_high", "v6_positive", "homeostatic_comove"]
    rows = []
    trace_data: dict[str, np.ndarray] = {}

    for topo in topologies:
        per_arm_phase: dict[str, dict[str, list[dict[str, float]]]] = {
            arm: {p[0]: [] for p in PHASES} for arm in arms
        }
        for seed in SEEDS:
            adj = _make_topology(topo, seed)
            for arm in arms:
                want_trace = (topo == "BA_m3" and seed == 42 and arm in ("v6_positive", "homeostatic_comove"))
                res, tr = _run_three_phase_v7(adj, arm, seed, record_trace=want_trace)
                for pname, _, _, _ in PHASES:
                    per_arm_phase[arm][pname].append(res[pname])
                if tr is not None:
                    trace_data[f"{arm}_t"] = tr["t"]
                    trace_data[f"{arm}_u"] = tr["u_mean"]
                    if arm == "homeostatic_comove":
                        trace_data["comove_r"] = tr["local_r_mean"]

        agg_means: dict[str, dict[str, dict[str, float]]] = {}
        for arm in arms:
            agg_means[arm] = {}
            for pname, _, _, _ in PHASES:
                items = per_arm_phase[arm][pname]
                agg_means[arm][pname] = {
                    k: float(np.mean([d[k] for d in items])) for k in items[0]
                }

        gates = _evaluate_p29_gates(agg_means)
        gates_passed = sum(gates.values())
        if topo in ("BA_m3", "BA_m5"):
            assert all(gates.values()), f"Expected G1..G4 PASS on {topo}, got {gates}"

        for arm in arms:
            for pname, _, _, _ in PHASES:
                items = per_arm_phase[arm][pname]
                row = {
                    "topology": topo,
                    "arm": arm,
                    "phase": pname,
                    "G1": gates["G1"],
                    "G2": gates["G2"],
                    "G3": gates["G3"],
                    "G4": gates["G4"],
                    "gates_passed": gates_passed,
                }
                for k in ("sync", "u_mean", "u_mid_frac", "sd_x", "H_cont"):
                    vals = [d[k] for d in items]
                    row[f"{k}_mean"] = round(float(np.mean(vals)), 6)
                    row[f"{k}_std"] = round(float(np.std(vals, ddof=1)), 6)
                rows.append(row)

    csv_path = FIG_DIR / "p31_nonstationary_topologies.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows, trace_data


def run_part2_scale_invariance() -> list[dict]:
    scales = [1e-2, 1e-1, 1.0, 10.0, 100.0]
    cfg = HomeostaticConfig()
    T = 400
    t_grid = np.arange(T) * cfg.dt
    rows = []

    for scale in scales:
        r_vals, lv_vals = [], []
        for seed in SEEDS:
            adj = _make_topology("BA_m3", seed)
            deg = adj.sum(axis=1)
            W_mean = adj / np.maximum(deg, 1.0)[:, None]
            rng = np.random.RandomState(seed + 1000)
            base = np.sin(1.8 * t_grid)[:, None] * np.ones((1, N)) + 0.35 * rng.normal(0.0, 1.0, (T, N))

            v_fast = np.zeros(N)
            v_slow = np.zeros(N)
            ema_p = np.zeros(N)
            ema_x2 = np.zeros(N)
            ema_y2 = np.zeros(N)
            local_r = np.zeros(N)
            lv_seed = []
            for t in range(T):
                v_t = scale * base[t]
                v_fast, v_slow, ema_p, ema_x2, ema_y2, local_r = HomeostaticMem4Network.comove_filter_step(
                    v_t,
                    W_mean,
                    v_fast,
                    v_slow,
                    ema_p,
                    ema_x2,
                    ema_y2,
                    dt=cfg.dt,
                    tau_fast=cfg.tau_fast,
                    tau_slow=cfg.tau_slow,
                    beta_ema=cfg.beta_ema,
                    corr_eps=cfg.corr_eps,
                )
                if t >= 200:
                    lv_seed.append(float(np.mean(np.abs(cfg.coupling_gain * (W_mean @ v_t - v_t)))))
            r_vals.append(float(np.mean(local_r)))
            lv_vals.append(float(np.mean(lv_seed)))

        rows.append(
            {
                "scale_S": scale,
                "local_r_mean": round(float(np.mean(r_vals)), 6),
                "local_r_std": round(float(np.std(r_vals, ddof=1)), 6),
                "v6_abs_lv_mean": round(float(np.mean(lv_vals)), 6),
                "v6_abs_lv_std": round(float(np.std(lv_vals, ddof=1)), 6),
            }
        )

    csv_path = FIG_DIR / "p31_scale_invariance.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_part3_dense_survival() -> list[dict]:
    m_values = [1, 2, 3, 5, 8, 10, 15, 20]
    i_stims = [0.0, 0.5]
    steps = 2000
    burn_in = 1000
    rows = []

    for m in m_values:
        mean_degs, k_harms, lams = [], [], []
        for seed in SEEDS:
            adj = nx.to_numpy_array(nx.barabasi_albert_graph(N, m, seed=seed), dtype=float)
            deg = adj.sum(axis=1)
            mean_degs.append(float(deg.mean()))
            k_harms.append(float(1.0 / np.mean(1.0 / deg)))
            d_inv_sqrt = 1.0 / np.sqrt(deg)
            l_sym = np.eye(N) - (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
            lams.append(float(np.max(np.linalg.eigvalsh(l_sym))))

        for i_stim in i_stims:
            for model_name in ("V6_degree_linear", "V7_homeostatic"):
                sd_list, h_list, u_list, vmax_list = [], [], [], []
                finite_count = 0
                well_behaved_count = 0
                for seed in SEEDS:
                    adj = nx.to_numpy_array(nx.barabasi_albert_graph(N, m, seed=seed), dtype=float)
                    v_snaps, u_snaps = [], []
                    ok = True
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        if model_name == "V6_degree_linear":
                            net = Mem4Network(
                                adjacency_matrix=adj,
                                heretic_ratio=0.15,
                                seed=seed,
                                cold_start=True,
                                coupling_norm="degree_linear",
                                rewire_threshold=999.0,
                            )
                            for t in range(steps):
                                net.step(I_stimulus=i_stim)
                                if not np.all(np.isfinite(net.model.v)):
                                    ok = False
                                    break
                                if t >= burn_in and (t - burn_in) % 10 == 0:
                                    v_snaps.append(net.model.v.copy())
                                    u_snaps.append(net.model.u.copy())
                        else:
                            net_v7 = HomeostaticMem4Network(
                                adj,
                                config=HomeostaticConfig(doubt_mode="homeostatic_comove"),
                                seed=seed,
                                cold_start=True,
                            )
                            for t in range(steps):
                                net_v7.step(I_stimulus=i_stim)
                                if not np.all(np.isfinite(net_v7.v)):
                                    ok = False
                                    break
                                if t >= burn_in and (t - burn_in) % 10 == 0:
                                    v_snaps.append(net_v7.v.copy())
                                    u_snaps.append(net_v7.u.copy())

                    if ok and len(v_snaps) > 0:
                        V = np.asarray(v_snaps)
                        U = np.asarray(u_snaps)
                        v_max = float(np.max(np.abs(V)))
                        if np.isfinite(v_max) and v_max < 1e3:
                            finite_count += 1
                            sd_val = float(V.std(axis=1).mean())
                            h_val = float(np.mean([calculate_continuous_entropy(x) for x in V]))
                            u_val = float(U.mean())
                            sd_list.append(sd_val)
                            h_list.append(h_val)
                            u_list.append(u_val)
                            vmax_list.append(v_max)
                            # Supercritical Euler/NS runaway drives |v| > 3.0 or sd_x > 1.2
                            if v_max < 3.0:
                                well_behaved_count += 1

                rows.append(
                    {
                        "m": m,
                        "mean_deg": round(float(np.mean(mean_degs)), 3),
                        "k_harm": round(float(np.mean(k_harms)), 3),
                        "lambda_max": round(float(np.mean(lams)), 5),
                        "model": model_name,
                        "I_stim": i_stim,
                        "finite_frac": round(finite_count / len(SEEDS), 3),
                        "bounded_frac": round(well_behaved_count / len(SEEDS), 3),
                        "v_max_abs_mean": round(float(np.mean(vmax_list)), 5) if vmax_list else float("nan"),
                        "sd_x_mean": round(float(np.mean(sd_list)), 5) if sd_list else float("nan"),
                        "H_cont_mean": round(float(np.mean(h_list)), 5) if h_list else float("nan"),
                        "u_mean": round(float(np.mean(u_list)), 5) if u_list else float("nan"),
                    }
                )

    csv_path = FIG_DIR / "p31_dense_survival.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def run_part4_rtarget_tradeoff() -> list[dict]:
    r_targets = [-0.10, -0.05, 0.00, 0.05, 0.15, 0.30]
    rows = []

    for rt in r_targets:
        arms_to_run = ["frozen_low", "frozen_high", "homeostatic_comove"]
        per_arm_phase: dict[str, dict[str, list[dict[str, float]]]] = {
            arm: {p[0]: [] for p in PHASES} for arm in arms_to_run
        }
        for seed in SEEDS:
            adj = _make_topology("BA_m3", seed)
            for arm in arms_to_run:
                res, _ = _run_three_phase_v7(adj, arm, seed, r_target=rt)
                for pname, _, _, _ in PHASES:
                    per_arm_phase[arm][pname].append(res[pname])

        agg = {
            arm: {
                pname: {k: float(np.mean([d[k] for d in per_arm_phase[arm][pname]])) for k in per_arm_phase[arm][pname][0]}
                for pname, _, _, _ in PHASES
            }
            for arm in arms_to_run
        }
        gates = _evaluate_p29_gates(agg)
        h_arm = agg["homeostatic_comove"]
        p1, p2, p3 = h_arm["P1_I0.5"], h_arm["P2_I0.0"], h_arm["P3_I1.2"]
        rows.append(
            {
                "r_target": rt,
                "P1_u_mean": round(p1["u_mean"], 5),
                "P2_u_mean": round(p2["u_mean"], 5),
                "P3_u_mean": round(p3["u_mean"], 5),
                "P1_sync": round(p1["sync"], 5),
                "P1_H_cont": round(p1["H_cont"], 5),
                "P2_H_cont": round(p2["H_cont"], 5),
                "P3_H_cont": round(p3["H_cont"], 5),
                "P2_sd_x": round(p2["sd_x"], 5),
                "delta_u_P1_P2": round(p1["u_mean"] - p2["u_mean"], 5),
                "delta_u_P3_P2": round(p3["u_mean"] - p2["u_mean"], 5),
                "u_mid_phases": sum(px["u_mid_frac"] >= 0.10 for px in (p1, p2, p3)),
                "G1": gates["G1"],
                "G2": gates["G2"],
                "G3": gates["G3"],
                "G4": gates["G4"],
                "gates_passed": sum(gates.values()),
            }
        )

    csv_path = FIG_DIR / "p31_rtarget_tradeoff.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def make_figure(
    trace_data: dict[str, np.ndarray],
    scale_rows: list[dict],
    dense_rows: list[dict],
    pareto_rows: list[dict],
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.0, 9.2), dpi=220)
    plt.rcParams.update({"font.size": 9.5})

    # Panel (a): Non-stationary 3-phase trajectory (BA_m3, seed=42)
    ax = axes[0, 0]
    t = trace_data["homeostatic_comove_t"] * DT
    ax.axvspan(0, 3000 * DT, color="#e8f4f8", alpha=0.6)
    ax.axvspan(3000 * DT, 6000 * DT, color="#f6f6f6", alpha=0.8)
    ax.axvspan(6000 * DT, 9000 * DT, color="#fdf0e6", alpha=0.6)
    ax.plot(t, trace_data["v6_positive_u"], color="#c0392b", ls="--", lw=1.8, label="V6 |lv| (saturates u=1)")
    ax.plot(t, trace_data["homeostatic_comove_u"], color="#1f6feb", lw=2.2, label="V7 homeostatic u(t)")
    ax.plot(t, trace_data["comove_r"], color="#2e8b57", lw=1.3, alpha=0.85, label="local_r(t) co-movement")
    ax.axhline(0.05, color="#2e8b57", ls=":", lw=1.0, label="r_target = 0.05")
    ax.text(75, 1.03, "P1: I=0.5", ha="center", fontsize=8.5, color="#333")
    ax.text(225, 1.03, "P2: I=0.0", ha="center", fontsize=8.5, color="#333")
    ax.text(375, 1.03, "P3: I=1.2", ha="center", fontsize=8.5, color="#333")
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlim(0, 450)
    ax.set_xlabel("Simulation time t (s)")
    ax.set_ylabel("Mean doubt u / local_r")
    ax.set_title("(a) Non-stationary 3-phase tracking (BA m=3, seed=42)")
    ax.legend(loc="lower right", fontsize=8.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): Scale invariance (dual axis)
    ax = axes[0, 1]
    scales = [r["scale_S"] for r in scale_rows]
    r_means = [r["local_r_mean"] for r in scale_rows]
    r_stds = [r["local_r_std"] for r in scale_rows]
    lv_means = [r["v6_abs_lv_mean"] for r in scale_rows]
    ax.errorbar(scales, r_means, yerr=r_stds, fmt="o-", color="#1f6feb", lw=2.0, capsize=3, label="V7 local_r (bandpass Pearson)")
    ax.set_xscale("log")
    ax.set_ylim(0.84, 1.02)
    ax.set_xlabel("Input signal amplitude scale S")
    ax.set_ylabel("Mean local_r", color="#1f6feb")
    ax.tick_params(axis="y", labelcolor="#1f6feb")
    ax.grid(alpha=0.25)

    ax2 = ax.twinx()
    ax2.plot(scales, lv_means, "s--", color="#c0392b", lw=1.8, label="V6 |lv| (linear drift)")
    ax2.set_yscale("log")
    ax2.set_ylabel("Mean |lv| (log scale)", color="#c0392b")
    ax2.tick_params(axis="y", labelcolor="#c0392b")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="lower right", fontsize=8.0, framealpha=0.94)
    ax.set_title("(b) Scale invariance of co-movement detector")

    # Panel (c): Dense BA entropy survival across m=1..20 (I = 0.0 & I = 0.5)
    ax = axes[1, 0]
    m_vals = sorted(set(r["m"] for r in dense_rows))
    for i_stim, ls, lw_v6, lw_v7 in [(0.5, "-", 1.9, 2.2), (0.0, "--", 1.7, 1.9)]:
        v6_h = [next(r["H_cont_mean"] for r in dense_rows if r["m"] == m and r["model"] == "V6_degree_linear" and r["I_stim"] == i_stim) for m in m_vals]
        v7_h = [next(r["H_cont_mean"] for r in dense_rows if r["m"] == m and r["model"] == "V7_homeostatic" and r["I_stim"] == i_stim) for m in m_vals]
        ax.plot(m_vals, v6_h, marker="s", ls=ls, color="#c0392b", lw=lw_v6, label=f"V6 deg-lin (I={i_stim})")
        ax.plot(m_vals, v7_h, marker="o", ls=ls, color="#1f6feb", lw=lw_v7, label=f"V7 homeo (I={i_stim})")

    excess_pts = [
        (r["m"], r["H_cont_mean"])
        for r in dense_rows
        if r["model"] == "V6_degree_linear" and r["bounded_frac"] < 1.0
    ]
    if excess_pts:
        ax.scatter(
            [p[0] for p in excess_pts],
            [p[1] for p in excess_pts],
            s=110,
            facecolors="none",
            edgecolors="#8e0000",
            linewidths=2.0,
            zorder=5,
            label="V6 |v| > 3.0 (Euler excess)",
        )
    ax.set_ylim(2.05, 4.50)
    ax.set_xlabel("Barabasi-Albert attachment parameter m")
    ax.set_ylabel("Mean continuous entropy H_cont (bits)")
    ax.set_title("(c) Dense-graph entropy survival across BA density m=1..20")
    ax.legend(loc="lower left", fontsize=7.8, framealpha=0.94, ncol=1)
    ax.grid(alpha=0.25)

    # Panel (d): r_target Pareto trade-off on BA_m3
    ax = axes[1, 1]
    rts = [r["r_target"] for r in pareto_rows]
    p2_sd = [r["P2_sd_x"] for r in pareto_rows]
    p1_h = [r["P1_H_cont"] for r in pareto_rows]
    du_12 = [r["delta_u_P1_P2"] for r in pareto_rows]
    ax.plot(rts, p2_sd, "o-", color="#c0392b", lw=2.0, label="P2 quiet dispersion sd_x (lower better)")
    ax.plot(rts, du_12, "^--", color="#2e8b57", lw=1.9, label="Recovery Delta_u(P1->P2) (higher better)")
    ax.set_ylim(0.29, 0.61)
    ax.set_xlabel("Homeostatic setpoint r_target")
    ax.set_ylabel("sd_x / Delta_u")
    ax.grid(alpha=0.25)

    ax3 = ax.twinx()
    ax3.plot(rts, p1_h, "s:", color="#1f6feb", lw=2.0, label="P1 active entropy H_cont (bits)")
    ax3.set_ylim(4.60, 4.735)
    ax3.set_ylabel("P1 H_cont (bits)", color="#1f6feb")
    ax3.tick_params(axis="y", labelcolor="#1f6feb")
    h1, l1 = ax.get_legend_handles_labels()
    h3, l3 = ax3.get_legend_handles_labels()
    ax.legend(h1 + h3, l1 + l3, loc="upper right", fontsize=7.8, framealpha=0.94)
    ax.set_title("(d) Homeostatic setpoint r_target Pareto frontier")

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p31_v7_homeostatic_benchmark.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv_rows(path: Path, float_cols: tuple[str, ...]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for row in rows:
        for col in float_cols:
            if col in row and row[col] != "":
                row[col] = float(row[col])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P31 V7 homeostatic benchmark suite")
    parser.add_argument(
        "--replot",
        action="store_true",
        help="Regenerate p31_v7_homeostatic_benchmark.png from existing CSVs + BA_m3 seed=42 trace",
    )
    args = parser.parse_args()

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    if args.replot:
        adj_42 = _make_topology("BA_m3", 42)
        trace_data: dict[str, np.ndarray] = {}
        for arm in ("v6_positive", "homeostatic_comove"):
            _, tr = _run_three_phase_v7(adj_42, arm, 42, record_trace=True)
            assert tr is not None
            trace_data[f"{arm}_t"] = tr["t"]
            trace_data[f"{arm}_u"] = tr["u_mean"]
            if arm == "homeostatic_comove":
                trace_data["comove_r"] = tr["local_r_mean"]
        scale_rows = _load_csv_rows(
            FIG_DIR / "p31_scale_invariance.csv",
            ("scale_S", "local_r_mean", "local_r_std", "v6_abs_lv_mean", "v6_abs_lv_std"),
        )
        dense_rows = _load_csv_rows(
            FIG_DIR / "p31_dense_survival.csv",
            ("m", "mean_deg", "k_harm", "lambda_max", "I_stim", "finite_frac", "bounded_frac", "v_max_abs_mean", "sd_x_mean", "H_cont_mean", "u_mean"),
        )
        pareto_rows = _load_csv_rows(
            FIG_DIR / "p31_rtarget_tradeoff.csv",
            ("r_target", "P1_u_mean", "P2_u_mean", "P3_u_mean", "P1_sync", "P1_H_cont", "P2_H_cont", "P3_H_cont", "P2_sd_x", "delta_u_P1_P2", "delta_u_P3_P2"),
        )
    else:
        _, trace_data = run_part1_topologies()
        scale_rows = run_part2_scale_invariance()
        dense_rows = run_part3_dense_survival()
        pareto_rows = run_part4_rtarget_tradeoff()

    png_path = make_figure(trace_data, scale_rows, dense_rows, pareto_rows)
    print(f"Benchmark complete. Figure saved to {png_path}")


if __name__ == "__main__":
    main()
