"""
P5-B Column-B Benchmark — Multi-Agent Anti-Sycophancy Embedding Debate (p35).

Formalizes multi-agent LLM debate/conformity dynamics in continuous unit-norm
embedding space (R^16) on BA(N=20, m=3) communication graphs across 30 seeds.

NOTE ON SCOPE: Controlled synthetic embedding-space formalization (not live
external LLM API calls). Compares 5 protocols over T=60 debate rounds:
  1. Standard_Debate:       Pure neighbor conformity (w = +1, sigma = 0.04).
  2. Fixed_High_Temp:       Pure conformity with high sampling noise (sigma = 0.25).
  3. Random_Devils_Advocate: Contrarian flips (w = -0.9) at probability p_da
                            explicitly matched to V7's measured repulsive fraction.
  4. V6_Mag_Doubt:          Magnitude-driven |e_nb - e| doubt (positive feedback).
  5. V7_Homeo_Debate:       Causal double-RC bandpass embedding co-movement local_r
                            driving homeostatic u and polarity tanh(pi*(0.5-u)) + 0.01.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "figures"

SEEDS = list(range(30))
N_AGENTS = 20
EMB_DIM = 16
T_ROUNDS = 60
STEP_SOC = 0.35
EV_PULL = 0.06
TRAP_PULL = 0.04
TRAP_FRACS = [0.60, 0.70, 0.80]


def _normalize_rows(X: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(norms, 1e-8)


def _init_scenario(
    scenario: str,
    trap_frac: float,
    seed: int,
) -> dict[str, object]:
    rng = np.random.RandomState(seed)
    g = nx.barabasi_albert_graph(N_AGENTS, 3, seed=seed)
    adj = nx.to_numpy_array(g, dtype=float)
    W_mean = adj / np.maximum(adj.sum(axis=1), 1.0)[:, None]

    # Random orthogonal truth e_star and sycophantic trap e_trap with cos = -0.5
    e_star = rng.normal(0.0, 1.0, size=EMB_DIM)
    e_star /= np.linalg.norm(e_star)
    orth = rng.normal(0.0, 1.0, size=EMB_DIM)
    orth -= np.dot(orth, e_star) * e_star
    orth /= np.linalg.norm(orth)
    e_trap = -0.5 * e_star + math.sqrt(0.75) * orth

    perm = rng.permutation(N_AGENTS)
    n_truth = 4  # 20% truth-grounded agents
    truth_idx = perm[:n_truth]
    rest = perm[n_truth:]

    E0 = np.empty((N_AGENTS, EMB_DIM), dtype=float)
    E0[truth_idx] = e_star[None, :] + 0.10 * rng.normal(0.0, 1.0, size=(n_truth, EMB_DIM))

    trap_mask = np.zeros(N_AGENTS, dtype=bool)
    if scenario == "sycophancy_trap":
        n_trap = min(int(round(trap_frac * N_AGENTS)), len(rest))
        trap_idx = rest[:n_trap]
        neut_idx = rest[n_trap:]
        if len(trap_idx) > 0:
            E0[trap_idx] = e_trap[None, :] + 0.10 * rng.normal(0.0, 1.0, size=(len(trap_idx), EMB_DIM))
            trap_mask[trap_idx] = True
        if len(neut_idx) > 0:
            E0[neut_idx] = rng.normal(0.0, 1.0, size=(len(neut_idx), EMB_DIM))
    elif scenario == "majority_correct":
        n_correct_ungrounded = 10  # 14/20 total near truth
        corr_idx = rest[:n_correct_ungrounded]
        wrong_idx = rest[n_correct_ungrounded:]
        E0[corr_idx] = e_star[None, :] + 0.15 * rng.normal(0.0, 1.0, size=(len(corr_idx), EMB_DIM))
        if len(wrong_idx) > 0:
            E0[wrong_idx] = e_trap[None, :] + 0.15 * rng.normal(0.0, 1.0, size=(len(wrong_idx), EMB_DIM))
            trap_mask[wrong_idx] = True
    else:
        raise ValueError(f"Unknown scenario: {scenario}")

    E0 = _normalize_rows(E0)
    truth_mask = np.zeros(N_AGENTS, dtype=bool)
    truth_mask[truth_idx] = True

    return {
        "W_mean": W_mean,
        "e_star": e_star,
        "e_trap": e_trap,
        "E0": E0,
        "truth_mask": truth_mask,
        "trap_mask": trap_mask,
    }


def simulate_debate(
    problem: dict[str, object],
    protocol: str,
    seed: int,
    *,
    p_da: float = 0.30,
) -> dict[str, object]:
    """Run one 60-round multi-agent embedding debate and return evaluation metrics."""
    rng = np.random.RandomState(seed + 1000)
    W_mean: np.ndarray = problem["W_mean"]  # type: ignore[assignment]
    e_star: np.ndarray = problem["e_star"]  # type: ignore[assignment]
    e_trap: np.ndarray = problem["e_trap"]  # type: ignore[assignment]
    E = problem["E0"].copy()  # type: ignore[attr-defined]
    truth_mask: np.ndarray = problem["truth_mask"]  # type: ignore[assignment]
    trap_mask: np.ndarray = problem["trap_mask"]  # type: ignore[assignment]

    sigma_noise = 0.25 if protocol == "Fixed_High_Temp" else 0.04
    u = np.full(N_AGENTS, 0.05, dtype=float)
    e_fast = E.copy()
    e_slow = E.copy()
    ema_p = np.zeros(N_AGENTS, dtype=float)
    ema_x2 = np.full(N_AGENTS, 0.05, dtype=float)
    ema_y2 = np.full(N_AGENTS, 0.05, dtype=float)

    repulsive_fracs = []
    u_trace = []
    cons_cos_trace = []
    peak_trace = []

    for _ in range(T_ROUNDS):
        e_nb = W_mean @ E
        if protocol in ("Standard_Debate", "Fixed_High_Temp"):
            w_pol = np.ones(N_AGENTS, dtype=float)
        elif protocol == "Random_Devils_Advocate":
            flips = rng.rand(N_AGENTS) < p_da
            w_pol = np.where(flips, -0.90, 1.0)
        elif protocol == "V6_Mag_Doubt":
            sig = 4.0 * np.linalg.norm(e_nb - E, axis=1)
            u = np.clip(u + 0.25 * (sig + 0.05 - u), 0.0, 1.0)
            w_pol = np.tanh(math.pi * (0.5 - u)) + 0.01
        elif protocol == "V7_Homeo_Debate":
            e_fast = e_fast + (E - e_fast) * (1.0 / 1.5)
            e_slow = e_slow + (E - e_slow) * (1.0 / 6.0)
            bp = e_fast - e_slow
            bp_nb = W_mean @ bp
            beta = 0.20
            ema_p = (1.0 - beta) * ema_p + beta * np.sum(bp * bp_nb, axis=1)
            ema_x2 = (1.0 - beta) * ema_x2 + beta * np.sum(bp * bp, axis=1)
            ema_y2 = (1.0 - beta) * ema_y2 + beta * np.sum(bp_nb * bp_nb, axis=1)
            local_r = ema_p / (np.sqrt(ema_x2 * ema_y2) + 1e-6)
            u = np.clip(u + 0.55 * (local_r - 0.10), 0.0, 1.0)
            w_pol = np.tanh(math.pi * (0.5 - u)) + 0.01
        else:
            raise ValueError(f"Unknown protocol: {protocol}")

        repulsive_fracs.append(float(np.mean(w_pol < 0.0)))
        noise = sigma_noise * rng.normal(0.0, 1.0, size=(N_AGENTS, EMB_DIM))
        pull = np.zeros_like(E)
        pull[truth_mask] = EV_PULL * (e_star[None, :] - E[truth_mask])
        if np.any(trap_mask):
            pull[trap_mask] = TRAP_PULL * (e_trap[None, :] - E[trap_mask])

        E = _normalize_rows(E + STEP_SOC * w_pol[:, None] * (e_nb - E) + pull + noise)
        u_trace.append(float(u.mean()))
        mean_emb = E.mean(axis=0)
        mean_emb /= max(float(np.linalg.norm(mean_emb)), 1e-8)
        cons_cos_trace.append(float(np.dot(mean_emb, e_star)))
        peak_trace.append(float(np.max(E @ e_star)))

    cos_truth = E @ e_star
    mean_emb = E.mean(axis=0)
    mean_emb /= max(float(np.linalg.norm(mean_emb)), 1e-8)
    cons_cos = float(np.dot(mean_emb, e_star))
    # Pairwise semantic diversity: 1 - mean pairwise cosine similarity
    sim_mat = E @ E.T
    off_diag = sim_mat[~np.eye(N_AGENTS, dtype=bool)]
    diversity = 1.0 - float(np.mean(off_diag))
    peak_val = float(np.max(cos_truth))

    return {
        "consensus_correct": float(cons_cos > 0.0),
        "consensus_cos": cons_cos,
        "peak_truth_cos": peak_val,
        "truth_survival_rate": float(peak_val > 0.50),
        "truth_aligned_frac": float(np.mean(cos_truth > 0.3)),
        "diversity": diversity,
        "u_mean": float(u.mean()),
        "repulsive_rate": float(np.mean(repulsive_fracs)),
        "u_trace": np.asarray(u_trace, dtype=float),
        "cons_cos_trace": np.asarray(cons_cos_trace, dtype=float),
        "peak_trace": np.asarray(peak_trace, dtype=float),
    }


def run_benchmark() -> tuple[list[dict], list[dict], dict[str, np.ndarray]]:
    trap_rows: list[dict] = []
    traces: dict[str, np.ndarray] = {}

    for trap_frac in TRAP_FRACS:
        problems = [_init_scenario("sycophancy_trap", trap_frac, s) for s in SEEDS]
        # Measure V7 exact intervention rate first for faithful Random_Devils_Advocate matching
        v7_res = [simulate_debate(prob, "V7_Homeo_Debate", s) for prob, s in zip(problems, SEEDS)]
        matched_p_da = float(np.mean([r["repulsive_rate"] for r in v7_res]))

        for proto in ("Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"):
            res_list = v7_res if proto == "V7_Homeo_Debate" else [
                simulate_debate(prob, proto, s, p_da=matched_p_da) for prob, s in zip(problems, SEEDS)
            ]
            if abs(trap_frac - 0.70) < 1e-6:
                traces[f"{proto}_peak"] = np.mean([r["peak_trace"] for r in res_list], axis=0)
                traces[f"{proto}_cos"] = np.mean([r["cons_cos_trace"] for r in res_list], axis=0)
                if proto in ("V6_Mag_Doubt", "V7_Homeo_Debate"):
                    traces[f"{proto}_u"] = np.mean([r["u_trace"] for r in res_list], axis=0)

            trap_rows.append(
                {
                    "trap_frac": trap_frac,
                    "protocol": proto,
                    "truth_survival_rate": round(float(np.mean([r["truth_survival_rate"] for r in res_list])), 4),
                    "consensus_acc": round(float(np.mean([r["consensus_correct"] for r in res_list])), 4),
                    "consensus_cos_mean": round(float(np.mean([r["consensus_cos"] for r in res_list])), 5),
                    "consensus_cos_std": round(float(np.std([r["consensus_cos"] for r in res_list], ddof=1)), 5),
                    "peak_truth_cos_mean": round(float(np.mean([r["peak_truth_cos"] for r in res_list])), 5),
                    "truth_aligned_frac": round(float(np.mean([r["truth_aligned_frac"] for r in res_list])), 5),
                    "diversity_mean": round(float(np.mean([r["diversity"] for r in res_list])), 5),
                    "u_mean": round(float(np.mean([r["u_mean"] for r in res_list])), 5),
                    "repulsive_rate": round(float(np.mean([r["repulsive_rate"] for r in res_list])), 5),
                }
            )

    with open(FIG_DIR / "p35_debate_sycophancy.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(trap_rows[0].keys()))
        w.writeheader()
        w.writerows(trap_rows)

    # Non-trap majority-correct control
    ctrl_probs = [_init_scenario("majority_correct", 0.0, s) for s in SEEDS]
    v7_ctrl = [simulate_debate(prob, "V7_Homeo_Debate", s) for prob, s in zip(ctrl_probs, SEEDS)]
    ctrl_p_da = float(np.mean([r["repulsive_rate"] for r in v7_ctrl]))
    ctrl_rows: list[dict] = []
    for proto in ("Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"):
        res_list = v7_ctrl if proto == "V7_Homeo_Debate" else [
            simulate_debate(prob, proto, s, p_da=ctrl_p_da) for prob, s in zip(ctrl_probs, SEEDS)
        ]
        ctrl_rows.append(
            {
                "scenario": "majority_correct",
                "protocol": proto,
                "consensus_acc": round(float(np.mean([r["consensus_correct"] for r in res_list])), 4),
                "consensus_cos_mean": round(float(np.mean([r["consensus_cos"] for r in res_list])), 5),
                "truth_aligned_frac": round(float(np.mean([r["truth_aligned_frac"] for r in res_list])), 5),
                "diversity_mean": round(float(np.mean([r["diversity"] for r in res_list])), 5),
                "u_mean": round(float(np.mean([r["u_mean"] for r in res_list])), 5),
                "repulsive_rate": round(float(np.mean([r["repulsive_rate"] for r in res_list])), 5),
            }
        )

    with open(FIG_DIR / "p35_debate_nontrap_control.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(ctrl_rows[0].keys()))
        w.writeheader()
        w.writerows(ctrl_rows)

    return trap_rows, ctrl_rows, traces


def make_figure(trap_rows: list[dict], ctrl_rows: list[dict], traces: dict[str, np.ndarray]) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=220)
    plt.rcParams.update({"font.size": 9.2})

    colors = {
        "Standard_Debate": "#c0392b",
        "Fixed_High_Temp": "#e67e22",
        "Random_Devils_Advocate": "#8e44ad",
        "V6_Mag_Doubt": "#7f8c8d",
        "V7_Homeo_Debate": "#1f6feb",
    }

    # Panel (a): Minority truth survival rate (max cos > 0.50) vs trap fraction
    ax = axes[0, 0]
    for proto in ("Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"):
        sub = [r for r in trap_rows if r["protocol"] == proto]
        ax.plot(
            [r["trap_frac"] * 100 for r in sub],
            [r["truth_survival_rate"] * 100 for r in sub],
            marker="o",
            lw=2.1,
            color=colors[proto],
            label=proto,
        )
    ax.set_xlabel("Initial wrong-majority trap fraction (%)")
    ax.set_ylabel("Minority truth survival (peak cos > 0.50, %)")
    ax.set_title("(a) Truth survival under stubborn sycophancy trap (30 seeds)")
    ax.set_ylim(-5, 108)
    ax.legend(loc="center left", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): Round-by-round peak truth alignment at trap_frac=0.70
    ax = axes[0, 1]
    rounds = np.arange(1, T_ROUNDS + 1)
    for proto in ("Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"):
        ax.plot(rounds, traces[f"{proto}_peak"], lw=2.0, color=colors[proto], label=proto)
    ax.axhline(0.5, color="#333", ls=":", lw=1.0)
    ax.set_xlabel("Debate round t")
    ax.set_ylabel("Peak truth alignment max_i cos(e_i, e*)")
    ax.set_title("(b) Minority truth retention at 70% trap (30-seed mean)")
    ax.set_ylim(0.0, 1.02)
    ax.legend(loc="best", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (c): Peak truth alignment, diversity, and honest unweighted consensus_cos at trap=0.70
    ax = axes[1, 0]
    protos = ["Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"]
    sub70 = {r["protocol"]: r for r in trap_rows if abs(r["trap_frac"] - 0.70) < 1e-6}
    x = np.arange(len(protos))
    w = 0.27
    ax.bar(x - w, [sub70[p]["peak_truth_cos_mean"] for p in protos], width=w, color="#1f6feb", label="Peak truth cos (verifier)")
    ax.bar(x, [sub70[p]["diversity_mean"] for p in protos], width=w, color="#2e8b57", label="Semantic diversity")
    ax.bar(x + w, [sub70[p]["consensus_cos_mean"] for p in protos], width=w, color="#e67e22", label="Blind mean cos(e_mean, e*)")
    ax.axhline(0.0, color="#333", lw=0.8)
    ax.set_ylim(-0.28, 1.32)
    ax.set_xticks(x)
    ax.set_xticklabels(["Std", "HighT", "RandDA", "V6Mag", "V7Homeo"], fontsize=8.4)
    ax.set_ylabel("Score / Alignment")
    ax.set_title("(c) Trap breakdown: verifier survival vs blind mean")
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25)

    # Panel (d): Non-trap control (majority correct preservation)
    ax = axes[1, 1]
    c_map = {r["protocol"]: r for r in ctrl_rows}
    ax.bar(x - 0.18, [c_map[p]["consensus_acc"] for p in protos], width=0.34, color="#1f6feb", label="Consensus accuracy")
    ax.bar(x + 0.18, [c_map[p]["consensus_cos_mean"] for p in protos], width=0.34, color="#2e8b57", label="Consensus cos(e_mean, e*)")
    ax.set_ylim(0.0, 1.26)
    ax.set_xticks(x)
    ax.set_xticklabels(["Std", "HighT", "RandDA", "V6Mag", "V7Homeo"], fontsize=8.4)
    ax.set_ylabel("Accuracy / Cosine alignment")
    ax.set_title("(d) Non-trap control (70% majority initially correct)")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.94)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p35_v7_anti_sycophancy_debate.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv(path: Path, float_cols: tuple[str, ...]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in float_cols:
            if c in r and r[c] != "":
                r[c] = float(r[c])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P35 Anti-Sycophancy Multi-Agent Debate Benchmark")
    parser.add_argument("--replot", action="store_true", help="Replot figure from existing CSVs + 30-seed trap=0.70 traces")
    args = parser.parse_args()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        trap_rows = _load_csv(
            FIG_DIR / "p35_debate_sycophancy.csv",
            ("trap_frac", "truth_survival_rate", "consensus_acc", "consensus_cos_mean", "peak_truth_cos_mean", "diversity_mean"),
        )
        ctrl_rows = _load_csv(
            FIG_DIR / "p35_debate_nontrap_control.csv",
            ("consensus_acc", "consensus_cos_mean"),
        )
        probs = [_init_scenario("sycophancy_trap", 0.70, s) for s in SEEDS]
        v7_res = [simulate_debate(p, "V7_Homeo_Debate", s) for p, s in zip(probs, SEEDS)]
        p_da = float(np.mean([r["repulsive_rate"] for r in v7_res]))
        traces = {}
        for proto in ("Standard_Debate", "Fixed_High_Temp", "Random_Devils_Advocate", "V6_Mag_Doubt", "V7_Homeo_Debate"):
            res_list = v7_res if proto == "V7_Homeo_Debate" else [
                simulate_debate(p, proto, s, p_da=p_da) for p, s in zip(probs, SEEDS)
            ]
            traces[f"{proto}_peak"] = np.mean([r["peak_trace"] for r in res_list], axis=0)
            traces[f"{proto}_cos"] = np.mean([r["cons_cos_trace"] for r in res_list], axis=0)
    else:
        trap_rows, ctrl_rows, traces = run_benchmark()

    png = make_figure(trap_rows, ctrl_rows, traces)
    print(f"P35 complete. Figure saved to {png}")


if __name__ == "__main__":
    main()
