#!/usr/bin/env python3
"""
p28 — Dissection de la « dead zone » et de k_harm ≈ 6 (Audit Antigravity, 2026-12-03).

OBJECTIF
--------
Tester rigoureusement sur 10 graines et graphes figes (rewire_threshold=999.0)
les mecanismes decouverts dans topology.py et dynamics.py :
  1. Identite algebrique exacte : en mode 'degree_linear', scale_factors * deg = k_harm.
  2. Anatomie BA & role de la pompe dw_learning (lambda_intrinsic = 0.05 vs 0.0).
  3. Plan factoriel 2x2 Gain vs Degre (vrai moyennage g*(v_bar - v) sans facteur k_harm).
  4. Dissection de l'experience d5 de Fable (anneau k=8, N=100/200/400) : role de 1/sqrt(N)
     vs lambda_intrinsic.
  5. Impact sur l'ablation centrale FULL vs FROZEN_LOW (code actuel vs Eq. 6 litterale).

SORTIES (dans experiments/antigravity_audit_20261203/)
------------------------------------------------------
  - p28_algebra.csv
  - p28_dissection_ba.csv
  - p28_dissection_2x2.csv
  - p28_dissection_d5.csv
  - p28_dissection_ablation.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FIGURES = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

from mem4ristor.core import Mem4Network  # noqa: E402
from mem4ristor.metrics import (  # noqa: E402
    calculate_cognitive_entropy,
    calculate_continuous_entropy,
    calculate_pairwise_synchrony,
)

SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]
STEPS = 3000
TAIL_START = int(STEPS * 0.75)
DEAD_THRESHOLD = 0.10


def write_csv(path: Path, rows: list[dict]) -> None:
    targets = [path]
    fig_path = FIGURES / path.name
    if fig_path != path:
        targets.append(fig_path)
    for out_path in targets:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            for r in rows:
                w.writerow({
                    k: (f"{v:.8g}" if isinstance(v, float) else v)
                    for k, v in r.items()
                })


def part1_algebra() -> list[dict]:
    print("=" * 90)
    print("PARTIE 1 — Identite algebrique : scale_factors * deg == k_harm (degree_linear)")
    print("=" * 90)
    rows = []
    specs = [(f"BA_m{m}", nx.barabasi_albert_graph(100, m, seed=42)) for m in (1, 2, 3, 5, 8, 10)]
    # Garantir graphe ER connexe (deg >= 1)
    G_er = nx.erdos_renyi_graph(100, 0.06, seed=42)
    while not nx.is_connected(G_er):
        G_er = nx.erdos_renyi_graph(100, 0.06, seed=43)
    specs.append(("ER_p006", G_er))

    for name, G in specs:
        adj = nx.to_numpy_array(G, dtype=float)
        deg = adj.sum(axis=1)
        k_harm = float(1.0 / np.mean(1.0 / np.maximum(deg, 1.0)))
        net = Mem4Network(
            size=10,
            adjacency_matrix=adj,
            coupling_norm="degree_linear",
            cold_start=True,
            rewire_threshold=999.0,
            seed=42,
        )
        D = float(net.model.cfg["coupling"]["D"])
        scale_factors = (net.node_weights * D) / (D / np.sqrt(net.N))
        max_err = float(np.max(np.abs(scale_factors * deg - k_harm)))
        assert max_err < 1e-13, f"Ecart algebrique inattendu sur {name}: {max_err}"
        rows.append({
            "graph": name,
            "N": int(net.N),
            "k_mean": float(deg.mean()),
            "k_harm": k_harm,
            "max_abs_err": max_err,
        })
        print(f"  {name:<10} N={net.N}  k_mean={deg.mean():6.2f}  k_harm={k_harm:7.4f}  max_err={max_err:.3e}")
    write_csv(HERE / "p28_algebra.csv", rows)
    return rows


def run_endogenous(adj: np.ndarray, seed: int, norm: str = "degree_linear",
                   gain_g: float | None = None, lam: float = 0.05,
                   fixed_deff: float | None = None) -> dict:
    N = adj.shape[0]
    deg = adj.sum(axis=1)
    k_harm = float(1.0 / np.mean(1.0 / np.maximum(deg, 1.0)))
    net = Mem4Network(
        size=int(np.sqrt(N)),
        heretic_ratio=0.15,
        seed=seed,
        adjacency_matrix=adj,
        coupling_norm=norm,
        cold_start=True,
        rewire_threshold=999.0,
    )
    net.model.lambda_intrinsic = lam
    if fixed_deff is not None:
        net.model.D_eff = fixed_deff
    if gain_g is not None:
        net.L = np.diag(np.full(N, float(gain_g))) - (adj / np.maximum(deg, 1.0)[:, None]) * float(gain_g)

    V = []
    for t in range(STEPS):
        net.step(I_stimulus=0.0)
        if t >= TAIL_START:
            V.append(net.v.copy())
    V_arr = np.asarray(V)
    h_cog = float(calculate_cognitive_entropy(net.v))
    h_cont = float(np.mean([calculate_continuous_entropy(x) for x in V_arr[::10]]))
    return {
        "k_harm": k_harm,
        "dead": int(h_cog < DEAD_THRESHOLD),
        "h_cog": h_cog,
        "h_cont": h_cont,
        "v_mean": float(V_arr.mean()),
        "v_std_x": float(V_arr.std(axis=1).mean()),
        "w_mean": float(net.model.w.mean()),
        "u_mean": float(net.model.u.mean()),
        "amp_t": float(V_arr.std(axis=0).mean()),
    }


def part2_ba_dissection() -> list[dict]:
    print("\n" + "=" * 90)
    print("PARTIE 2 — Anatomie BA & role de lambda_intrinsic (N=100, I=0, 10 graines, fige)")
    print("=" * 90)
    rows = []
    for lam in (0.05, 0.0):
        print(f"\n  [lambda_intrinsic = {lam}]")
        print(f"  {'m':>3} {'k_harm':>7} {'dead':>6} {'H_cog':>7} {'H_cont':>7} {'v_mean':>8} {'v_std_x':>8} {'w_mean':>8} {'u_mean':>7} {'amp_t':>7}")
        for m in (1, 2, 3, 4, 5, 6, 8, 10):
            res = []
            for s in SEEDS:
                adj = nx.to_numpy_array(nx.barabasi_albert_graph(100, m, seed=s), dtype=float)
                res.append(run_endogenous(adj, s, norm="degree_linear", lam=lam))
            row = {
                "lambda_intrinsic": lam,
                "m": m,
                "k_harm_mean": float(np.mean([r["k_harm"] for r in res])),
                "dead_frac": float(np.mean([r["dead"] for r in res])),
                "H_cog_mean": float(np.mean([r["h_cog"] for r in res])),
                "H_cont_mean": float(np.mean([r["h_cont"] for r in res])),
                "v_mean": float(np.mean([r["v_mean"] for r in res])),
                "v_std_x": float(np.mean([r["v_std_x"] for r in res])),
                "w_mean": float(np.mean([r["w_mean"] for r in res])),
                "u_mean": float(np.mean([r["u_mean"] for r in res])),
                "amp_t_mean": float(np.mean([r["amp_t"] for r in res])),
                "n_seeds": len(res),
            }
            rows.append(row)
            print(f"  {m:3d} {row['k_harm_mean']:7.2f} {row['dead_frac']*100:5.1f}% {row['H_cog_mean']:7.3f} "
                  f"{row['H_cont_mean']:7.3f} {row['v_mean']:+8.3f} {row['v_std_x']:8.3f} "
                  f"{row['w_mean']:+8.3f} {row['u_mean']:7.3f} {row['amp_t_mean']:7.3f}")
    write_csv(HERE / "p28_dissection_ba.csv", rows)
    return rows


def part3_2x2_factorial() -> list[dict]:
    print("\n" + "=" * 90)
    print("PARTIE 3 — Plan factoriel 2x2 Gain vs Degre (vrai moyennage g*(v_bar - v), 10 graines)")
    print("=" * 90)
    rows = []

    def summarize(arm: str, param: int, g: float, res: list[dict]) -> dict:
        row = {
            "arm": arm,
            "param_k_or_m": param,
            "gain_g": float(g),
            "k_harm_mean": float(np.mean([r["k_harm"] for r in res])),
            "dead_frac": float(np.mean([r["dead"] for r in res])),
            "H_cog_mean": float(np.mean([r["h_cog"] for r in res])),
            "H_cont_mean": float(np.mean([r["h_cont"] for r in res])),
            "v_mean": float(np.mean([r["v_mean"] for r in res])),
            "w_mean": float(np.mean([r["w_mean"] for r in res])),
            "u_mean": float(np.mean([r["u_mean"] for r in res])),
            "amp_t_mean": float(np.mean([r["amp_t"] for r in res])),
            "n_seeds": len(res),
        }
        print(f"  {arm:<24} p={param:2d} g={g:4.1f} k_harm={row['k_harm_mean']:5.2f} | "
              f"dead={row['dead_frac']*100:5.1f}% H_cog={row['H_cog_mean']:.3f} H_cont={row['H_cont_mean']:.2f} "
              f"v={row['v_mean']:+.2f} w={row['w_mean']:+.2f} u={row['u_mean']:.3f} amp_t={row['amp_t_mean']:.3f}")
        return row

    print("\n  [Bras A : sweep_degree_fixed_gain (RR, g=4.0, k=4..40)]")
    for k in (4, 6, 8, 10, 16, 24, 40):
        res = [run_endogenous(nx.to_numpy_array(nx.random_regular_graph(k, 100, seed=s), dtype=float),
                              s, norm="uniform", gain_g=4.0, lam=0.05) for s in SEEDS]
        rows.append(summarize("sweep_degree_fixed_gain", k, 4.0, res))

    print("\n  [Bras B : sweep_gain_fixed_degree (RR, k=4, g=2..15)]")
    for g in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0):
        res = [run_endogenous(nx.to_numpy_array(nx.random_regular_graph(4, 100, seed=s), dtype=float),
                              s, norm="uniform", gain_g=g, lam=0.05) for s in SEEDS]
        rows.append(summarize("sweep_gain_fixed_degree", 4, g, res))

    for g, arm_name in ((1.0, "ba_true_mean_g1"), (4.0, "ba_true_mean_g4")):
        print(f"\n  [Bras C : {arm_name} (BA, g={g}, m=1..25)]")
        for m in (1, 2, 3, 5, 8, 10, 15, 25):
            res = [run_endogenous(nx.to_numpy_array(nx.barabasi_albert_graph(100, m, seed=s), dtype=float),
                                  s, norm="uniform", gain_g=g, lam=0.05) for s in SEEDS]
            rows.append(summarize(arm_name, m, g, res))

    write_csv(HERE / "p28_dissection_2x2.csv", rows)
    return rows


def part4_d5_dissection() -> list[dict]:
    print("\n" + "=" * 90)
    print("PARTIE 4 — Dissection de d5 (anneau k=8, N=100/200/400, 10 graines, fige)")
    print("=" * 90)
    rows = []
    modes = [
        ("default_code", 0.05, None),
        ("fixed_Deff", 0.05, 0.015),
        ("no_plasticity", 0.0, None),
    ]
    for mode_name, lam, fixed_deff in modes:
        print(f"\n  [{mode_name}]")
        for Nn in (100, 200, 400):
            adj = nx.to_numpy_array(nx.watts_strogatz_graph(Nn, 8, 0.0, seed=42), dtype=float)
            res = [run_endogenous(adj, s, norm="degree_linear", lam=lam, fixed_deff=fixed_deff)
                   for s in SEEDS]
            row = {
                "mode": mode_name,
                "N": Nn,
                "dead_frac": float(np.mean([r["dead"] for r in res])),
                "H_cog_mean": float(np.mean([r["h_cog"] for r in res])),
                "H_cont_mean": float(np.mean([r["h_cont"] for r in res])),
                "v_mean": float(np.mean([r["v_mean"] for r in res])),
                "w_mean": float(np.mean([r["w_mean"] for r in res])),
                "u_mean": float(np.mean([r["u_mean"] for r in res])),
                "amp_t_mean": float(np.mean([r["amp_t"] for r in res])),
                "n_seeds": len(res),
            }
            rows.append(row)
            print(f"    N={Nn:3d}: dead={row['dead_frac']*100:5.1f}%  H_cog={row['H_cog_mean']:.3f}  "
                  f"H_cont={row['H_cont_mean']:.2f}  v={row['v_mean']:+.2f}  w={row['w_mean']:+.2f}  "
                  f"u={row['u_mean']:.3f}  amp_t={row['amp_t_mean']:.3f}")
    write_csv(HERE / "p28_dissection_d5.csv", rows)
    return rows


def part5_ablation() -> list[dict]:
    print("\n" + "=" * 90)
    print("PARTIE 5 — Ablation centrale (BA m=3, N=100, I=0.5, 10 graines 0..9, cold_start=False)")
    print("=" * 90)
    rows = []
    variants = [
        ("current_code_lam005", "degree_linear", None, 0.05),
        ("current_code_lam000", "degree_linear", None, 0.00),
        ("true_Eq6_g1_lam005", "uniform", 1.0, 0.05),
        ("true_Eq6_g4_lam005", "uniform", 4.0, 0.05),
        ("true_Eq6_g4_lam000", "uniform", 4.0, 0.00),
    ]
    abl_seeds = list(range(10))
    for vname, cnorm, g, lam in variants:
        for arm in ("FULL", "FROZEN_LOW"):
            syncs, hs, us = [], [], []
            for s in abl_seeds:
                adj = nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=s), dtype=float)
                deg = adj.sum(axis=1)
                net = Mem4Network(
                    size=10,
                    heretic_ratio=0.15,
                    seed=s,
                    adjacency_matrix=adj,
                    coupling_norm=cnorm,
                    cold_start=False,
                    rewire_threshold=999.0,
                )
                net.model.lambda_intrinsic = lam
                if g is not None:
                    net.L = np.diag(np.full(100, g)) - (adj / deg[:, None]) * g
                if arm == "FROZEN_LOW":
                    net.model.cfg["doubt"]["epsilon_u"] = 0.0
                    net.model.cfg["doubt"]["tau_u"] = 1e12
                    net.model.u = np.full(100, 0.05)

                snaps = []
                for t in range(STEPS):
                    net.step(I_stimulus=0.5)
                    if t % 10 == 0:
                        snaps.append(net.v.copy())
                vh = np.asarray(snaps)
                vt = vh[int(len(vh) * 0.75):]
                syncs.append(calculate_pairwise_synchrony(vt))
                hs.append(float(np.mean([calculate_continuous_entropy(x) for x in vt])))
                us.append(float(net.model.u.mean()))
            row = {
                "variant": vname,
                "arm": arm,
                "sync_mean": float(np.mean(syncs)),
                "sync_std": float(np.std(syncs, ddof=1)),
                "H_cont_mean": float(np.mean(hs)),
                "u_final_mean": float(np.mean(us)),
                "n_seeds": len(abl_seeds),
            }
            rows.append(row)
        r_full, r_froz = rows[-2], rows[-1]
        print(f"  {vname:<22} | FULL: sync={r_full['sync_mean']:+.4f}+/-{r_full['sync_std']:.4f} H={r_full['H_cont_mean']:.2f} u={r_full['u_final_mean']:.3f} | "
              f"FROZEN_LOW: sync={r_froz['sync_mean']:+.4f}+/-{r_froz['sync_std']:.4f} H={r_froz['H_cont_mean']:.2f}")
    write_csv(HERE / "p28_dissection_ablation.csv", rows)
    return rows


def main() -> int:
    t0 = time.time()
    part1_algebra()
    part2_ba_dissection()
    part3_2x2_factorial()
    part4_d5_dissection()
    part5_ablation()
    print(f"\n[OK] p28 termine en {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
