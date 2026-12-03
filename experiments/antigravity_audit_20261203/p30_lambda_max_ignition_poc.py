#!/usr/bin/env python3
"""
p30 — POC Theoreme analytique en lambda_max(L_norm) / bipartitude (Audit Antigravity, 2026-12-03).

POURQUOI
--------
En couplage attractif (w > 0), la stabilite du consensus est gouvernee par lambda_2.
En couplage REPULSIF (u > 0.5 -> w(u) < 0), le signe du Laplacien s'inverse :
l'instabilite de l'etat homogene (v*, w*) vers des oscillations auto-entretenues
(quand lambda_intrinsic = 0) est gouvernee par la PLUS GRANDE valeur propre du
Laplacien normalise L_tilde = I - D^-1 A, soit lambda_max(L_tilde) in [1, 2],
qui mesure la bipartitude du graphe (= 2 sur un graphe biparti).

Ce script confronte :
  1. La prediction analytique CONTINUE (bifurcation de Hopf : Tr(J(lambda_max, g)) = 0)
     et la prediction DISCRETE EULER (max|eig(I + dt * J(lambda_max, g))| = 1) ;
  2. La mesure deterministe par bissection (sigma_v = 0) sur 6 familles de graphes
     a degre strictement fixe (k = 6 et k = 4) ;
  3. Un balayage stochastique (sigma_v = 0.05, 10 graines) sur 4 familles k = 6.

SORTIES
-------
  - experiments/antigravity_audit_20261203/p30_deterministic_threshold.csv
  - experiments/antigravity_audit_20261203/p30_stochastic_sweep.csv
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, fsolve
from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402

DT = 0.05
A_FHN, B_FHN, EPS_FHN, ALPHA_FHN, CUB_FHN, TAU_PL = 0.7, 0.8, 0.08, 0.15, 5.0, 1000.0
U_FIXED = 0.99
W_COUP = float(np.tanh(np.pi * (0.5 - U_FIXED)) + 0.01)  # ~ -0.9036 < 0
SEEDS_STOCH = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def isolated_equilibrium_and_jacobian():
    def rhs(xy):
        v, w = xy
        dv = v - (v ** 3) / CUB_FHN - w - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        return [dv, dw]

    v_star, w_star = fsolve(rhs, [-1.3, -0.7])
    res = rhs([v_star, w_star])
    assert max(abs(res[0]), abs(res[1])) < 1e-12

    sech2 = 1.0 / (np.cosh(v_star) ** 2)
    a11 = 1.0 - (3.0 / CUB_FHN) * (v_star ** 2) - ALPHA_FHN * sech2
    a12 = -1.0
    a21 = EPS_FHN
    a22 = -EPS_FHN * B_FHN - 1.0 / TAU_PL
    J0 = np.array([[a11, a12], [a21, a22]], dtype=float)
    return float(v_star), float(w_star), J0


def analytical_thresholds(J0: np.ndarray, N: int, lmax: float) -> tuple[float, float]:
    c = (0.15 / np.sqrt(N)) * abs(W_COUP)
    tr0 = float(np.trace(J0))
    # 1. Continu (Hopf) : Tr(J0) + c * g * lmax = 0
    g_cont = -tr0 / (c * lmax)

    # 2. Discret Euler : max|eig(I + dt * J(lmax, g))| = 1
    def euler_excess(g: float) -> float:
        J = J0.copy()
        J[0, 0] += c * g * lmax
        M = np.eye(2) + DT * J
        return float(np.max(np.abs(np.linalg.eigvals(M))) - 1.0)

    g_euler = float(brentq(euler_excess, 0.1 * g_cont, 2.0 * g_cont))
    return g_cont, g_euler


def make_k_reg_bipartite(N: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    half = N // 2
    A = np.zeros((N, N), dtype=float)
    used = set()
    for _ in range(100):
        A.fill(0.0)
        used.clear()
        ok = True
        for _m in range(k):
            for _try in range(400):
                perm = rng.permutation(half)
                if all((i, int(perm[i])) not in used for i in range(half)):
                    for i in range(half):
                        j = int(perm[i])
                        used.add((i, j))
                        A[i, half + j] = 1.0
                        A[half + j, i] = 1.0
                    break
            else:
                ok = False
                break
        if ok:
            return A
    raise RuntimeError(f"Failed to build {k}-regular bipartite graph (N={N}, seed={seed})")


def make_cliques_k6() -> np.ndarray:
    N = 98
    A = np.zeros((N, N), dtype=float)
    for b in range(14):
        s = slice(b * 7, (b + 1) * 7)
        A[s, s] = 1.0 - np.eye(7)
    return A


def spectrum_norm_lap(A: np.ndarray) -> tuple[float, float, np.ndarray]:
    N = A.shape[0]
    deg = A.sum(axis=1)
    assert np.allclose(deg, deg[0]), "Ce script suppose des graphes k-reguliers"
    L_norm = np.eye(N) - A / deg[:, None]
    vals, vecs = eigh(L_norm)
    return float(vals[1]), float(vals[-1]), vecs[:, -1]


def run_det(A: np.ndarray, g: float, v_star: float, w_star: float, vmax_vec: np.ndarray,
            steps: int = 8000) -> float:
    N = A.shape[0]
    deg = A.sum(axis=1)
    L_norm = np.eye(N) - A / deg[:, None]
    D_eff = 0.15 / np.sqrt(N)

    v = v_star + 1e-3 * vmax_vec
    w = np.full(N, w_star)

    V_tail = []
    tail_start = steps - 1000
    for t in range(steps):
        lv = -g * (L_norm @ v)
        I_coup = D_eff * W_COUP * lv
        dv = v - (v ** 3) / CUB_FHN - w + I_coup - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * DT
        w = w + dw * DT
        if t >= tail_start:
            V_tail.append(v.copy())
    V_arr = np.asarray(V_tail)
    return float(V_arr.std(axis=0).mean())


def is_growing(A: np.ndarray, g: float, v_star: float, w_star: float, vmax_vec: np.ndarray,
               steps: int = 4000) -> bool:
    """Detecteur exact d'instabilite lineaire (croissance de l'amplitude en regime faible)."""
    N = A.shape[0]
    deg = A.sum(axis=1)
    L_norm = np.eye(N) - A / deg[:, None]
    D_eff = 0.15 / np.sqrt(N)
    v = v_star + 1e-5 * vmax_vec
    w = np.full(N, w_star)
    early, late = [], []
    for t in range(steps):
        lv = -g * (L_norm @ v)
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * DT
        w = w + dw * DT
        if 200 <= t < 1000:
            early.append(float(v.std()))
        if 3200 <= t < 4000:
            late.append(float(v.std()))
    return max(late) > max(early)


def bisect_onset(A: np.ndarray, v_star: float, w_star: float, vmax_vec: np.ndarray,
                 g_lo: float = 1.0, g_hi: float = 14.0, tol: float = 0.005) -> float:
    while (g_hi - g_lo) > tol:
        mid = 0.5 * (g_lo + g_hi)
        if is_growing(A, mid, v_star, w_star, vmax_vec):
            g_hi = mid
        else:
            g_lo = mid
    return 0.5 * (g_lo + g_hi)


def bisect_threshold(A: np.ndarray, v_star: float, w_star: float, vmax_vec: np.ndarray,
                     g_lo: float = 1.0, g_hi: float = 14.0, tol: float = 0.01) -> float:
    while (g_hi - g_lo) > tol:
        mid = 0.5 * (g_lo + g_hi)
        amp = run_det(A, mid, v_star, w_star, vmax_vec, steps=8000)
        if amp > 0.05:
            g_hi = mid
        else:
            g_lo = mid
    return 0.5 * (g_lo + g_hi)


def run_stoch(A: np.ndarray, g: float, seed: int, steps: int = 2000) -> tuple[float, float, float]:
    N = A.shape[0]
    deg = A.sum(axis=1)
    L_norm = np.eye(N) - A / deg[:, None]
    D_eff = 0.15 / np.sqrt(N)
    rng = np.random.RandomState(seed)

    v = np.zeros(N)
    w = np.zeros(N)
    sq = np.sqrt(DT)
    V_tail = []
    tail_start = int(steps * 0.75)
    for t in range(steps):
        lv = -g * (L_norm @ v)
        eta = rng.normal(0.0, 0.05, N) / sq
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v) + eta
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * DT
        w = w + dw * DT
        if t >= tail_start:
            V_tail.append(v.copy())
    V_arr = np.asarray(V_tail)
    amp_t = float(V_arr.std(axis=0).mean())
    v_std_x = float(V_arr.std(axis=1).mean())
    h_cont = float(np.mean([calculate_continuous_entropy(x) for x in V_arr[::10]]))
    return amp_t, v_std_x, h_cont


def main() -> int:
    t0 = time.time()
    v_star, w_star, J0 = isolated_equilibrium_and_jacobian()
    print("=" * 98)
    print(f"CELLULE FHN ISOLEE : v*={v_star:.6f}, w*={w_star:.6f}, Tr(J0)={np.trace(J0):.6f}, w_coup(0.99)={W_COUP:.6f}")
    print("=" * 98)

    # --- PARTIE 1 : Test deterministe par bissection ---
    graph_specs = []
    for s in range(5):
        graph_specs.append(("Bipartite_k6", 6, s, make_k_reg_bipartite(100, 6, s)))
    for s in range(5):
        graph_specs.append(("RandomReg_k6", 6, s, nx.to_numpy_array(nx.random_regular_graph(6, 100, seed=s), dtype=float)))
    graph_specs.append(("Ring_k6", 6, 0, nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.0), dtype=float)))
    graph_specs.append(("Cliques7_k6", 6, 0, make_cliques_k6()))
    for s in range(3):
        graph_specs.append(("Bipartite_k4", 4, s, make_k_reg_bipartite(100, 4, s)))
    graph_specs.append(("Ring_k4", 4, 0, nx.to_numpy_array(nx.watts_strogatz_graph(100, 4, 0.0), dtype=float)))

    det_rows = []
    print("\nPARTIE 1 — Bissection deterministe (sigma_v=0) vs prediction analytique")
    print(f"  {'Famille':<14} {'N':>3} {'k':>2} {'l2':>7} {'lmax':>6} | {'g_cont':>6} {'g_eul':>6} {'g_ons':>6} {'g_amp':>6} | {'err_ons':>8} {'err_cont':>8}")
    for fam, k, idx, A in graph_specs:
        N = A.shape[0]
        l2, lmax, vmax_vec = spectrum_norm_lap(A)
        g_cont, g_eul = analytical_thresholds(J0, N, lmax)
        g_ons = bisect_onset(A, v_star, w_star, vmax_vec)
        g_amp = bisect_threshold(A, v_star, w_star, vmax_vec)
        err_ons_eul = (g_ons - g_eul) / g_eul * 100.0
        err_ons_cont = (g_ons - g_cont) / g_cont * 100.0
        det_rows.append({
            "family": fam,
            "N": N,
            "k": k,
            "graph_idx": idx,
            "lambda2_norm": l2,
            "lambda_max_norm": lmax,
            "g_crit_cont": g_cont,
            "g_crit_euler": g_eul,
            "g_crit_onset": g_ons,
            "g_crit_amp005_T8k": g_amp,
            "rel_err_onset_euler_pct": err_ons_eul,
            "rel_err_onset_cont_pct": err_ons_cont,
        })
        print(f"  {fam:<14} {N:3d} {k:2d} {l2:+7.3f} {lmax:6.3f} | {g_cont:6.3f} {g_eul:6.3f} {g_ons:6.3f} {g_amp:6.3f} | {err_ons_eul:+7.2f}% {err_ons_cont:+7.2f}%")

    write_csv(HERE / "p30_deterministic_threshold.csv", det_rows)
    rho_lmax, p_lmax = spearmanr([r["lambda_max_norm"] for r in det_rows], [r["g_crit_onset"] for r in det_rows])
    rho_l2, p_l2 = spearmanr([r["lambda2_norm"] for r in det_rows], [r["g_crit_onset"] for r in det_rows])
    max_abs_eul = max(abs(r["rel_err_onset_euler_pct"]) for r in det_rows)
    print(f"\n  Spearman(lambda_max, g_crit_onset) = {rho_lmax:+.4f} (p={p_lmax:.2e}) | "
          f"Spearman(lambda2, g_crit_onset) = {rho_l2:+.4f} (p={p_l2:.2e}) | max|err_onset_vs_euler| = {max_abs_eul:.3f}%")

    # --- PARTIE 2 : Balayage stochastique sur les 4 familles k=6 ---
    stoch_families = [
        ("Bipartite_k6", make_k_reg_bipartite(100, 6, 42)),
        ("RandomReg_k6", nx.to_numpy_array(nx.random_regular_graph(6, 100, seed=42), dtype=float)),
        ("Ring_k6", nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.0), dtype=float)),
        ("Cliques7_k6", make_cliques_k6()),
    ]
    stoch_rows = []
    print("\nPARTIE 2 — Balayage stochastique (k=6, sigma_v=0.05, 10 graines, lam_int=0, u=0.99)")
    for fam, A in stoch_families:
        l2, lmax, _ = spectrum_norm_lap(A)
        g_cont, g_eul = analytical_thresholds(J0, A.shape[0], lmax)
        for g in (2.0, 4.0, 6.0, 8.0, 10.0, 12.0):
            res = [run_stoch(A, g, s) for s in SEEDS_STOCH]
            amps = [r[0] for r in res]
            stds = [r[1] for r in res]
            hs = [r[2] for r in res]
            stoch_rows.append({
                "family": fam,
                "N": A.shape[0],
                "lambda2_norm": l2,
                "lambda_max_norm": lmax,
                "g_crit_euler": g_eul,
                "gain_g": g,
                "amp_t_mean": float(np.mean(amps)),
                "amp_t_std": float(np.std(amps, ddof=1)),
                "v_std_x_mean": float(np.mean(stds)),
                "H_cont_mean": float(np.mean(hs)),
                "n_seeds": len(SEEDS_STOCH),
            })
        sub = [r for r in stoch_rows if r["family"] == fam]
        print(f"  {fam:<14} (lmax={lmax:.3f}, g_eul={g_eul:.2f}): " +
              "  ".join(f"g={r['gain_g']:g}->amp={r['amp_t_mean']:.2f}" for r in sub))

    write_csv(HERE / "p30_stochastic_sweep.csv", stoch_rows)
    print("\n  Correlations inter-familles (k=6) :")
    for g in (4.0, 6.0, 8.0, 10.0):
        sub = [r for r in stoch_rows if r["gain_g"] == g]
        rlm, _ = spearmanr([r["lambda_max_norm"] for r in sub], [r["amp_t_mean"] for r in sub])
        rl2, _ = spearmanr([r["lambda2_norm"] for r in sub], [r["amp_t_mean"] for r in sub])
        print(f"    g={g:4.1f}: Spearman(lambda_max, amp_t) = {rlm:+.3f} | Spearman(lambda2, amp_t) = {rl2:+.3f}")

    print(f"\n[OK] p30 termine en {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
