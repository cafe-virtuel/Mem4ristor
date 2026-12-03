#!/usr/bin/env python3
"""
p30_lambda_max_theorem.py — Verification complete du theoreme analytique en
lambda_max(L_tilde) pour l'instabilite oscillatoire par couplage repulsif (P2).

GENERALISATION & VALIDATIONS
--------------------------
1. Graphes reguliers ET fortement heterogenes (Star K_{1,99}, BA m=1..8, ER, WS,
   Random-Regular, Bipartite, Ring, Cliques7) — 25 graphes :
   - Exactitude spectrale par similitude L_tilde = D^-1/2 L_sym D^1/2
   - Formule fermee d'Euler discret sigma_Euler(dt) vs brentq (< 1e-12) et vs bissection (< 0.05%)
   - Periode d'oscillation Neimark-Sacker T_NS vs mesure directe en regime faible
2. Validation directe sur le moteur reel V6 Mem4Network(coupling_norm='degree_linear')
   sur 14 graphes (sans modifier src/mem4ristor/) : taux de croissance gamma_meas vs gamma_theory
   et critere d'ignition Pi(G) = k_harm * lambda_max(L_tilde) > Pi_crit.
3. Convergence en pas de temps dt in {0.005, 0.01, 0.02, 0.05, 0.10} vers la limite continue Hopf.
4. Comportement stochastique (sigma_v = 0.05, 10 graines, u fige vs u dynamique).
5. Figure de synthese 2x2 haute resolution : figures/p30_lambda_max_theorem.png.

SORTIES (dans figures/)
-----------------------
  - figures/p30_theorem_graphs.csv
  - figures/p30_theorem_v6_real.csv
  - figures/p30_theorem_dt_scaling.csv
  - figures/p30_theorem_stochastic.csv
  - figures/p30_lambda_max_theorem.png
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
from scipy.linalg import eigh, eigvalsh  # noqa: E402
from scipy.optimize import brentq, fsolve  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8", errors="replace")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FIGURES = ROOT / "figures"
sys.path.insert(0, str(ROOT / "src"))

from mem4ristor.core import Mem4Network  # noqa: E402
from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402

A_FHN = 0.7
B_FHN = 0.8
EPS_FHN = 0.08
ALPHA_FHN = 0.15
CUB_FHN = 5.0
TAU_PL = 1000.0
D_COUP = 0.15
DELTA_LEAK = 0.01
U_FIXED = 0.99
W_COUP = float(np.tanh(np.pi * (0.5 - U_FIXED)) + DELTA_LEAK)  # < 0
DT_DEFAULT = 0.05
SEEDS_STOCH = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})


def isolated_equilibrium_and_jacobian() -> tuple[float, float, np.ndarray]:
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
    assert EPS_FHN > a22 ** 2, "Condition Hopf-avant-Turing non verifiee"
    return float(v_star), float(w_star), J0


def closed_form_thresholds(J0: np.ndarray, N: int, lmax: float, dt: float = DT_DEFAULT) -> dict[str, float]:
    """Formules analytiques fermees (Hopf continu + Euler discret Neimark-Sacker)."""
    kappa = (D_COUP / np.sqrt(N)) * abs(W_COUP)
    tr0 = float(np.trace(J0))
    det0 = float(np.linalg.det(J0))
    a22 = float(J0[1, 1])

    sigma_hopf = -tr0
    omega_hopf = float(np.sqrt(EPS_FHN - a22 ** 2))
    g_cont = sigma_hopf / (kappa * lmax)

    sigma_euler = (-tr0 - dt * det0) / (1.0 + dt * a22)
    g_euler = sigma_euler / (kappa * lmax)

    cos_theta = 1.0 - (dt ** 2 * (EPS_FHN - a22 ** 2)) / (2.0 * (1.0 + dt * a22))
    theta_ns = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    t_ns_steps = float(2.0 * np.pi / theta_ns)

    # Verification brentq contre le rayon spectral exact de (I + dt J)
    def euler_excess(g: float) -> float:
        J = J0.copy()
        J[0, 0] += kappa * g * lmax
        M = np.eye(2) + dt * J
        return float(np.max(np.abs(np.linalg.eigvals(M))) - 1.0)

    g_brentq = float(brentq(euler_excess, 0.2 * g_euler, 1.8 * g_euler, xtol=1e-15, rtol=1e-14))
    assert abs(g_euler - g_brentq) < 1e-11, f"Ecart formule fermee vs brentq: {abs(g_euler - g_brentq)}"

    return {
        "kappa": kappa,
        "sigma_hopf": sigma_hopf,
        "sigma_euler": sigma_euler,
        "g_cont": g_cont,
        "g_euler": g_euler,
        "omega_hopf": omega_hopf,
        "theta_ns": theta_ns,
        "T_NS_steps": t_ns_steps,
        "pi_crit": sigma_euler / kappa,
    }


def normalized_laplacian_spectral(A: np.ndarray) -> dict[str, object]:
    """Calcul exact via similitude symetrique L_sym = I - D^-1/2 A D^-1/2."""
    deg = A.sum(axis=1)
    assert np.all(deg >= 1.0), "Graphe avec noeud isole non supporte"
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    d_sqrt = np.sqrt(deg)

    L_tilde = np.eye(len(deg)) - A / deg[:, None]
    L_sym = np.eye(len(deg)) - (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    vals, qvecs = eigh(L_sym)

    # Similitude : L_tilde et L_sym doivent avoir exactement le meme spectre reel
    vals_raw = np.sort(np.real(np.linalg.eigvals(L_tilde)))
    assert np.max(np.abs(vals - vals_raw)) < 1e-11
    assert np.max(np.abs(np.imag(np.linalg.eigvals(L_tilde)))) < 1e-12

    q_max = qvecs[:, -1]
    phi_max = d_inv_sqrt * q_max
    psi_max = d_sqrt * q_max  # <psi_max, phi_max> = <q_max, q_max> = 1
    assert abs(float(psi_max @ phi_max) - 1.0) < 1e-12
    assert float(np.max(np.abs(L_tilde @ phi_max - vals[-1] * phi_max))) < 1e-11
    assert float(np.max(np.abs(psi_max @ L_tilde - vals[-1] * psi_max))) < 1e-11

    # Normaliser la perturbation initiale pour que max|v_pert| = 1
    scale = float(np.max(np.abs(phi_max)))
    phi_unit = phi_max / scale
    psi_unit = psi_max * scale  # conserve <psi_unit, phi_unit> = 1

    return {
        "L_tilde": L_tilde,
        "deg": deg,
        "k_mean": float(deg.mean()),
        "k_harm": float(1.0 / np.mean(1.0 / deg)),
        "deg_min": int(deg.min()),
        "deg_max": int(deg.max()),
        "lambda2": float(vals[1]),
        "lambda_max": float(vals[-1]),
        "phi_unit": phi_unit,
        "psi_unit": psi_unit,
    }


def make_k_reg_bipartite(N: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    half = N // 2
    A = np.zeros((N, N), dtype=float)
    used: set[tuple[int, int]] = set()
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
    raise RuntimeError(f"Echec construction graphe biparti ({N}, {k}, {seed})")


def make_cliques_k6() -> np.ndarray:
    N = 98
    A = np.zeros((N, N), dtype=float)
    for b in range(14):
        s = slice(b * 7, (b + 1) * 7)
        A[s, s] = 1.0 - np.eye(7)
    return A


def make_connected_er(N: int, p: float, seed: int) -> np.ndarray:
    s = seed
    while True:
        G = nx.erdos_renyi_graph(N, p, seed=s)
        if nx.is_connected(G):
            return nx.to_numpy_array(G, dtype=float)
        s += 1


def mode_2d_left_eigvec(J0: np.ndarray, kappa: float, g: float, lmax: float, dt: float) -> np.ndarray:
    J = J0.copy()
    J[0, 0] += kappa * g * lmax
    M = np.eye(2) + dt * J
    vals, vecs = np.linalg.eig(M.T)
    idx = int(np.argmax(np.abs(vals)))
    return vecs[:, idx]


def measure_growth_fixed_gain(
    L_tilde: np.ndarray,
    phi_unit: np.ndarray,
    psi_unit: np.ndarray,
    J0: np.ndarray,
    kappa: float,
    lmax: float,
    g: float,
    v_star: float,
    w_star: float,
    dt: float = DT_DEFAULT,
    total_time: float = 20.0,
) -> float:
    """Mesure exacte du taux de croissance par pas sur la projection biorthogonale 2D."""
    steps = int(round(total_time / dt))
    t1 = max(2, int(round(2.5 / dt)))
    t2 = steps - 2
    N = L_tilde.shape[0]
    D_eff = D_COUP / np.sqrt(N)
    u_left = mode_2d_left_eigvec(J0, kappa, g, lmax, dt)

    v = v_star + 1e-6 * phi_unit
    w = np.full(N, w_star, dtype=float)
    c1 = c2 = None
    for t in range(steps):
        lv = -g * (L_tilde @ v)
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * dt
        w = w + dw * dt
        if t == t1 or t == t2:
            z = np.array([float(psi_unit @ (v - v_star)), float(psi_unit @ (w - w_star))], dtype=float)
            amp = abs(complex(u_left @ z))
            if t == t1:
                c1 = amp
            else:
                c2 = amp
    return float(np.log(max(c2, 1e-300) / max(c1, 1e-300)) / (t2 - t1))


def bisect_exact_onset(
    L_tilde: np.ndarray,
    phi_unit: np.ndarray,
    psi_unit: np.ndarray,
    J0: np.ndarray,
    kappa: float,
    lmax: float,
    g_guess: float,
    v_star: float,
    w_star: float,
    dt: float = DT_DEFAULT,
    tol: float = 1e-4,
) -> float:
    g_lo = 0.85 * g_guess
    g_hi = 1.15 * g_guess
    while (g_hi - g_lo) > tol:
        mid = 0.5 * (g_lo + g_hi)
        gamma = measure_growth_fixed_gain(L_tilde, phi_unit, psi_unit, J0, kappa, lmax, mid, v_star, w_star, dt=dt)
        if gamma > 0.0:
            g_hi = mid
        else:
            g_lo = mid
    return 0.5 * (g_lo + g_hi)


def measure_period_steps(
    L_tilde: np.ndarray,
    phi_unit: np.ndarray,
    psi_unit: np.ndarray,
    g: float,
    v_star: float,
    w_star: float,
    dt: float = DT_DEFAULT,
    steps: int = 3000,
) -> float:
    N = L_tilde.shape[0]
    D_eff = D_COUP / np.sqrt(N)
    v = v_star + 1e-4 * phi_unit
    w = np.full(N, w_star, dtype=float)
    proj = np.empty(steps, dtype=float)
    for t in range(steps):
        lv = -g * (L_tilde @ v)
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * dt
        w = w + dw * dt
        proj[t] = float(psi_unit @ (v - v_star))
    # Passages montants par zero sur [steps//3 :] avec interpolation lineaire sous-pas
    start = steps // 3
    crossings = []
    for t in range(start + 1, steps):
        x0, x1 = proj[t - 1], proj[t]
        if x0 <= 0.0 < x1:
            crossings.append((t - 1) - x0 / (x1 - x0))
    assert len(crossings) >= 2, f"Moins de 2 passages par zero ({len(crossings)})"
    return float(np.mean(np.diff(crossings)))


def build_part1_graphs() -> list[tuple[str, bool, int, np.ndarray]]:
    """Construit exactement 25 graphes (11 reguliers + 14 heterogenes)."""
    specs: list[tuple[str, bool, int, np.ndarray]] = []
    # Reguliers (11)
    for s in range(2):
        specs.append(("Bipartite_k6", False, s, make_k_reg_bipartite(100, 6, s)))
    for s in range(2):
        specs.append(("Bipartite_k4", False, s, make_k_reg_bipartite(100, 4, s)))
    for s in range(2):
        specs.append(("RandomReg_k6", False, s, nx.to_numpy_array(nx.random_regular_graph(6, 100, seed=s), dtype=float)))
    for s in range(2):
        specs.append(("RandomReg_k4", False, s, nx.to_numpy_array(nx.random_regular_graph(4, 100, seed=s), dtype=float)))
    specs.append(("Ring_k6", False, 0, nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.0, seed=0), dtype=float)))
    specs.append(("Ring_k4", False, 0, nx.to_numpy_array(nx.watts_strogatz_graph(100, 4, 0.0, seed=0), dtype=float)))
    specs.append(("Cliques7_k6", False, 0, make_cliques_k6()))

    # Heterogenes (14)
    specs.append(("Star_N100", True, 0, nx.to_numpy_array(nx.star_graph(99), dtype=float)))
    for s in range(2):
        specs.append(("BA_m1", True, s, nx.to_numpy_array(nx.barabasi_albert_graph(100, 1, seed=s), dtype=float)))
    for s in range(2):
        specs.append(("BA_m2", True, s, nx.to_numpy_array(nx.barabasi_albert_graph(100, 2, seed=s), dtype=float)))
    for s in range(2):
        specs.append(("BA_m3", True, s, nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=s), dtype=float)))
    for s in range(2):
        specs.append(("BA_m5", True, s, nx.to_numpy_array(nx.barabasi_albert_graph(100, 5, seed=s), dtype=float)))
    specs.append(("BA_m8", True, 0, nx.to_numpy_array(nx.barabasi_albert_graph(100, 8, seed=0), dtype=float)))
    specs.append(("ER_p006", True, 42, make_connected_er(100, 0.06, 42)))
    specs.append(("ER_p012", True, 42, make_connected_er(100, 0.12, 42)))
    specs.append(("WS_k6_p01", True, 42, nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.1, seed=42), dtype=float)))
    specs.append(("WS_k6_p05", True, 42, nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.5, seed=42), dtype=float)))
    assert len(specs) == 25
    return specs


def part1_theorem_graphs(v_star: float, w_star: float, J0: np.ndarray) -> list[dict]:
    print("=" * 108)
    print("PARTIE 1 — Generalisation sur 25 graphes reguliers + heterogenes (Hopf & Euler discret)")
    print("=" * 108)
    rows = []
    for fam, het, idx, A in build_part1_graphs():
        N = A.shape[0]
        sp = normalized_laplacian_spectral(A)
        lmax = float(sp["lambda_max"])
        th = closed_form_thresholds(J0, N, lmax, dt=DT_DEFAULT)
        g_ons = bisect_exact_onset(
            sp["L_tilde"], sp["phi_unit"], sp["psi_unit"], J0,
            th["kappa"], lmax, th["g_euler"], v_star, w_star, dt=DT_DEFAULT,
        )
        t_meas = measure_period_steps(
            sp["L_tilde"], sp["phi_unit"], sp["psi_unit"],
            1.01 * th["g_euler"], v_star, w_star, dt=DT_DEFAULT, steps=3000,
        )
        rel_eul = (g_ons - th["g_euler"]) / th["g_euler"] * 100.0
        rel_per = (t_meas - th["T_NS_steps"]) / th["T_NS_steps"] * 100.0
        rows.append({
            "family": fam,
            "is_heterogeneous": int(het),
            "graph_idx": idx,
            "N": N,
            "deg_min": sp["deg_min"],
            "deg_max": sp["deg_max"],
            "k_mean": sp["k_mean"],
            "k_harm": sp["k_harm"],
            "lambda2_norm": sp["lambda2"],
            "lambda_max_norm": lmax,
            "g_crit_cont": th["g_cont"],
            "g_crit_euler": th["g_euler"],
            "g_onset": g_ons,
            "rel_err_euler_pct": rel_eul,
            "T_NS_steps": th["T_NS_steps"],
            "T_meas_steps": t_meas,
            "rel_err_period_pct": rel_per,
        })
        tag = "HET" if het else "REG"
        print(f"  [{tag}] {fam:<13} deg=[{sp['deg_min']:2d},{sp['deg_max']:2d}] l2={sp['lambda2']:.3f} "
              f"lmax={lmax:.4f} | g_eul={th['g_euler']:.4f} g_ons={g_ons:.4f} ({rel_eul:+.3f}%) | "
              f"T_NS={th['T_NS_steps']:.2f} T_m={t_meas:.2f} ({rel_per:+.3f}%)")

    write_csv(FIGURES / "p30_theorem_graphs.csv", rows)
    max_err = max(abs(r["rel_err_euler_pct"]) for r in rows)
    max_per_err = max(abs(r["rel_err_period_pct"]) for r in rows)
    rho_lmax, p_lmax = spearmanr(
        [round(float(r["lambda_max_norm"]), 6) for r in rows],
        [round(float(r["g_onset"]), 4) for r in rows],
    )
    rho_l2, p_l2 = spearmanr(
        [round(float(r["lambda2_norm"]), 6) for r in rows],
        [round(float(r["g_onset"]), 4) for r in rows],
    )
    print(f"\n  max|err_euler| = {max_err:.4f}% | max|err_period| = {max_per_err:.4f}% | "
          f"Spearman(lmax, g_ons)={rho_lmax:+.4f} (p={p_lmax:.2e}) | "
          f"Spearman(l2, g_ons)={rho_l2:+.4f} (p={p_l2:.2e})")
    assert max_err < 0.05, f"Erreur Euler > 0.05%: {max_err}"
    return rows


def part2_real_v6_mem4network(v_star: float, w_star: float, J0: np.ndarray) -> list[dict]:
    print("\n" + "=" * 108)
    print("PARTIE 2 — Validation directe sur Mem4Network(coupling_norm='degree_linear') reel (14 graphes)")
    print("=" * 108)
    specs = [
        ("Star_N100", nx.to_numpy_array(nx.star_graph(99), dtype=float)),
        ("BA_m1", nx.to_numpy_array(nx.barabasi_albert_graph(100, 1, seed=42), dtype=float)),
        ("BA_m2", nx.to_numpy_array(nx.barabasi_albert_graph(100, 2, seed=42), dtype=float)),
        ("BA_m3", nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=42), dtype=float)),
        ("BA_m4", nx.to_numpy_array(nx.barabasi_albert_graph(100, 4, seed=42), dtype=float)),
        ("BA_m5", nx.to_numpy_array(nx.barabasi_albert_graph(100, 5, seed=42), dtype=float)),
        ("BA_m6", nx.to_numpy_array(nx.barabasi_albert_graph(100, 6, seed=42), dtype=float)),
        ("BA_m8", nx.to_numpy_array(nx.barabasi_albert_graph(100, 8, seed=42), dtype=float)),
        ("Ring_k4", nx.to_numpy_array(nx.watts_strogatz_graph(100, 4, 0.0, seed=42), dtype=float)),
        ("Ring_k6", nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.0, seed=42), dtype=float)),
        ("Ring_k8", nx.to_numpy_array(nx.watts_strogatz_graph(100, 8, 0.0, seed=42), dtype=float)),
        ("RandomReg_k4", nx.to_numpy_array(nx.random_regular_graph(4, 100, seed=42), dtype=float)),
        ("RandomReg_k6", nx.to_numpy_array(nx.random_regular_graph(6, 100, seed=42), dtype=float)),
        ("Bipartite_k4", make_k_reg_bipartite(100, 4, 42)),
    ]
    assert len(specs) == 14
    rows = []
    for name, A in specs:
        N = A.shape[0]
        sp = normalized_laplacian_spectral(A)
        lmax = float(sp["lambda_max"])
        k_harm = float(sp["k_harm"])
        th = closed_form_thresholds(J0, N, lmax, dt=DT_DEFAULT)
        pi_val = k_harm * lmax
        pi_crit = th["pi_crit"]

        # Prediction theorique du taux de croissance par pas pour g = k_harm
        kappa = th["kappa"]
        u_left = mode_2d_left_eigvec(J0, kappa, k_harm, lmax, DT_DEFAULT)
        J_mode = J0.copy()
        J_mode[0, 0] += kappa * pi_val
        M_mode = np.eye(2) + DT_DEFAULT * J_mode
        gamma_theory = float(np.log(np.max(np.abs(np.linalg.eigvals(M_mode)))))

        # Simulation reelle via Mem4Network
        net = Mem4Network(
            size=10,
            adjacency_matrix=A,
            coupling_norm="degree_linear",
            rewire_threshold=999.0,
            cold_start=False,
            seed=42,
        )
        net.model.lambda_intrinsic = 0.0
        net.model.cfg["noise"]["sigma_v"] = 0.0
        net.model.cfg["doubt"]["epsilon_u"] = 0.0
        net.model.u = np.full(N, U_FIXED, dtype=float)
        net.model.v = v_star + 1e-6 * sp["phi_unit"]
        net.model.w = np.full(N, w_star, dtype=float)

        c50 = c350 = None
        for t in range(400):
            net.step(I_stimulus=0.0)
            if t == 50 or t == 350:
                z = np.array([
                    float(sp["psi_unit"] @ (net.model.v - v_star)),
                    float(sp["psi_unit"] @ (net.model.w - w_star)),
                ], dtype=float)
                amp = abs(complex(u_left @ z))
                if t == 50:
                    c50 = amp
                else:
                    c350 = amp
        gamma_meas = float(np.log(max(c350, 1e-300) / max(c50, 1e-300)) / 300.0)
        err = abs(gamma_meas - gamma_theory)
        sign_ok = int((gamma_meas > 0.0) == (pi_val > pi_crit))
        assert err < 1e-5, f"Ecart gamma sur {name}: {err}"
        assert sign_ok == 1, f"Desaccord signe sur {name}: Pi={pi_val:.4f}, Pi_crit={pi_crit:.4f}, gamma={gamma_meas}"

        rows.append({
            "graph": name,
            "N": N,
            "k_harm": k_harm,
            "lambda_max_norm": lmax,
            "Pi": pi_val,
            "Pi_crit": pi_crit,
            "gamma_theory": gamma_theory,
            "gamma_meas": gamma_meas,
            "abs_err_gamma": err,
            "predicted_active": int(pi_val > pi_crit),
            "measured_active": int(gamma_meas > 0.0),
            "sign_match": sign_ok,
        })
        state = "ACTIF" if gamma_meas > 0 else "CALME"
        print(f"  {name:<14} k_harm={k_harm:6.3f} lmax={lmax:.4f} Pi={pi_val:6.3f} (crit {pi_crit:.3f}) | "
              f"gamma_th={gamma_theory:+.6f} gamma_m={gamma_meas:+.6f} |err|={err:.2e} -> {state}")

    write_csv(FIGURES / "p30_theorem_v6_real.csv", rows)
    print(f"\n  Accord signe = {sum(r['sign_match'] for r in rows)}/{len(rows)} | "
          f"max|gamma_meas - gamma_theory| = {max(r['abs_err_gamma'] for r in rows):.3e}")
    return rows


def part3_dt_scaling(v_star: float, w_star: float, J0: np.ndarray) -> list[dict]:
    print("\n" + "=" * 108)
    print("PARTIE 3 — Convergence en pas de temps dt -> 0 vers la limite continue de Hopf")
    print("=" * 108)
    targets = [
        ("BA_m3", nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=42), dtype=float)),
        ("Bipartite_k6", make_k_reg_bipartite(100, 6, 42)),
    ]
    dts = [0.005, 0.01, 0.02, 0.05, 0.10]
    rows = []
    for name, A in targets:
        N = A.shape[0]
        sp = normalized_laplacian_spectral(A)
        lmax = float(sp["lambda_max"])
        for dt in dts:
            th = closed_form_thresholds(J0, N, lmax, dt=dt)
            g_ons = bisect_exact_onset(
                sp["L_tilde"], sp["phi_unit"], sp["psi_unit"], J0,
                th["kappa"], lmax, th["g_euler"], v_star, w_star, dt=dt, tol=1e-4,
            )
            rel_eul = (g_ons - th["g_euler"]) / th["g_euler"] * 100.0
            rel_cont = (g_ons - th["g_cont"]) / th["g_cont"] * 100.0
            assert abs(rel_eul) < 0.05, f"Ecart dt={dt} sur {name}: {rel_eul}%"
            rows.append({
                "graph": name,
                "dt": dt,
                "lambda_max_norm": lmax,
                "g_crit_cont": th["g_cont"],
                "g_crit_euler": th["g_euler"],
                "g_onset": g_ons,
                "rel_err_euler_pct": rel_eul,
                "rel_err_cont_pct": rel_cont,
            })
            print(f"  {name:<14} dt={dt:5.3f} | g_cont={th['g_cont']:.4f} g_eul={th['g_euler']:.4f} "
                  f"g_ons={g_ons:.4f} | err_eul={rel_eul:+.3f}% err_cont={rel_cont:+.2f}%")

    write_csv(FIGURES / "p30_theorem_dt_scaling.csv", rows)
    return rows


def part4_stochastic_verification(J0: np.ndarray) -> list[dict]:
    print("\n" + "=" * 108)
    print("PARTIE 4 — Verification stochastique (sigma_v = 0.05, 10 graines, lam=0, I=0)")
    print("=" * 108)
    graphs = [
        ("Bipartite_k6", make_k_reg_bipartite(100, 6, 42)),
        ("RandomReg_k6", nx.to_numpy_array(nx.random_regular_graph(6, 100, seed=42), dtype=float)),
        ("Ring_k6", nx.to_numpy_array(nx.watts_strogatz_graph(100, 6, 0.0, seed=42), dtype=float)),
        ("Cliques7_k6", make_cliques_k6()),
        ("BA_m2", nx.to_numpy_array(nx.barabasi_albert_graph(100, 2, seed=42), dtype=float)),
        ("BA_m5", nx.to_numpy_array(nx.barabasi_albert_graph(100, 5, seed=42), dtype=float)),
    ]
    gains = [3.0, 4.0, 5.0, 6.0, 8.0]
    steps = 2000
    tail_start = int(steps * 0.75)
    sq = np.sqrt(DT_DEFAULT)
    rows = []

    for mode in ("u_pinned_099", "u_dynamic"):
        print(f"\n  [Mode: {mode}]")
        for gname, A in graphs:
            N = A.shape[0]
            sp = normalized_laplacian_spectral(A)
            th = closed_form_thresholds(J0, N, float(sp["lambda_max"]), dt=DT_DEFAULT)
            D_eff = D_COUP / np.sqrt(N)
            for g in gains:
                amps, hcs, us = [], [], []
                for seed in SEEDS_STOCH:
                    rng = np.random.RandomState(seed)
                    v = np.zeros(N, dtype=float)
                    w = np.zeros(N, dtype=float)
                    u = np.full(N, U_FIXED if mode == "u_pinned_099" else 0.05, dtype=float)
                    V_tail = []
                    for t in range(steps):
                        lv = -g * (sp["L_tilde"] @ v)
                        uf = np.tanh(np.pi * (0.5 - u)) + DELTA_LEAK
                        eta = rng.normal(0.0, 0.05, N) / sq
                        dv = v - (v ** 3) / CUB_FHN - w + D_eff * uf * lv - ALPHA_FHN * np.tanh(v) + eta
                        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
                        v = v + dv * DT_DEFAULT
                        w = w + dw * DT_DEFAULT
                        if mode == "u_dynamic":
                            sig = np.abs(lv)
                            eps_ad = 0.02 * np.clip(1.0 + 2.0 * np.clip(sig, 0.0, 100.0), 1.0, 5.0)
                            du = (eps_ad * (sig + 0.05 - u)) / 10.0
                            u = np.clip(u + du * DT_DEFAULT, 0.0, 1.0)
                        if t >= tail_start:
                            V_tail.append(v.copy())
                    V_arr = np.asarray(V_tail)
                    amps.append(float(V_arr.std(axis=0).mean()))
                    hcs.append(float(np.mean([calculate_continuous_entropy(x) for x in V_arr[::10]])))
                    us.append(float(u.mean()))
                row = {
                    "mode": mode,
                    "graph": gname,
                    "N": N,
                    "lambda2_norm": sp["lambda2"],
                    "lambda_max_norm": sp["lambda_max"],
                    "g_crit_euler": th["g_euler"],
                    "g": g,
                    "g_over_gcrit": g / th["g_euler"],
                    "amp_t_mean": float(np.mean(amps)),
                    "H_cont_mean": float(np.mean(hcs)),
                    "u_final_mean": float(np.mean(us)),
                    "n_seeds": len(SEEDS_STOCH),
                }
                rows.append(row)
                print(f"    {gname:<13} (g_crit={th['g_euler']:.2f}) g={g:.1f} ({g/th['g_euler']:.2f}x) -> "
                      f"amp_t={row['amp_t_mean']:.3f} H_cont={row['H_cont_mean']:.2f} u={row['u_final_mean']:.3f}")

    write_csv(FIGURES / "p30_theorem_stochastic.csv", rows)
    return rows


def make_figure(part1: list[dict], part2: list[dict], part3: list[dict], J0: np.ndarray) -> None:
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "figure.titlesize": 13,
    })
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 9.4))

    # --- Panel (a): g_onset vs lambda_max(L_tilde) + courbe fermee ---
    ax = axes[0, 0]
    reg = [r for r in part1 if r["is_heterogeneous"] == 0]
    het = [r for r in part1 if r["is_heterogeneous"] == 1]
    lmax_grid = np.linspace(1.10, 2.05, 200)
    kappa100 = (D_COUP / np.sqrt(100)) * abs(W_COUP)
    sigma_eul = closed_form_thresholds(J0, 100, 2.0, DT_DEFAULT)["sigma_euler"]
    sigma_hopf = closed_form_thresholds(J0, 100, 2.0, DT_DEFAULT)["sigma_hopf"]

    ax.plot(lmax_grid, sigma_eul / (kappa100 * lmax_grid), "-", color="#1f4e78", lw=2.2,
            label=r"Discrete Euler $g_{\mathrm{Euler}}(\lambda_{\max})$ ($\Delta t=0.05$)")
    ax.plot(lmax_grid, sigma_hopf / (kappa100 * lmax_grid), "--", color="#7f7f7f", lw=1.4,
            label=r"Continuous Hopf $g_{\mathrm{cont}}(\lambda_{\max})$")
    ax.scatter([r["lambda_max_norm"] for r in reg], [r["g_onset"] for r in reg],
               s=55, c="#2b8cbe", edgecolor="k", lw=0.7, zorder=4, label="Regular graphs ($N=98$–$100$)")
    ax.scatter([r["lambda_max_norm"] for r in het], [r["g_onset"] for r in het],
               s=65, marker="^", c="#d95f02", edgecolor="k", lw=0.7, zorder=5,
               label="Heterogeneous (Star, BA, ER, WS)")
    for target, off in [
        ("Cliques7_k6", (0.04, 0.20)),
        ("Ring_k6", (0.05, 0.35)),
        ("BA_m8", (-0.12, -0.42)),
        ("Star_N100", (-0.14, -0.34)),
    ]:
        r = next(x for x in part1 if x["family"] == target)
        ax.annotate(target.replace("_N100", ""), (r["lambda_max_norm"], r["g_onset"]),
                    xytext=(r["lambda_max_norm"] + off[0], r["g_onset"] + off[1]),
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6), fontsize=8)
    ax.set_xlabel(r"Largest normalized Laplacian eigenvalue $\lambda_{\max}(\tilde{L})$")
    ax.set_ylabel(r"Measured onset coupling gain $g_{\mathrm{onset}}$")
    ax.set_title("(a) Repulsive Ignition Collapse on Exact Theorem (max |err| < 0.05%)")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel (b): g_onset vs lambda_2(L_tilde) (scatter) ---
    ax = axes[0, 1]
    ax.scatter([r["lambda2_norm"] for r in reg], [r["g_onset"] for r in reg],
               s=55, c="#2b8cbe", edgecolor="k", lw=0.7, label="Regular")
    ax.scatter([r["lambda2_norm"] for r in het], [r["g_onset"] for r in het],
               s=65, marker="^", c="#d95f02", edgecolor="k", lw=0.7, label="Heterogeneous")
    for target, off in [
        ("Star_N100", (-0.11, 0.28)),
        ("Cliques7_k6", (0.04, 0.05)),
        ("Ring_k6", (0.04, 0.14)),
        ("BA_m8", (-0.12, 0.28)),
    ]:
        r = next(x for x in part1 if x["family"] == target)
        ax.annotate(target.replace("_N100", ""), (r["lambda2_norm"], r["g_onset"]),
                    xytext=(r["lambda2_norm"] + off[0], r["g_onset"] + off[1]),
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6), fontsize=8)
    rho_lmax, _ = spearmanr(
        [round(float(r["lambda_max_norm"]), 6) for r in part1],
        [round(float(r["g_onset"]), 4) for r in part1],
    )
    rho_l2, _ = spearmanr(
        [round(float(r["lambda2_norm"]), 6) for r in part1],
        [round(float(r["g_onset"]), 4) for r in part1],
    )
    ax.text(0.57, 0.56, f"Spearman $\\rho(\\lambda_{{\\max}}) = {rho_lmax:+.3f}$\nSpearman $\\rho(\\lambda_2) = {rho_l2:+.3f}$",
            transform=ax.transAxes, bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#cccccc"), fontsize=9)
    ax.set_xlabel(r"Fiedler algebraic connectivity $\lambda_2(\tilde{L})$")
    ax.set_ylabel(r"Measured onset coupling gain $g_{\mathrm{onset}}$")
    ax.set_title(r"(b) $\lambda_2(\tilde{L})$ Does Not Predict Repulsive Ignition")
    ax.legend(loc="upper right", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel (c): Real V6 Mem4Network(degree_linear) ---
    ax = axes[1, 0]
    pi_grid = np.linspace(1.5, 19.0, 200)
    pi_crit = part2[0]["Pi_crit"]
    gamma_curve = []
    for p in pi_grid:
        Jm = J0.copy()
        Jm[0, 0] += kappa100 * p
        gamma_curve.append(np.log(np.max(np.abs(np.linalg.eigvals(np.eye(2) + DT_DEFAULT * Jm)))))
    ax.plot(pi_grid, np.array(gamma_curve) * 1e3, "-", color="#1f4e78", lw=2.2,
            label=r"Theory $\gamma_{\mathrm{Euler}}(\Pi)$ ($\mathrm{max|err|} < 10^{-5}$)")
    ax.axhline(0.0, color="k", ls=":", lw=1.0)
    ax.axvline(pi_crit, color="#b2182b", ls="--", lw=1.4, label=fr"$\Pi_{{\mathrm{{crit}}}} = {pi_crit:.2f}$")
    calms = [r for r in part2 if r["measured_active"] == 0]
    acts = [r for r in part2 if r["measured_active"] == 1]
    ax.scatter([r["Pi"] for r in calms], [r["gamma_meas"] * 1e3 for r in calms],
               s=60, c="#4daf4a", edgecolor="k", lw=0.7, zorder=4, label=r"Quiescent ($\gamma < 0$)")
    ax.scatter([r["Pi"] for r in acts], [r["gamma_meas"] * 1e3 for r in acts],
               s=65, marker="D", c="#e41a1c", edgecolor="k", lw=0.7, zorder=5, label=r"Active ($\gamma > 0$)")
    for target, off in [
        ("Star_N100", (-0.2, 0.70)),
        ("BA_m3", (-2.1, 0.70)),
        ("Bipartite_k4", (0.9, -0.75)),
        ("BA_m8", (-3.0, 0.50)),
    ]:
        r = next(x for x in part2 if x["graph"] == target)
        ax.annotate(target.replace("_N100", ""), (r["Pi"], r["gamma_meas"] * 1e3),
                    xytext=(r["Pi"] + off[0], r["gamma_meas"] * 1e3 + off[1]),
                    arrowprops=dict(arrowstyle="-", color="#666666", lw=0.6), fontsize=8)
    ax.set_xlabel(r"Effective V6 spectral product $\Pi = k_{\mathrm{harm}} \cdot \lambda_{\max}(\tilde{L})$")
    ax.set_ylabel(r"Per-step growth rate $\gamma_{\mathrm{meas}}$ ($\times 10^{-3}$)")
    ax.set_title(r"(c) Real V6 Mem4Network (degree_linear, $\lambda_{\mathrm{learn}}=0$, 14/14)")
    ax.legend(loc="lower right", frameon=True)
    ax.grid(alpha=0.25)

    # --- Panel (d): dt convergence ---
    ax = axes[1, 1]
    for gname, col, mk in [("BA_m3", "#d95f02", "o"), ("Bipartite_k6", "#2b8cbe", "s")]:
        sub = [r for r in part3 if r["graph"] == gname]
        dts = np.array([r["dt"] for r in sub])
        ax.plot(dts, [r["g_crit_euler"] for r in sub], "-", color=col, lw=1.8,
                label=f"{gname} Euler theory")
        ax.scatter(dts, [r["g_onset"] for r in sub], color=col, marker=mk, s=55, edgecolor="k", zorder=4,
                   label=f"{gname} measured")
        ax.axhline(sub[0]["g_crit_cont"], color=col, ls="--", lw=1.1, alpha=0.75,
                   label=f"{gname} Hopf limit ({sub[0]['g_crit_cont']:.3f})")
    ax.set_xlabel(r"Euler time step $\Delta t$")
    ax.set_ylabel(r"Critical gain $g_{\mathrm{crit}}$")
    ax.set_title(r"(d) $\Delta t \to 0$ Convergence to Continuous Hopf Limit")
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.50), fontsize=8, frameon=True, ncol=1)
    ax.grid(alpha=0.25)

    fig.suptitle(r"Analytical Repulsive Ignition Theorem in $\lambda_{\max}(\tilde{L})$ (Mem4ristor V6 / P2)", fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out_png = FIGURES / "p30_lambda_max_theorem.png"
    fig.savefig(out_png, dpi=200)
    plt.close(fig)
    print(f"\n[FIG] Enregistre : {out_png}")


def read_csv_rows(path: Path) -> list[dict]:
    with path.open("r", newline="", encoding="utf-8") as f:
        rows = []
        for r in csv.DictReader(f):
            parsed = {}
            for k, v in r.items():
                try:
                    parsed[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
                except ValueError:
                    parsed[k] = v
            rows.append(parsed)
        return rows


def main() -> int:
    t0 = time.time()
    v_star, w_star, J0 = isolated_equilibrium_and_jacobian()
    print(f"Point fixe isole : v*={v_star:.6f}, w*={w_star:.6f}, a11={J0[0,0]:.6f}, a22={J0[1,1]:.6f}, "
          f"Tr(J0)={np.trace(J0):.6f}, det(J0)={np.linalg.det(J0):.6f}")
    if "--plot-only" in sys.argv:
        p1 = read_csv_rows(FIGURES / "p30_theorem_graphs.csv")
        p2 = read_csv_rows(FIGURES / "p30_theorem_v6_real.csv")
        p3 = read_csv_rows(FIGURES / "p30_theorem_dt_scaling.csv")
        make_figure(p1, p2, p3, J0)
        return 0
    p1 = part1_theorem_graphs(v_star, w_star, J0)
    p2 = part2_real_v6_mem4network(v_star, w_star, J0)
    p3 = part3_dt_scaling(v_star, w_star, J0)
    part4_stochastic_verification(J0)
    make_figure(p1, p2, p3, J0)
    print(f"\n[OK] p30_lambda_max_theorem termine en {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
