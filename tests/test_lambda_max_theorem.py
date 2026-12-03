"""
Unit tests for the analytical lambda_max(L_tilde) repulsive ignition theorem (P2 / p30).

Tests verify:
  1. Exact agreement between closed-form discrete Euler formula sigma_Euler(dt),
     spectral radius brentq root, Hopf-before-Turing ordering, and dt -> 0 Hopf limit.
  2. Similarity diagonalization L_tilde = D^-1/2 L_sym D^1/2 and real spectrum on
     strongly heterogeneous graphs (Star, BA m=1 trees, BA m=3).
  3. Exact agreement between real V6 Mem4Network(coupling_norm='degree_linear') per-step
     growth rates and theoretical gamma(Pi = k_harm * lambda_max) across sub/super-critical graphs.
  4. Degree- and heterogeneity-invariance across bipartite graphs (Bipartite k=4, k=6, Star).
  5. Neimark-Sacker oscillation period T_NS just above threshold on a heterogeneous BA graph.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import brentq, fsolve

from mem4ristor.core import Mem4Network


A_FHN = 0.7
B_FHN = 0.8
EPS_FHN = 0.08
ALPHA_FHN = 0.15
CUB_FHN = 5.0
TAU_PL = 1000.0
D_COUP = 0.15
DELTA_LEAK = 0.01
U_FIXED = 0.99
W_COUP = float(np.tanh(np.pi * (0.5 - U_FIXED)) + DELTA_LEAK)


def _isolated_eq_and_jac():
    def rhs(xy):
        v, w = xy
        return [
            v - (v ** 3) / CUB_FHN - w - ALPHA_FHN * np.tanh(v),
            EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL,
        ]

    v_star, w_star = fsolve(rhs, [-1.3, -0.7])
    sech2 = 1.0 / (np.cosh(v_star) ** 2)
    a11 = 1.0 - (3.0 / CUB_FHN) * (v_star ** 2) - ALPHA_FHN * sech2
    a22 = -EPS_FHN * B_FHN - 1.0 / TAU_PL
    J0 = np.array([[a11, -1.0], [EPS_FHN, a22]], dtype=float)
    return float(v_star), float(w_star), J0


def _sigma_euler_closed(J0: np.ndarray, dt: float) -> float:
    return float((-np.trace(J0) - dt * np.linalg.det(J0)) / (1.0 + dt * J0[1, 1]))


def _t_ns_closed(J0: np.ndarray, dt: float) -> float:
    a22 = float(J0[1, 1])
    cos_theta = 1.0 - (dt ** 2 * (EPS_FHN - a22 ** 2)) / (2.0 * (1.0 + dt * a22))
    theta = float(np.arccos(np.clip(cos_theta, -1.0, 1.0)))
    return float(2.0 * np.pi / theta)


def _spectral_L_tilde(A: np.ndarray):
    deg = A.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    d_sqrt = np.sqrt(deg)
    L_tilde = np.eye(len(deg)) - A / deg[:, None]
    L_sym = np.eye(len(deg)) - (A * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    vals, qvecs = eigh(L_sym)
    q_max = qvecs[:, -1]
    phi_max = d_inv_sqrt * q_max
    psi_max = d_sqrt * q_max
    scale = float(np.max(np.abs(phi_max)))
    return {
        "L_tilde": L_tilde,
        "L_sym": L_sym,
        "vals": vals,
        "k_harm": float(1.0 / np.mean(1.0 / deg)),
        "lambda_max": float(vals[-1]),
        "phi_unit": phi_max / scale,
        "psi_unit": psi_max * scale,
    }


def _left_2d(J0: np.ndarray, kappa: float, sigma: float, dt: float) -> np.ndarray:
    J = J0.copy()
    J[0, 0] += sigma
    vals, vecs = np.linalg.eig((np.eye(2) + dt * J).T)
    return vecs[:, int(np.argmax(np.abs(vals)))]


def _make_bipartite(N: int, k: int, seed: int) -> np.ndarray:
    rng = np.random.RandomState(seed)
    half = N // 2
    A = np.zeros((N, N), dtype=float)
    used: set[tuple[int, int]] = set()
    for _ in range(50):
        A.fill(0.0)
        used.clear()
        ok = True
        for _m in range(k):
            for _try in range(200):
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
    raise RuntimeError("Failed to construct k-regular bipartite graph")


def _measure_growth_fixed_gain(A: np.ndarray, g: float, dt: float = 0.05, steps: int = 400) -> float:
    v_star, w_star, J0 = _isolated_eq_and_jac()
    sp = _spectral_L_tilde(A)
    N = A.shape[0]
    D_eff = D_COUP / np.sqrt(N)
    kappa = D_eff * abs(W_COUP)
    u_left = _left_2d(J0, kappa, kappa * g * sp["lambda_max"], dt)

    v = v_star + 1e-6 * sp["phi_unit"]
    w = np.full(N, w_star, dtype=float)
    c1 = c2 = None
    for t in range(steps):
        lv = -g * (sp["L_tilde"] @ v)
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * dt
        w = w + dw * dt
        if t == 50 or t == steps - 50:
            z = np.array([
                float(sp["psi_unit"] @ (v - v_star)),
                float(sp["psi_unit"] @ (w - w_star)),
            ], dtype=float)
            amp = abs(complex(u_left @ z))
            if t == 50:
                c1 = amp
            else:
                c2 = amp
    return float(np.log(c2 / c1) / (steps - 100))


def test_closed_form_euler_matches_brentq_and_hopf_limit():
    _, _, J0 = _isolated_eq_and_jac()
    a22 = float(J0[1, 1])
    assert EPS_FHN > a22 ** 2

    sigma_hopf = -float(np.trace(J0))
    for dt in (0.005, 0.01, 0.05, 0.10):
        sig_closed = _sigma_euler_closed(J0, dt)

        def excess(s: float) -> float:
            J = J0.copy()
            J[0, 0] += s
            return float(np.max(np.abs(np.linalg.eigvals(np.eye(2) + dt * J))) - 1.0)

        sig_root = float(brentq(excess, 0.5 * sig_closed, 1.5 * sig_closed, xtol=1e-15, rtol=1e-14))
        assert abs(sig_closed - sig_root) < 1e-11
    assert abs(_sigma_euler_closed(J0, 1e-5) - sigma_hopf) < 1e-5


def test_similarity_spectrum_on_heterogeneous_graphs():
    star = nx.to_numpy_array(nx.star_graph(19), dtype=float)
    ba_tree = nx.to_numpy_array(nx.barabasi_albert_graph(40, 1, seed=7), dtype=float)
    ba_het = nx.to_numpy_array(nx.barabasi_albert_graph(50, 3, seed=7), dtype=float)

    for A, expect_bipartite in [(star, True), (ba_tree, True), (ba_het, False)]:
        sp = _spectral_L_tilde(A)
        eig_raw = np.linalg.eigvals(sp["L_tilde"])
        assert np.max(np.abs(np.imag(eig_raw))) < 1e-12
        assert np.max(np.abs(sp["vals"] - np.sort(np.real(eig_raw)))) < 1e-11
        assert sp["vals"][0] >= -1e-12 and sp["vals"][-1] <= 2.0 + 1e-12
        if expect_bipartite:
            assert abs(sp["lambda_max"] - 2.0) < 1e-11
        else:
            assert 1.0 < sp["lambda_max"] < 2.0


def test_real_mem4network_degree_linear_growth_rate_matches_theorem():
    v_star, w_star, J0 = _isolated_eq_and_jac()
    dt = 0.05
    sigma_crit = _sigma_euler_closed(J0, dt)

    graphs = [
        nx.to_numpy_array(nx.star_graph(99), dtype=float),               # Pi ~ 2.02 < 7.80
        nx.to_numpy_array(nx.barabasi_albert_graph(100, 2, seed=42), dtype=float),  # Pi ~ 4.7 < 7.80
        nx.to_numpy_array(nx.barabasi_albert_graph(100, 6, seed=42), dtype=float),  # Pi > 7.80
        _make_bipartite(100, 4, seed=42),                               # Pi = 8.00 > 7.80
    ]
    signs = []
    for A in graphs:
        N = A.shape[0]
        sp = _spectral_L_tilde(A)
        kappa = (D_COUP / np.sqrt(N)) * abs(W_COUP)
        pi_val = sp["k_harm"] * sp["lambda_max"]
        pi_crit = sigma_crit / kappa

        J_mode = J0.copy()
        J_mode[0, 0] += kappa * pi_val
        gamma_theory = float(np.log(np.max(np.abs(np.linalg.eigvals(np.eye(2) + dt * J_mode)))))
        u_left = _left_2d(J0, kappa, kappa * pi_val, dt)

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
        gamma_meas = float(np.log(c350 / c50) / 300.0)
        assert abs(gamma_meas - gamma_theory) < 1e-5
        assert (gamma_meas > 0.0) == (pi_val > pi_crit)
        signs.append(gamma_meas > 0.0)
    assert signs == [False, False, True, True]


def test_bipartite_invariance_across_degree_and_heterogeneity():
    _, _, J0 = _isolated_eq_and_jac()
    N = 100
    kappa = (D_COUP / np.sqrt(N)) * abs(W_COUP)
    g_crit_bipartite = _sigma_euler_closed(J0, 0.05) / (kappa * 2.0)

    bipartite_graphs = [
        _make_bipartite(N, 4, seed=1),
        _make_bipartite(N, 6, seed=1),
        nx.to_numpy_array(nx.star_graph(N - 1), dtype=float),
    ]
    for A in bipartite_graphs:
        sp = _spectral_L_tilde(A)
        assert abs(sp["lambda_max"] - 2.0) < 1e-11
        g_sub = 0.99 * g_crit_bipartite
        g_sup = 1.01 * g_crit_bipartite
        assert _measure_growth_fixed_gain(A, g_sub) < 0.0
        assert _measure_growth_fixed_gain(A, g_sup) > 0.0


def test_neimark_sacker_oscillation_period():
    v_star, w_star, J0 = _isolated_eq_and_jac()
    dt = 0.05
    A = nx.to_numpy_array(nx.barabasi_albert_graph(100, 3, seed=42), dtype=float)
    N = A.shape[0]
    sp = _spectral_L_tilde(A)
    kappa = (D_COUP / np.sqrt(N)) * abs(W_COUP)
    g_crit = _sigma_euler_closed(J0, dt) / (kappa * sp["lambda_max"])
    t_ns = _t_ns_closed(J0, dt)

    g = 1.02 * g_crit
    D_eff = D_COUP / np.sqrt(N)
    v = v_star + 1e-4 * sp["phi_unit"]
    w = np.full(N, w_star, dtype=float)
    steps = 3000
    proj = np.empty(steps, dtype=float)
    for t in range(steps):
        lv = -g * (sp["L_tilde"] @ v)
        dv = v - (v ** 3) / CUB_FHN - w + D_eff * W_COUP * lv - ALPHA_FHN * np.tanh(v)
        dw = EPS_FHN * (v + A_FHN - B_FHN * w) - w / TAU_PL
        v = v + dv * dt
        w = w + dw * dt
        proj[t] = float(sp["psi_unit"] @ (v - v_star))

    crossings = []
    for t in range(1001, steps):
        x0, x1 = proj[t - 1], proj[t]
        if x0 <= 0.0 < x1:
            crossings.append((t - 1) - x0 / (x1 - x0))
    assert len(crossings) >= 3
    t_meas = float(np.mean(np.diff(crossings)))
    assert abs(t_meas - t_ns) / t_ns < 0.015
