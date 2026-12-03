"""
Unit tests for the opt-in Mem4ristor V7 homeostatic module (P3).

Covers:
  1. Strict isolation from V6 version, configuration defaults, and core APIs.
  2. Deterministic seeded reproducibility and sparse/dense numerical equivalence.
  3. Defensive matrix copy & static topology invariance (no hidden rewiring).
  4. Scale invariance of the causal double-RC bandpass co-movement detector.
  5. Homeostatic bidirectional u(t) adaptation over a non-stationary stimulus cycle.
  6. Dense Barabasi-Albert (m=15) survival without supercritical dead-zone blowup.
  7. Exact agreement with P2 analytical lambda_max(L_tilde) and ignition gain theorem.
"""
from __future__ import annotations

import networkx as nx
import numpy as np
from scipy import sparse as sp_sparse

import mem4ristor
from mem4ristor.core import Mem4Network
from mem4ristor.dynamics import Mem4ristorV3
from mem4ristor.metrics import calculate_pairwise_synchrony
from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network


def _ba_adj(n: int, m: int, seed: int = 42) -> np.ndarray:
    g = nx.barabasi_albert_graph(n, m, seed=seed)
    return nx.to_numpy_array(g, dtype=float)


def test_v7_does_not_alter_v6_version_or_defaults() -> None:
    """Importing and instantiating V7 leaves V6 package version and defaults intact."""
    assert mem4ristor.__version__ == "6.0.0"
    v3 = Mem4ristorV3()
    assert v3.cfg["coupling"]["D"] == 0.15
    assert v3.cfg["doubt"]["epsilon_u"] == 0.02

    v6_net = Mem4Network(size=6, seed=42)
    assert v6_net.N == 36
    assert v6_net.coupling_norm == "uniform"


def test_v7_determinism_and_sparse_dense_equivalence() -> None:
    """Same seed reproduces bit-for-bit; sparse and dense paths agree to machine precision."""
    adj = _ba_adj(60, 3, seed=7)
    cfg = HomeostaticConfig(doubt_mode="homeostatic_comove")

    net_a = HomeostaticMem4Network(adj, config=cfg, seed=123, sparse=False)
    net_b = HomeostaticMem4Network(adj, config=cfg, seed=123, sparse=False)
    net_sp = HomeostaticMem4Network(sp_sparse.csr_matrix(adj), config=cfg, seed=123, sparse=True)

    out_a = net_a.run(steps=250, I_stimulus=0.5, sample_every=25)
    out_b = net_b.run(steps=250, I_stimulus=0.5, sample_every=25)
    out_sp = net_sp.run(steps=250, I_stimulus=0.5, sample_every=25)

    for key in ("v", "w", "u", "local_r"):
        assert np.array_equal(out_a[key], out_b[key]), f"Mismatch in {key} for same seed"
        assert np.allclose(out_a[key], out_sp[key], atol=1e-12, rtol=1e-12), (
            f"Sparse/dense drift in {key}: max diff={np.max(np.abs(out_a[key] - out_sp[key]))}"
        )


def test_v7_static_topology_preserves_caller_matrix() -> None:
    """Caller's adjacency and heretic mask cannot be mutated, and V7 never rewires."""
    adj = _ba_adj(40, 3, seed=11)
    adj_ref = adj.copy()
    mask = np.zeros(40, dtype=bool)
    mask[:6] = True

    net = HomeostaticMem4Network(adj, seed=42, heretic_mask=mask)
    adj[0, 1] = 999.0
    adj[1, 0] = 999.0
    mask[:] = False

    assert np.array_equal(net.adjacency_matrix, adj_ref)
    assert int(net.heretic_mask.sum()) == 6

    net.run(steps=300, I_stimulus=0.8, sample_every=50)
    assert np.array_equal(net.adjacency_matrix, adj_ref)


def test_v7_comove_detector_scale_invariance() -> None:
    """
    Double-RC bandpass Pearson correlation local_r is invariant across signal scales
    S in {0.1, 1.0, 10.0, 100.0} (for (S * sigma)^2 >> corr_eps), unlike |lv| which scales as S.
    """
    adj = _ba_adj(50, 3, seed=21)
    deg = adj.sum(axis=1)
    W_mean = adj / np.maximum(deg, 1.0)[:, None]
    cfg = HomeostaticConfig()

    rng = np.random.RandomState(99)
    T = 400
    t_grid = np.arange(T) * cfg.dt
    # Common rhythmic wave + node-specific perturbations so local_r stays strictly between 0 and 1
    base_signal = (
        np.sin(1.8 * t_grid)[:, None] * np.ones((1, 50))
        + 0.35 * rng.normal(0.0, 1.0, size=(T, 50))
    )

    scales = [0.1, 1.0, 10.0, 100.0]
    r_means = []
    lv_means = []
    for scale in scales:
        v_fast = np.zeros(50, dtype=float)
        v_slow = np.zeros(50, dtype=float)
        ema_p = np.zeros(50, dtype=float)
        ema_x2 = np.zeros(50, dtype=float)
        ema_y2 = np.zeros(50, dtype=float)
        local_r = np.zeros(50, dtype=float)

        lv_acc = []
        for t in range(T):
            v_t = scale * base_signal[t]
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
                lv_acc.append(float(np.mean(np.abs(cfg.coupling_gain * (W_mean @ v_t - v_t)))))
        r_means.append(float(np.mean(local_r)))
        lv_means.append(float(np.mean(lv_acc)))

    # local_r across 3 orders of magnitude of S stays tightly clustered (< 1e-2 spread)
    assert max(r_means) - min(r_means) < 1e-2, f"local_r drifted across scales: {r_means}"
    assert 0.2 < r_means[1] < 0.99
    # Whereas V6's |lv| magnitude grows linearly by ~1000x
    assert np.isclose(lv_means[-1] / lv_means[0], scales[-1] / scales[0], rtol=1e-9)


def test_v7_homeostatic_nonstationary_cycle() -> None:
    """V7 adapts u bidirectionally (P1 -> P2 drop, P3 recovery) and avoids u=1 saturation."""
    adj = _ba_adj(100, 3, seed=42)
    cfg = HomeostaticConfig(doubt_mode="homeostatic_comove", r_target=0.05)
    net = HomeostaticMem4Network(adj, config=cfg, seed=42, cold_start=True)

    p1 = net.run(steps=3000, I_stimulus=0.5, sample_every=10, burn_in=1500)
    p2 = net.run(steps=3000, I_stimulus=0.0, sample_every=10, burn_in=1500)
    p3 = net.run(steps=3000, I_stimulus=1.2, sample_every=10, burn_in=1500)

    u1, u2, u3 = float(p1["u"].mean()), float(p2["u"].mean()), float(p3["u"].mean())
    assert u1 - u2 >= 0.15, f"Expected P1 -> P2 recovery: u1={u1:.3f}, u2={u2:.3f}"
    assert u3 - u2 >= 0.15, f"Expected P2 -> P3 re-ignition of doubt: u2={u2:.3f}, u3={u3:.3f}"
    assert u2 < 0.5, f"Expected unpinned resting doubt in P2, got u2={u2:.3f}"
    mid_fracs = [
        float(np.mean((ph["u"] >= 0.2) & (ph["u"] <= 0.8))) for ph in (p1, p2, p3)
    ]
    assert sum(m >= 0.10 for m in mid_fracs) >= 2, (
        f"Expected interior doubt band >=0.10 in at least 2 phases, got {mid_fracs}"
    )
    assert calculate_pairwise_synchrony(p1["v"]) < 0.6


def test_v7_dense_ba_no_dead_zone() -> None:
    """
    On dense BA (m=15, mean degree ~27), fixed coupling_gain=4.0 keeps V7 below the
    P2 supercritical threshold even at high doubt u=0.99, preventing v blowup/dead zone.
    """
    adj = _ba_adj(80, 15, seed=42)
    for mode, u_init in [("frozen", 0.99), ("homeostatic_comove", 0.05)]:
        cfg = HomeostaticConfig(doubt_mode=mode, u_init=u_init, coupling_gain=4.0)
        net = HomeostaticMem4Network(adj, config=cfg, seed=42, cold_start=True)
        out = net.run(steps=1500, I_stimulus=0.0, sample_every=10, burn_in=750)
        v_vals = out["v"]
        assert np.all(np.isfinite(v_vals)), f"Non-finite values in dense BA ({mode})"
        assert float(np.max(np.abs(v_vals))) < 3.0, (
            f"Unexpected dense-graph runaway in {mode}: max|v|={np.max(np.abs(v_vals)):.3f}"
        )


def test_v7_analytical_p2_theorem_methods() -> None:
    """
    Verify P2 spectral_lambda_max, sigma_euler_threshold, and theoretical_ignition_gain
    both algebraically and empirically on heterogeneous BA (m=3, N=60) with Euler dynamics.
    """
    adj = _ba_adj(60, 3, seed=42)
    net0 = HomeostaticMem4Network(adj, config=HomeostaticConfig(sigma_v=0.0), seed=42)
    lam_max = net0.spectral_lambda_max()
    sigma_eu = net0.sigma_euler_threshold()
    g_c = net0.theoretical_ignition_gain(u=0.99)

    assert 1.0 < lam_max <= 2.0
    assert abs(sigma_eu - 0.1055216385) < 1e-6
    # Default coupling_gain=4.0 stays strictly sub-critical on BA(m=3) even at u=1.0
    assert net0.cfg.coupling_gain < net0.theoretical_ignition_gain(u=1.0)

    # Empirical linear-regime sign flip around theoretical g_c(u=0.99) via P2 biorthogonal projection
    deg = adj.sum(axis=1)
    d_inv_sqrt = 1.0 / np.sqrt(deg)
    d_sqrt = np.sqrt(deg)
    l_sym = np.eye(60) - (adj * d_inv_sqrt[:, None]) * d_inv_sqrt[None, :]
    _, eigvecs = np.linalg.eigh(l_sym)
    q_max = eigvecs[:, -1]
    phi_max = d_inv_sqrt * q_max
    psi_max = d_sqrt * q_max
    scale = float(np.max(np.abs(phi_max)))
    phi_unit = phi_max / scale
    psi_unit = psi_max * scale
    v_star, w_star, j0 = net0.isolated_jacobian()

    growths = []
    for factor in (0.90, 1.15):
        cfg = HomeostaticConfig(
            doubt_mode="frozen",
            u_init=0.99,
            coupling_gain=factor * g_c,
            heretic_ratio=0.0,
            sigma_v=0.0,
        )
        net = HomeostaticMem4Network(adj, config=cfg, seed=42, cold_start=True)
        j_mode = j0.copy()
        j_mode[0, 0] += sigma_eu * factor
        e_vals, e_vecs = np.linalg.eig((np.eye(2) + cfg.dt * j_mode).T)
        l_2d = e_vecs[:, int(np.argmax(np.abs(e_vals)))]

        net.v = v_star + 1e-4 * phi_unit
        net.w = np.full(60, w_star, dtype=float)
        amp0 = abs(np.vdot(l_2d, np.array([psi_unit @ (net.v - v_star), psi_unit @ (net.w - w_star)])))
        for _ in range(80):
            net.step(I_stimulus=0.0)
        amp1 = abs(np.vdot(l_2d, np.array([psi_unit @ (net.v - v_star), psi_unit @ (net.w - w_star)])))
        growths.append(amp1 / amp0)

    assert growths[0] < 1.0, f"Expected decay below g_c (0.90*g_c), ratio={growths[0]:.4f}"
    assert growths[1] > 1.0, f"Expected Neimark-Sacker growth above g_c (1.15*g_c), ratio={growths[1]:.4f}"
