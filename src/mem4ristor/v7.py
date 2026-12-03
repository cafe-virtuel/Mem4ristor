"""
Mem4ristor V7 — Opt-in Homeostatic Co-Movement Architecture (P3).

This module is intentionally isolated from the V6 core (``dynamics.py``,
``topology.py``, ``core.py``, ``config.yaml``, ``__init__.py``) so that all V6
preprint claims, scripts, and tests remain untouched and bit-compatible.

Two root-cause fixes validated in P29/P30 motivate V7:
1. **Gain-decoupled neighborhood operator (P2 theorem fix):**
   Instead of V6's unnormalized ``k * (W_mean @ v - v)`` whose maximum eigenvalue
   grows linearly with average/harmonic degree ``k_harm``, V7 fixes the
   coupling gain ``g`` independently of graph density::

       lv = coupling_gain * (W_mean @ v - v) = -coupling_gain * (L_tilde @ v)

   Since ``lambda_max(L_tilde) <= 2`` for every undirected graph, any
   ``coupling_gain`` below ``theoretical_ignition_gain()`` eliminates the dense-
   graph supercritical dead zone for all degrees ``k >= 1``.
2. **Scale-invariant bandpass co-movement doubt (P29 fix):**
   Instead of V6's positive-feedback magnitude detector ``|lv|`` (which drifts to
   ``u = 1.0`` under any heterogeneity and scales linearly with coupling amplitude),
   V7 tracks the causal EMA Pearson correlation between each node's double-RC
   bandpass trace ``bp = v_fast - v_slow`` and its neighbors' mean ``W_mean @ bp``,
   integrating the homeostatic error ``k_homeo * (local_r - r_target)``.

Usage::

    from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network
    net = HomeostaticMem4Network(adj, config=HomeostaticConfig())
    trace = net.run(steps=3000, I_stimulus=0.5)
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np
from scipy import sparse as sp_sparse
from scipy.optimize import brentq

from mem4ristor.metrics import (
    calculate_cognitive_entropy,
    calculate_continuous_entropy,
    calculate_pairwise_synchrony,
)

DoubtMode = Literal["homeostatic_comove", "frozen", "v6_positive"]
VALID_DOUBT_MODES: tuple[str, ...] = ("homeostatic_comove", "frozen", "v6_positive")


@dataclass
class HomeostaticConfig:
    """Configuration for opt-in V7 homeostatic Mem4ristor networks."""

    # FitzHugh-Nagumo + self-inhibition dynamics (matched to V6 defaults)
    a: float = 0.7
    b: float = 0.8
    epsilon: float = 0.08
    alpha_self: float = 0.15
    v_cubic_divisor: float = 5.0
    dt: float = 0.05
    lambda_intrinsic: float = 0.0
    tau_plasticity: float = 1000.0
    w_saturation: float = 2.0

    # Gain-decoupled coupling
    D: float = 0.15
    d_scale: float = 0.1
    coupling_gain: float = 4.0
    heretic_ratio: float = 0.15
    sigmoid_steepness: float = math.pi
    delta_leak: float = 0.01

    # Homeostatic doubt regulator
    doubt_mode: DoubtMode = "homeostatic_comove"
    u_init: float = 0.05
    u_min: float = 0.0
    u_max: float = 1.0
    tau_fast: float = 0.5
    tau_slow: float = 5.0
    beta_ema: float = 0.02
    corr_eps: float = 1e-6
    ema_var_init: float = 0.05
    k_homeo: float = 0.4
    r_target: float = 0.05

    # V6 fallback parameters (used only when doubt_mode == "v6_positive")
    epsilon_u: float = 0.02
    k_u: float = 1.0
    sigma_baseline: float = 0.05
    alpha_surprise: float = 2.0
    surprise_cap: float = 5.0
    tau_u: float = 10.0

    # Stochastic noise amplitude (sigma_v * sqrt(dt) per Euler-Maruyama step)
    sigma_v: float = 0.05

    def __post_init__(self) -> None:
        if self.doubt_mode not in VALID_DOUBT_MODES:
            raise ValueError(
                f"doubt_mode must be one of {VALID_DOUBT_MODES}, got {self.doubt_mode!r}"
            )
        if self.dt <= 0.0:
            raise ValueError(f"dt must be > 0, got {self.dt}")
        if not (0.0 < self.tau_fast < self.tau_slow):
            raise ValueError(
                f"Require 0 < tau_fast < tau_slow, got tau_fast={self.tau_fast}, tau_slow={self.tau_slow}"
            )
        if not (0.0 < self.beta_ema <= 1.0):
            raise ValueError(f"beta_ema must be in (0, 1], got {self.beta_ema}")
        if self.coupling_gain < 0.0:
            raise ValueError(f"coupling_gain must be >= 0, got {self.coupling_gain}")
        if not (self.u_min <= self.u_init <= self.u_max):
            raise ValueError(
                f"Require u_min <= u_init <= u_max, got {self.u_min}, {self.u_init}, {self.u_max}"
            )
        if not (0.0 <= self.heretic_ratio <= 1.0):
            raise ValueError(f"heretic_ratio must be in [0, 1], got {self.heretic_ratio}")
        if self.sigma_v < 0.0:
            raise ValueError(f"sigma_v must be >= 0, got {self.sigma_v}")


class HomeostaticMem4Network:
    """
    Isolated V7 homeostatic Mem4ristor network.

    Supports both dense NumPy arrays and SciPy sparse matrices while copying
    the caller's adjacency matrix defensively so the topology is never mutated.
    """

    def __init__(
        self,
        adjacency_matrix: np.ndarray | sp_sparse.spmatrix,
        config: HomeostaticConfig | None = None,
        seed: int = 42,
        cold_start: bool = True,
        heretic_mask: np.ndarray | None = None,
        sparse: bool | None = None,
    ) -> None:
        self.cfg = config if config is not None else HomeostaticConfig()
        self.seed = int(seed)
        self.rng = np.random.RandomState(self.seed)

        is_input_sparse = sp_sparse.issparse(adjacency_matrix)
        if is_input_sparse:
            shape = adjacency_matrix.shape
        else:
            adj_arr = np.asarray(adjacency_matrix, dtype=float)
            shape = adj_arr.shape

        if len(shape) != 2 or shape[0] != shape[1] or shape[0] < 1:
            raise ValueError(f"adjacency_matrix must be square (N, N) with N >= 1, got {shape}")
        self.N = int(shape[0])

        if sparse is None:
            use_sparse = is_input_sparse or self.N >= 1000
        else:
            use_sparse = bool(sparse)
        self.use_sparse = use_sparse

        if use_sparse:
            adj_copy = sp_sparse.csr_matrix(adjacency_matrix, dtype=float).copy()
            adj_copy.eliminate_zeros()
            deg = np.asarray(adj_copy.sum(axis=1), dtype=float).ravel()
            inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
            self._adj = adj_copy
            self._W_mean = sp_sparse.diags(inv_deg) @ adj_copy
        else:
            if is_input_sparse:
                adj_dense = adjacency_matrix.toarray().astype(float, copy=True)
            else:
                adj_dense = np.array(adj_arr, dtype=float, copy=True)
            deg = adj_dense.sum(axis=1)
            inv_deg = np.where(deg > 0.0, 1.0 / np.maximum(deg, 1.0), 0.0)
            self._adj = adj_dense
            self._W_mean = adj_dense * inv_deg[:, None]

        self.deg = deg

        if heretic_mask is not None:
            mask = np.asarray(heretic_mask, dtype=bool)
            if mask.shape != (self.N,):
                raise ValueError(f"heretic_mask must have shape ({self.N},), got {mask.shape}")
            self.heretic_mask = mask.copy()
        else:
            self.heretic_mask = np.zeros(self.N, dtype=bool)
            n_heretics = int(self.cfg.heretic_ratio * self.N)
            if n_heretics > 0:
                chosen = self.rng.choice(self.N, size=n_heretics, replace=False)
                self.heretic_mask[chosen] = True

        self.cold_start = bool(cold_start)
        self.reset(cold_start=self.cold_start)

    def reset(self, cold_start: bool | None = None) -> None:
        """Reset dynamical state variables ``v``, ``w``, ``u`` and bandpass buffers."""
        use_cold = self.cold_start if cold_start is None else bool(cold_start)
        if use_cold:
            self.v = np.zeros(self.N, dtype=float)
            self.w = np.zeros(self.N, dtype=float)
        else:
            self.v = self.rng.uniform(-1.5, 1.5, size=self.N)
            self.w = self.rng.uniform(0.0, 1.0, size=self.N)

        self.u = np.full(self.N, self.cfg.u_init, dtype=float)
        self.v_fast = self.v.copy()
        self.v_slow = self.v.copy()
        self.ema_p = np.zeros(self.N, dtype=float)
        self.ema_x2 = np.full(self.N, self.cfg.ema_var_init, dtype=float)
        self.ema_y2 = np.full(self.N, self.cfg.ema_var_init, dtype=float)
        self.local_r = np.zeros(self.N, dtype=float)
        self.step_count = 0

    @property
    def D_eff(self) -> float:
        """Effective physical coupling prefactor ``D * d_scale``."""
        return float(self.cfg.D * self.cfg.d_scale)

    @property
    def adjacency_matrix(self) -> np.ndarray | sp_sparse.csr_matrix:
        """Return a defensive copy of the static adjacency matrix."""
        return self._adj.copy()

    def neighbor_mean(self, x: np.ndarray) -> np.ndarray:
        """Compute row-normalized neighborhood average ``W_mean @ x``."""
        return np.asarray(self._W_mean @ x, dtype=float)

    def coupling_filter(self, u: np.ndarray | float | None = None) -> np.ndarray | float:
        """Return effective coupling sign/magnitude ``tanh(steepness * (0.5 - u)) + delta_leak``."""
        u_val = self.u if u is None else u
        return np.tanh(self.cfg.sigmoid_steepness * (0.5 - u_val)) + self.cfg.delta_leak

    @staticmethod
    def comove_filter_step(
        v: np.ndarray,
        W_mean: np.ndarray | sp_sparse.spmatrix,
        v_fast: np.ndarray,
        v_slow: np.ndarray,
        ema_p: np.ndarray,
        ema_x2: np.ndarray,
        ema_y2: np.ndarray,
        *,
        dt: float,
        tau_fast: float,
        tau_slow: float,
        beta_ema: float,
        corr_eps: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance the causal double-RC bandpass EMA Pearson correlation detector one step."""
        v_fast_new = v_fast + (v - v_fast) * (dt / tau_fast)
        v_slow_new = v_slow + (v - v_slow) * (dt / tau_slow)
        bp = v_fast_new - v_slow_new
        bp_nb = np.asarray(W_mean @ bp, dtype=float)

        ema_p_new = (1.0 - beta_ema) * ema_p + beta_ema * (bp * bp_nb)
        ema_x2_new = (1.0 - beta_ema) * ema_x2 + beta_ema * (bp ** 2)
        ema_y2_new = (1.0 - beta_ema) * ema_y2 + beta_ema * (bp_nb ** 2)
        local_r = ema_p_new / (np.sqrt(ema_x2_new * ema_y2_new) + corr_eps)
        return v_fast_new, v_slow_new, ema_p_new, ema_x2_new, ema_y2_new, local_r

    def step(
        self,
        I_stimulus: float | np.ndarray = 0.0,
        noise: np.ndarray | None = None,
    ) -> None:
        """Advance the network by one Euler-Maruyama step of duration ``cfg.dt``."""
        cfg = self.cfg
        dt = cfg.dt

        if noise is None:
            if cfg.sigma_v > 0.0:
                eta = self.rng.normal(0.0, cfg.sigma_v, size=self.N) / math.sqrt(dt)
            else:
                eta = np.zeros(self.N, dtype=float)
        else:
            eta = np.asarray(noise, dtype=float)
            if eta.shape != (self.N,):
                raise ValueError(f"noise must have shape ({self.N},), got {eta.shape}")

        lv = cfg.coupling_gain * (self._W_mean @ self.v - self.v)
        uf = np.tanh(cfg.sigmoid_steepness * (0.5 - self.u)) + cfg.delta_leak

        I_arr = np.broadcast_to(np.asarray(I_stimulus, dtype=float), (self.N,)).copy()
        I_arr[self.heretic_mask] *= -1.0

        dv = (
            self.v
            - (self.v ** 3) / cfg.v_cubic_divisor
            - self.w
            + I_arr
            + self.D_eff * uf * lv
            - cfg.alpha_self * np.tanh(self.v)
            + eta
        )
        dw = cfg.epsilon * (self.v + cfg.a - cfg.b * self.w) - (self.w / cfg.tau_plasticity)
        if cfg.lambda_intrinsic > 0.0:
            dw = dw + (
                cfg.lambda_intrinsic
                * np.abs(lv)
                * (self.u > 0.5)
                * np.clip(1.0 - (self.w / cfg.w_saturation) ** 2, 0.0, 1.0)
            )

        self.v = self.v + dv * dt
        self.w = self.w + dw * dt

        # Always keep causal double-RC bandpass co-movement telemetry updated
        (
            self.v_fast,
            self.v_slow,
            self.ema_p,
            self.ema_x2,
            self.ema_y2,
            self.local_r,
        ) = self.comove_filter_step(
            self.v,
            self._W_mean,
            self.v_fast,
            self.v_slow,
            self.ema_p,
            self.ema_x2,
            self.ema_y2,
            dt=dt,
            tau_fast=cfg.tau_fast,
            tau_slow=cfg.tau_slow,
            beta_ema=cfg.beta_ema,
            corr_eps=cfg.corr_eps,
        )

        if cfg.doubt_mode == "homeostatic_comove":
            self.u = np.clip(
                self.u + cfg.k_homeo * (self.local_r - cfg.r_target) * dt,
                cfg.u_min,
                cfg.u_max,
            )
        elif cfg.doubt_mode == "v6_positive":
            sig = np.abs(lv)
            sig_safe = np.clip(sig, 0.0, 100.0)
            eps_ad = cfg.epsilon_u * np.clip(
                1.0 + cfg.alpha_surprise * sig_safe, 1.0, cfg.surprise_cap
            )
            du = eps_ad * (cfg.k_u * sig + cfg.sigma_baseline - self.u) / cfg.tau_u
            self.u = np.clip(self.u + du * dt, cfg.u_min, cfg.u_max)
        # For doubt_mode == "frozen", u remains fixed.

        self.step_count += 1

    def run(
        self,
        steps: int,
        I_stimulus: float | np.ndarray = 0.0,
        sample_every: int = 10,
        burn_in: int = 0,
    ) -> dict[str, np.ndarray]:
        """Run ``steps`` simulation steps and return sampled state arrays."""
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}")
        if sample_every < 1:
            raise ValueError(f"sample_every must be >= 1, got {sample_every}")

        v_hist, w_hist, u_hist, r_hist = [], [], [], []
        for t in range(steps):
            self.step(I_stimulus=I_stimulus)
            if t >= burn_in and (t - burn_in) % sample_every == 0:
                v_hist.append(self.v.copy())
                w_hist.append(self.w.copy())
                u_hist.append(self.u.copy())
                r_hist.append(self.local_r.copy())

        return {
            "v": np.asarray(v_hist, dtype=float),
            "w": np.asarray(w_hist, dtype=float),
            "u": np.asarray(u_hist, dtype=float),
            "local_r": np.asarray(r_hist, dtype=float),
        }

    def isolated_jacobian(self) -> tuple[float, float, np.ndarray]:
        """Return unstimulated (I=0) equilibrium ``(v*, w*, J0)`` of an isolated node."""
        cfg = self.cfg
        slope = cfg.epsilon / (cfg.epsilon * cfg.b + 1.0 / cfg.tau_plasticity)
        offset = slope * cfg.a

        def _f(v_val: float) -> float:
            w_eq = slope * v_val + offset
            return (
                v_val
                - (v_val ** 3) / cfg.v_cubic_divisor
                - w_eq
                - cfg.alpha_self * math.tanh(v_val)
            )

        v_star = float(brentq(_f, -5.0, 5.0))
        w_star = float(slope * v_star + offset)
        sech2 = 1.0 / (math.cosh(v_star) ** 2)
        j11 = 1.0 - (3.0 / cfg.v_cubic_divisor) * (v_star ** 2) - cfg.alpha_self * sech2
        j22 = -cfg.epsilon * cfg.b - 1.0 / cfg.tau_plasticity
        j0 = np.array([[j11, -1.0], [cfg.epsilon, j22]], dtype=float)
        return v_star, w_star, j0

    def sigma_euler_threshold(self) -> float:
        """
        Analytical discrete-Euler Neimark-Sacker threshold ``sigma_Euler(dt)`` (P2 theorem).

        Equals ``(-tr(J0) - dt * det(J0)) / (1 + dt * J0[1, 1])``.
        """
        _, _, j0 = self.isolated_jacobian()
        dt = self.cfg.dt
        tr_j = float(np.trace(j0))
        det_j = float(np.linalg.det(j0))
        return float((-tr_j - dt * det_j) / (1.0 + dt * j0[1, 1]))

    def spectral_lambda_max(self) -> float:
        """
        Compute ``lambda_max(L_tilde)`` via symmetric similarity ``L_sym = I - D^-1/2 A D^-1/2``.

        For sparse or large graphs (N >= 400), uses ARPACK ``eigsh``; otherwise
        computes full symmetric spectrum with ``np.linalg.eigvalsh``.
        """
        inv_sqrt = np.where(self.deg > 0.0, 1.0 / np.sqrt(np.maximum(self.deg, 1.0)), 0.0)
        if sp_sparse.issparse(self._adj):
            if self.N <= 400:
                adj_dense = self._adj.toarray()
                l_sym = np.eye(self.N) - (adj_dense * inv_sqrt[:, None]) * inv_sqrt[None, :]
                return float(np.max(np.linalg.eigvalsh(l_sym)))
            d_inv_sqrt = sp_sparse.diags(inv_sqrt)
            l_sym_sp = sp_sparse.eye(self.N, format="csr") - d_inv_sqrt @ self._adj @ d_inv_sqrt
            vals = sp_sparse.linalg.eigsh(l_sym_sp, k=1, which="LA", return_eigenvectors=False)
            return float(vals[0])

        l_sym = np.eye(self.N) - (self._adj * inv_sqrt[:, None]) * inv_sqrt[None, :]
        return float(np.max(np.linalg.eigvalsh(l_sym)))

    def theoretical_ignition_gain(self, u: float | None = None) -> float:
        """
        Analytical critical ``coupling_gain`` at which repulsive Neimark-Sacker begins.

        From P2: ``g_c(u) = sigma_Euler(dt) / ((-D_eff * u_f(u)) * lambda_max(L_tilde))``.
        Returns ``inf`` when coupling is attractive/zero (``u_f >= 0``) or graph is edgeless.
        """
        u_eval = self.cfg.u_max if u is None else float(u)
        u_f = float(self.coupling_filter(u_eval))
        if u_f >= 0.0:
            return float("inf")
        lam_max = self.spectral_lambda_max()
        if lam_max <= 0.0:
            return float("inf")
        repulsive_prefactor = -self.D_eff * u_f
        return float(self.sigma_euler_threshold() / (repulsive_prefactor * lam_max))

    def entropy(self, bins: int = 100) -> float:
        """Compute instantaneous continuous differential entropy of ``v``."""
        return float(calculate_continuous_entropy(self.v, bins=bins))

    def cognitive_entropy(self) -> float:
        """Compute instantaneous discrete cognitive entropy of ``v``."""
        return float(calculate_cognitive_entropy(self.v))

    @staticmethod
    def pairwise_synchrony(v_history: np.ndarray) -> float:
        """Compute pairwise Pearson synchrony across a ``(T, N)`` voltage trajectory."""
        return float(calculate_pairwise_synchrony(v_history))
