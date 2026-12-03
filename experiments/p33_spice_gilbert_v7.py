"""
P4-B Hardware Validation — Real 2N2222 BJT Gilbert Cell & 16-Node Dynamic-u Circuit (p33).

Executes real transistor-level NGSpice 46 simulations (`ngspice_con.exe`):
  Part 1: 6-BJT 2N2222 four-quadrant Gilbert cell (.dc 2D sweep + thermal drift 10..50 C),
          validating physical tanh(pi*(0.5 - u)) * dV behavior without behavioral tanh.
  Part 2: 16-node BA(m=3) network (3 heretics) over a 300s 3-phase cycle
          (I = 0.5 -> 0.0 -> 1.2) using 32 real 2N2222 transistors (2-BJT diff pairs),
          real passive RC double-bandpass filters (100k/5u, 1M/5u), passive RC EMA
          correlators (1M/2.5u), and dynamic u(t) feedback across 3 arms
          (SPICE_FROZEN_LOW, SPICE_FROZEN_HIGH, SPICE_DYNAMIC_V7) vs Python V7 twin.
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
EXP = ROOT / "experiments"
for p in (str(SRC), str(EXP)):
    if p not in sys.path:
        sys.path.insert(0, p)

from mem4ristor.metrics import calculate_continuous_entropy, calculate_pairwise_synchrony
from mem4ristor.v7 import HomeostaticConfig, HomeostaticMem4Network
from ngspice_locator import message_absence, trouver_ngspice

NGSPICE = trouver_ngspice()
RESULTS = ROOT / "experiments" / "spice" / "results"
FIG_DIR = ROOT / "figures"

N_NODES = 16
M_BA = 3
SEED = 42
DT = 0.05
T_END = 300.0
STEPS_TOTAL = int(round(T_END / DT))
PWL_DT = 0.5
SIGMA_V = 0.05
PHASES = [
    ("P1_I0.5", 0.5, 0.0, 100.0),
    ("P2_I0.0", 0.0, 100.0, 200.0),
    ("P3_I1.2", 1.2, 200.0, 300.0),
]

Q2N2222_MODEL = (
    ".model Q2N2222 NPN("
    "IS=1.434e-14 BF=255.9 VAF=74.03 IKF=0.2847 ISE=1.434e-14 NE=1.307 "
    "XTB=1.5 BR=6.092 ISC=0 NC=2 RC=1 CJC=7.306p CJE=22.01p TF=411.1p TR=46.91n)"
)


def _run_ngspice(netlist_path: Path) -> None:
    if not NGSPICE.exists():
        raise FileNotFoundError(message_absence(NGSPICE, "p33_spice_gilbert_v7.py requires ngspice."))
    res = subprocess.run(
        [str(NGSPICE), "-b", str(netlist_path)],
        capture_output=True,
        text=True,
        cwd=str(ROOT),
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"ngspice failed (rc={res.returncode}) on {netlist_path.name}:\n"
            f"STDOUT:\n{res.stdout[-1200:]}\nSTDERR:\n{res.stderr[-800:]}"
        )


def _parse_wrdata(path: Path, n_signals: int) -> tuple[np.ndarray, np.ndarray]:
    raw = np.loadtxt(path)
    if raw.ndim == 1:
        raw = raw[None, :]
    t = raw[:, 0]
    vals = np.column_stack([raw[:, 2 * k + 1] for k in range(n_signals)])
    return t, vals


def build_gilbert_netlist(
    out_dat: Path,
    *,
    temp_c: float = 27.0,
    vcc: float = 10.0,
    vee: float = -5.0,
    i_tail: float = 1.0e-3,
    r_load: float = 2000.0,
    r_deg: float = 2000.0,
    dv_vals: list[float] | None = None,
) -> Path:
    """Build 6-BJT 2N2222 Gilbert cell netlist sweeping V_u in [0, 1] V and V_dv."""
    if dv_vals is None:
        dv_vals = list(np.round(np.linspace(-1.5, 1.5, 13), 4))
    tag = f"p33_gilbert_T{int(round(temp_c))}_I{int(round(i_tail * 1e6))}u"
    cir_path = RESULTS / f"{tag}.cir"
    v_bias = 4.0

    lines = [
        f"* P33 Real 6-BJT 2N2222 Four-Quadrant Gilbert Cell (T={temp_c} C)",
        f".temp {temp_c}",
        Q2N2222_MODEL,
        f"VCC vcc 0 DC {vcc}",
        f"VEE vee 0 DC {vee}",
        f"VBIAS vbias 0 DC {v_bias}",
        "VU u_in 0 DC 0.0",
        "VUREF u_ref 0 DC 0.5",
        "VDV dv_in 0 DC 0.0",
        "",
        "* Linearized bottom differential pair Q5, Q6 with emitter degeneration",
        "B_XP in_xp 0 V = 0.5 * V(dv_in)",
        "B_XM in_xm 0 V = -0.5 * V(dv_in)",
        "Q5 c5 in_xp ex_p Q2N2222",
        "Q6 c6 in_xm ex_m Q2N2222",
        f"R_DEG5 ex_p tail {r_deg}",
        f"R_DEG6 ex_m tail {r_deg}",
        f"ITAIL tail vee DC {i_tail}",
        "",
        "* Resistive divider kappa = 100 / (515.6 + 100) = 0.162443 -> pi / (2*VT)",
        "R_D1P u_ref qp_b 515.6",
        "R_D2P qp_b vbias 100",
        "R_D1M u_in qm_b 515.6",
        "R_D2M qm_b vbias 100",
        "",
        "* Cross-coupled quad Q1..Q4",
        "Q1 out_p qp_b c5 Q2N2222",
        "Q2 out_m qm_b c5 Q2N2222",
        "Q3 out_p qm_b c6 Q2N2222",
        "Q4 out_m qp_b c6 Q2N2222",
        f"R_LP vcc out_p {r_load}",
        f"R_LM vcc out_m {r_load}",
        "",
        ".control",
        f"let n_dv = {len(dv_vals)}",
    ]

    # Sweep VU cleanly inside ngspice control block for each VDV step, stacking wrdata
    dat_posix = out_dat.as_posix()
    lines.append(f"rm -f {dat_posix}")
    first = True
    for dv in dv_vals:
        lines.append(f"alter VDV DC = {dv}")
        lines.append("dc VU 0.0 1.0 0.05")
        lines.append("let vout_diff = v(out_m) - v(out_p)")
        lines.append("let dv_col = vector(length(vout_diff)) * 0 + " + f"{dv}")
        lines.append("let i_vcc = -i(VCC)")
        if first:
            lines.append("set wr_vecnames")
            lines.append("set wr_singlescale")
            first = False
        else:
            lines.append("unset wr_vecnames")
            lines.append("set appendwrite")
        lines.append(f"wrdata {dat_posix} dv_col vout_diff i_vcc")
    lines.extend(["quit", ".endc", ".end"])
    cir_path.write_text("\n".join(lines), encoding="utf-8")
    return cir_path


def _parse_gilbert_wrdata(dat_path: Path, n_u: int = 21) -> list[dict]:
    rows = []
    for line in dat_path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s[0].isalpha():
            continue
        parts = s.split()
        if len(parts) >= 4:
            rows.append(
                {
                    "V_u": float(parts[0]),
                    "V_dv": float(parts[1]),
                    "V_out_diff": float(parts[2]),
                    "I_supply": float(parts[3]),
                }
            )
    return rows


def run_part1_gilbert() -> tuple[list[dict], list[dict], dict[str, float]]:
    # 1A. 2D sweep at 27 C (V_u in [0,1], V_dv in [-1.5, 1.5])
    dat_2d = RESULTS / "p33_gilbert_2d.dat"
    cir_2d = build_gilbert_netlist(dat_2d, temp_c=27.0)
    _run_ngspice(cir_2d)
    raw_2d = _parse_gilbert_wrdata(dat_2d)

    # Fit single linear gain scale from V_dv * tanh(pi*(0.5 - V_u)) -> V_out_diff
    v_u = np.array([r["V_u"] for r in raw_2d])
    v_dv = np.array([r["V_dv"] for r in raw_2d])
    v_out = np.array([r["V_out_diff"] for r in raw_2d])
    ideal_kernel = np.tanh(math.pi * (0.5 - v_u)) * v_dv
    gain_fit = float(np.dot(ideal_kernel, v_out) / np.dot(ideal_kernel, ideal_kernel))
    pred = gain_fit * ideal_kernel
    ss_res = float(np.sum((v_out - pred) ** 2))
    ss_tot = float(np.sum((v_out - np.mean(v_out)) ** 2))
    r2_2d = 1.0 - ss_res / ss_tot
    nrmse_2d = float(np.sqrt(np.mean((v_out - pred) ** 2)) / (np.max(v_out) - np.min(v_out)))
    p_static_mw = float(np.mean([r["I_supply"] for r in raw_2d]) * 15.0 * 1e3)

    assert r2_2d >= 0.99, f"Expected Gilbert R^2 >= 0.99, got {r2_2d:.5f}"

    dc_rows = []
    for r, id_k, pr in zip(raw_2d, ideal_kernel, pred):
        dc_rows.append(
            {
                "V_u": round(r["V_u"], 4),
                "V_dv": round(r["V_dv"], 4),
                "V_out_diff": round(r["V_out_diff"], 6),
                "ideal_scaled": round(float(pr), 6),
                "V_out_norm": round(r["V_out_diff"] / gain_fit, 6),
                "ideal_norm": round(float(id_k), 6),
                "I_supply_mA": round(r["I_supply"] * 1e3, 6),
            }
        )
    with open(FIG_DIR / "p33_gilbert_dc_sweep.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(dc_rows[0].keys()))
        w.writeheader()
        w.writerows(dc_rows)

    # Low-power check (VCC=5 V, VEE=-2.5 V, I_tail=50 uA)
    dat_lp = RESULTS / "p33_gilbert_lowpower.dat"
    cir_lp = build_gilbert_netlist(
        dat_lp, temp_c=27.0, vcc=5.0, vee=-2.5, i_tail=50.0e-6, r_load=10000.0, dv_vals=[-1.0, 0.0, 1.0]
    )
    _run_ngspice(cir_lp)
    raw_lp = _parse_gilbert_wrdata(dat_lp)
    p_lp_uw = float(np.mean([r["I_supply"] for r in raw_lp]) * 7.5 * 1e6)

    # 1B. Thermal sweep at 10 C, 27 C, 50 C (V_dv = +1.0 V)
    therm_rows = []
    for temp_c in (10.0, 27.0, 50.0):
        dat_t = RESULTS / f"p33_gilbert_T{int(temp_c)}.dat"
        cir_t = build_gilbert_netlist(dat_t, temp_c=temp_c, dv_vals=[1.0])
        _run_ngspice(cir_t)
        raw_t = _parse_gilbert_wrdata(dat_t)
        # Normalize at V_u=0 by ideal endpoint tanh(pi*0.5) so T=27C aligns directly on theory
        max_amp = max(abs(r["V_out_diff"]) for r in raw_t) / math.tanh(math.pi * 0.5)
        for r in raw_t:
            ideal_u = math.tanh(math.pi * (0.5 - r["V_u"]))
            therm_rows.append(
                {
                    "temp_C": temp_c,
                    "V_u": round(r["V_u"], 4),
                    "V_out_diff": round(r["V_out_diff"], 6),
                    "V_out_norm": round(r["V_out_diff"] / max_amp, 6),
                    "ideal_tanh": round(ideal_u, 6),
                }
            )
    with open(FIG_DIR / "p33_gilbert_thermal.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(therm_rows[0].keys()))
        w.writeheader()
        w.writerows(therm_rows)

    summary = {
        "r2_2d": r2_2d,
        "nrmse_2d": nrmse_2d,
        "gain_fit": gain_fit,
        "p_static_mw": p_static_mw,
        "p_lowpower_uw": p_lp_uw,
    }
    return dc_rows, therm_rows, summary


# --- Part 2: 16-Node Coupled Network with 32 Real 2N2222 BJTs + Passive RC Bandpass ---
def _make_pwl_noise_knots(seed: int = SEED) -> tuple[np.ndarray, np.ndarray]:
    """Generate piecewise-linear noise waveform matching Wiener variance sigma_v^2 * T."""
    rng = np.random.RandomState(seed + 500)
    n_knots = int(round(T_END / PWL_DT)) + 1
    t_knots = np.arange(n_knots, dtype=float) * PWL_DT
    # Integrate white noise variance over knot duration PWL_DT:
    # A zero-order-hold/PWL step of duration dt_k gives Var(int_0^dt_k I dt) ~ I^2 dt_k^2 * (2/3 for linear)
    # Matching step diffusion variance (sigma_v^2 * PWL_DT) with Gaussian knots -> sigma_pwl = sigma_v / sqrt(PWL_DT)
    vals = rng.normal(0.0, SIGMA_V / math.sqrt(PWL_DT), size=(n_knots, N_NODES))
    return t_knots, vals


def build_network_16node_netlist(
    adj: np.ndarray,
    hr_mask: np.ndarray,
    t_knots: np.ndarray,
    noise_knots: np.ndarray,
    arm: str,
    *,
    t_end: float = T_END,
) -> Path:
    """
    Build 16-node BA(m=3) NGSpice netlist with:
      - 32 real 2N2222 BJTs (2-BJT diff pair per node implementing tanh(pi*(0.5 - u)))
      - Real passive RC double-bandpass (100k/5uF tau=0.5s, 1M/5uF tau=5s)
      - Passive RC EMA correlator (1M/2.5uF tau=2.5s)
      - Dynamic u_i(t) clamp [0, 1] V or frozen u_init (0.05 / 0.99)
    """
    tag = f"p33_16node_{arm.lower()}"
    cir_path = RESULTS / f"{tag}.cir"
    cfg = HomeostaticConfig()
    d_eff = cfg.D * cfg.d_scale
    g_coup = cfg.coupling_gain

    if arm == "SPICE_FROZEN_LOW":
        u_init = 0.05
        dynamic_u = False
    elif arm == "SPICE_FROZEN_HIGH":
        u_init = 0.99
        dynamic_u = False
    elif arm == "SPICE_DYNAMIC_V7":
        u_init = 0.05
        dynamic_u = True
    else:
        raise ValueError(f"Unknown SPICE arm: {arm}")

    lines = [
        f"* P33 16-Node BA(m=3) Mem4ristor V7 Circuit — {arm}",
        Q2N2222_MODEL,
        "VCC vcc 0 DC 10.0",
        "VEE vee 0 DC -5.0",
        "VBIAS vbias 0 DC 4.0",
        "VUREF u_ref 0 DC 0.5",
        "R_REF u_ref 0 1Meg",
        "",
        "* Non-stationary 3-phase envelope: 0..100s=0.5, 100..200s=0.0, 200..300s=1.2",
        "V_ENV i_env 0 PWL(0 0.5 99.9 0.5 100.0 0.0 199.9 0.0 200.0 1.2 300.0 1.2)",
        "",
    ]

    # Node state capacitors + real passive RC bandpass + EMA RC
    deg = adj.sum(axis=1)
    for i in range(N_NODES):
        n_end = int(round(t_end / PWL_DT)) + 1
        pwl_pairs = " ".join(f"{t_knots[k]:.2f} {noise_knots[k, i]:.5f}" for k in range(n_end))
        lines.append(f"I_NOISE{i} 0 v{i} PWL({pwl_pairs})")
        stim_sign = -1.0 if hr_mask[i] else 1.0
        lines.append(f"B_STIM{i} 0 v{i} I = ({stim_sign:g}) * V(i_env)")

        # Membrane and recovery 1F integrators; unity-gain buffer isolates C_U from divider current
        lines.append(f"C_V{i} v{i} 0 1 IC=0")
        lines.append(f"C_W{i} w{i} 0 1 IC=0")
        if dynamic_u:
            lines.append(f"C_U{i} u{i} 0 1 IC={u_init:.4f}")
        else:
            lines.append(f"V_UFIX{i} u{i} 0 DC {u_init:.4f}")
        lines.append(f"E_UBUF{i} ubuf{i} 0 u{i} 0 1.0")

        # Real 2-BJT 2N2222 differential pair generating uf_i = tanh(pi*(0.5 - u_i)) + delta_leak
        # R_L = 10.039k and I_tail = 100uA gives full-scale 1.000V swing (BF=255.9 -> alpha=0.9961)
        lines.append(f"R_D1P{i} u_ref qb_p{i} 515.6")
        lines.append(f"R_D2P{i} qb_p{i} vbias 100")
        lines.append(f"R_D1M{i} ubuf{i} qb_m{i} 515.6")
        lines.append(f"R_D2M{i} qb_m{i} vbias 100")
        lines.append(f"Q_DP{i} uf_p{i} qb_p{i} etail{i} Q2N2222")
        lines.append(f"Q_DM{i} uf_m{i} qb_m{i} etail{i} Q2N2222")
        lines.append(f"ITAIL{i} etail{i} vee DC 100u")
        lines.append(f"R_LP{i} vcc uf_p{i} 10.039k")
        lines.append(f"R_LM{i} vcc uf_m{i} 10.039k")

        # Real passive RC double-bandpass on buffered node voltage (100k*5u=0.5s, 1M*5u=5.0s)
        lines.append(f"R_F{i} v{i} vf{i} 100k")
        lines.append(f"C_F{i} vf{i} 0 5u IC=0")
        lines.append(f"R_S{i} v{i} vs{i} 1Meg")
        lines.append(f"C_S{i} vs{i} 0 5u IC=0")
        lines.append(f"B_BP{i} bp{i} 0 V = V(vf{i}) - V(vs{i})")
        lines.append("")

    # Graph coupling + bandpass neighborhood mean + passive EMA RC correlators
    for i in range(N_NODES):
        nbrs = list(np.where(adj[i] > 0)[0])
        deg_i = max(int(deg[i]), 1)
        v_nb = " + ".join(f"V(v{j})" for j in nbrs) if nbrs else "0"
        bp_nb = " + ".join(f"V(bp{j})" for j in nbrs) if nbrs else "0"
        lines.append(f"B_BPNB{i} bpnb{i} 0 V = ({bp_nb}) / {deg_i}")
        lines.append(
            f"B_DV{i} 0 v{i} I = "
            f"V(v{i}) - V(v{i})*V(v{i})*V(v{i})/{cfg.v_cubic_divisor:g} "
            f"- V(w{i}) "
            f"+ {d_eff:g} * (V(uf_m{i}) - V(uf_p{i}) + {cfg.delta_leak:g}) * ({g_coup:g} * (({v_nb})/{deg_i} - V(v{i}))) "
            f"- {cfg.alpha_self:g}*tanh(V(v{i}))"
        )
        lines.append(f"B_DW{i} 0 w{i} I = {cfg.epsilon:g}*(V(v{i}) + {cfg.a:g} - {cfg.b:g}*V(w{i})) - V(w{i})/{cfg.tau_plasticity:g}")

        # Passive RC EMA correlator (tau_ema = 1Meg * 2.5uF = 2.5s, matching DT/beta_ema = 0.05/0.02)
        lines.append(f"B_P{i} p_in{i} 0 V = V(bp{i}) * V(bpnb{i})")
        lines.append(f"B_X2{i} x2_in{i} 0 V = V(bp{i}) * V(bp{i})")
        lines.append(f"B_Y2{i} y2_in{i} 0 V = V(bpnb{i}) * V(bpnb{i})")
        lines.append(f"R_EP{i} p_in{i} ep{i} 1Meg")
        lines.append(f"C_EP{i} ep{i} 0 2.5u IC=0")
        lines.append(f"R_EX{i} x2_in{i} ex{i} 1Meg")
        lines.append(f"C_EX{i} ex{i} 0 2.5u IC={cfg.ema_var_init:g}")
        lines.append(f"R_EY{i} y2_in{i} ey{i} 1Meg")
        lines.append(f"C_EY{i} ey{i} 0 2.5u IC={cfg.ema_var_init:g}")
        lines.append(
            f"B_RLOC{i} rloc{i} 0 V = V(ep{i}) / (sqrt(max(V(ex{i}) * V(ey{i}), 1e-18)) + {cfg.corr_eps:g})"
        )
        if dynamic_u:
            # Smooth anti-windup soft rail clamp [0, 1] V
            lines.append(
                f"B_DU{i} 0 u{i} I = {cfg.k_homeo:g} * (V(rloc{i}) - {cfg.r_target:g}) "
                f"+ 25.0 * (max(-V(u{i}), 0.0) - max(V(u{i}) - 1.0, 0.0))"
            )
        lines.append("")

    save_v = " ".join(f"v(v{i})" for i in range(N_NODES))
    save_u = " ".join(f"v(u{i})" for i in range(N_NODES))
    out_v = (RESULTS / f"{tag}_v.dat").as_posix()
    out_u = (RESULTS / f"{tag}_u.dat").as_posix()
    lines.extend(
        [
            f".save {save_v} {save_u}",
            ".options method=trap reltol=5e-3 abstol=1e-5 gmin=1e-10 itl4=400",
            f".tran {DT:g} {t_end:g} 0 0.1 uic",
            ".control",
            "run",
            f"wrdata {out_v} {save_v}",
            f"wrdata {out_u} {save_u}",
            "quit",
            ".endc",
            ".end",
        ]
    )
    cir_path.write_text("\n".join(lines), encoding="utf-8")
    return cir_path


def _interp_uniform(t_raw: np.ndarray, mat_raw: np.ndarray, t_grid: np.ndarray) -> np.ndarray:
    out = np.empty((len(t_grid), mat_raw.shape[1]), dtype=float)
    for col in range(mat_raw.shape[1]):
        out[:, col] = np.interp(t_grid, t_raw, mat_raw[:, col])
    return out


def _run_python_twin(adj: np.ndarray, hr_mask: np.ndarray, t_knots: np.ndarray, noise_knots: np.ndarray, arm: str):
    if arm == "PY_FROZEN_LOW":
        cfg = HomeostaticConfig(doubt_mode="frozen", u_init=0.05)
    elif arm == "PY_FROZEN_HIGH":
        cfg = HomeostaticConfig(doubt_mode="frozen", u_init=0.99)
    else:
        cfg = HomeostaticConfig(doubt_mode="homeostatic_comove", u_init=0.05, r_target=0.05)
    net = HomeostaticMem4Network(adj, config=cfg, seed=SEED, cold_start=True, heretic_mask=hr_mask)

    t_grid = np.arange(STEPS_TOTAL, dtype=float) * DT
    v_hist = np.empty((STEPS_TOTAL, N_NODES), dtype=float)
    u_hist = np.empty((STEPS_TOTAL, N_NODES), dtype=float)
    for step_idx, t_now in enumerate(t_grid):
        if t_now < 100.0:
            i_stim = 0.5
        elif t_now < 200.0:
            i_stim = 0.0
        else:
            i_stim = 1.2
        eta = np.array([np.interp(t_now, t_knots, noise_knots[:, j]) for j in range(N_NODES)])
        net.step(I_stimulus=i_stim, noise=eta)
        v_hist[step_idx] = net.v
        u_hist[step_idx] = net.u
    return t_grid, v_hist, u_hist


def run_part2_spice_16node() -> tuple[list[dict], dict[str, np.ndarray]]:
    adj = nx.to_numpy_array(nx.barabasi_albert_graph(N_NODES, M_BA, seed=SEED), dtype=float)
    rng_mask = np.random.RandomState(SEED)
    hr_mask = np.zeros(N_NODES, dtype=bool)
    hr_mask[rng_mask.choice(N_NODES, size=3, replace=False)] = True  # 18.75% heretics on N=16
    t_knots, noise_knots = _make_pwl_noise_knots(SEED)

    t_grid = np.arange(STEPS_TOTAL, dtype=float) * DT
    rows: list[dict] = []
    traces: dict[str, np.ndarray] = {"t": t_grid}

    # Run 3 NGSpice arms
    for arm in ("SPICE_FROZEN_LOW", "SPICE_FROZEN_HIGH", "SPICE_DYNAMIC_V7"):
        cir_path = build_network_16node_netlist(adj, hr_mask, t_knots, noise_knots, arm)
        _run_ngspice(cir_path)
        tag = f"p33_16node_{arm.lower()}"
        t_v, v_raw = _parse_wrdata(RESULTS / f"{tag}_v.dat", N_NODES)
        t_u, u_raw = _parse_wrdata(RESULTS / f"{tag}_u.dat", N_NODES)
        V = _interp_uniform(t_v, v_raw, t_grid)
        U = np.clip(_interp_uniform(t_u, u_raw, t_grid), 0.0, 1.0)
        traces[f"{arm}_u"] = U.mean(axis=1)
        for pname, _, t_s, t_e in PHASES:
            half = t_s + 0.5 * (t_e - t_s)
            mask = (t_grid >= half) & (t_grid < t_e)
            Vs = V[mask][::10]
            Us = U[mask][::10]
            rows.append(
                {
                    "backend": "NGSpice_46_2N2222",
                    "arm": arm,
                    "phase": pname,
                    "sync": round(float(calculate_pairwise_synchrony(Vs)), 5),
                    "u_mean": round(float(Us.mean()), 5),
                    "u_mid_frac": round(float(np.mean((Us >= 0.2) & (Us <= 0.8))), 5),
                    "sd_x": round(float(Vs.std(axis=1).mean()), 5),
                    "H_cont": round(float(np.mean([calculate_continuous_entropy(x) for x in Vs])), 5),
                }
            )

    # Run matching Python V7 twin
    for arm in ("PY_FROZEN_LOW", "PY_FROZEN_HIGH", "PY_DYNAMIC_V7"):
        _, V, U = _run_python_twin(adj, hr_mask, t_knots, noise_knots, arm)
        traces[f"{arm}_u"] = U.mean(axis=1)
        for pname, _, t_s, t_e in PHASES:
            half = t_s + 0.5 * (t_e - t_s)
            mask = (t_grid >= half) & (t_grid < t_e)
            Vs = V[mask][::10]
            Us = U[mask][::10]
            rows.append(
                {
                    "backend": "Python_V7",
                    "arm": arm,
                    "phase": pname,
                    "sync": round(float(calculate_pairwise_synchrony(Vs)), 5),
                    "u_mean": round(float(Us.mean()), 5),
                    "u_mid_frac": round(float(np.mean((Us >= 0.2) & (Us <= 0.8))), 5),
                    "sd_x": round(float(Vs.std(axis=1).mean()), 5),
                    "H_cont": round(float(np.mean([calculate_continuous_entropy(x) for x in Vs])), 5),
                }
            )

    with open(FIG_DIR / "p33_spice_3arm_metrics.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows, traces


def make_figure(
    dc_rows: list[dict],
    therm_rows: list[dict],
    net_rows: list[dict],
    traces: dict[str, np.ndarray],
    summary: dict[str, float],
) -> Path:
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.4), dpi=220)
    plt.rcParams.update({"font.size": 9.3})

    # Panel (a): 6-BJT 2N2222 Gilbert cell transfer slices
    ax = axes[0, 0]
    for dv_sel, color in [(-1.5, "#8e44ad"), (-0.75, "#2980b9"), (0.75, "#e67e22"), (1.5, "#c0392b")]:
        sub = [r for r in dc_rows if abs(r["V_dv"] - dv_sel) < 1e-3]
        us = [r["V_u"] for r in sub]
        v_meas = [r["V_out_norm"] for r in sub]
        v_id = [r["ideal_norm"] for r in sub]
        ax.plot(us, v_id, "--", color=color, lw=1.3, alpha=0.8)
        ax.plot(us, v_meas, "o", color=color, ms=4.2, label=f"dV={dv_sel:+.2f}V (2N2222)")
    ax.axvline(0.5, color="#555", ls=":", lw=1.0)
    ax.axhline(0.0, color="#555", ls=":", lw=1.0)
    ax.text(
        0.04,
        -1.35,
        f"2D fit R2={summary['r2_2d']:.5f}\nNRMSE={summary['nrmse_2d']*100:.2f}%\nP_LP={summary['p_lowpower_uw']:.0f} uW",
        fontsize=8.2,
        bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.9),
    )
    ax.set_xlabel("Control doubt voltage V_u (V)")
    ax.set_ylabel("Normalized output V_out / gain_fit")
    ax.set_title("(a) 6-BJT 2N2222 Gilbert cell vs ideal tanh(pi*(0.5-u))*dV")
    ax.legend(loc="upper right", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (b): Thermal drift of real 2N2222 differential pair (10..50 C)
    ax = axes[0, 1]
    u_ref_curve = [r["ideal_tanh"] for r in therm_rows if r["temp_C"] == 27.0]
    u_grid = [r["V_u"] for r in therm_rows if r["temp_C"] == 27.0]
    ax.plot(u_grid, u_ref_curve, "k--", lw=1.8, label="Ideal tanh(pi*(0.5-u))")
    for temp_c, color, marker in [(10.0, "#1f6feb", "o"), (27.0, "#2e8b57", "s"), (50.0, "#c0392b", "^")]:
        sub = [r for r in therm_rows if r["temp_C"] == temp_c]
        ax.plot([r["V_u"] for r in sub], [r["V_out_norm"] for r in sub], marker=marker, ms=3.8, lw=1.6, color=color, label=f"2N2222 T={temp_c:.0f} C")
    ax.set_xlabel("Control voltage V_u (V)")
    ax.set_ylabel("Normalized differential output")
    ax.set_title("(b) Thermal slope drift of 2N2222 pair (VT = kT/q)")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (c): 16-node NGSpice 3-phase dynamic u(t) vs Python V7 twin
    ax = axes[1, 0]
    t = traces["t"][::10]
    ax.axvspan(0, 100, color="#e8f4f8", alpha=0.6)
    ax.axvspan(100, 200, color="#f6f6f6", alpha=0.8)
    ax.axvspan(200, 300, color="#fdf0e6", alpha=0.6)
    ax.plot(t, traces["SPICE_FROZEN_HIGH_u"][::10], ":", color="#8e44ad", lw=1.4, label="SPICE frozen_high")
    ax.plot(t, traces["SPICE_FROZEN_LOW_u"][::10], ":", color="#7f8c8d", lw=1.4, label="SPICE frozen_low")
    ax.plot(t, traces["PY_DYNAMIC_V7_u"][::10], "--", color="#2e8b57", lw=1.8, label="Python V7 twin u(t)")
    ax.plot(t, traces["SPICE_DYNAMIC_V7_u"][::10], "-", color="#1f6feb", lw=2.1, label="NGSpice 32-BJT V7 u(t)")
    ax.text(50, 1.03, "P1: I=0.5", ha="center", fontsize=8.4)
    ax.text(150, 1.03, "P2: I=0.0", ha="center", fontsize=8.4)
    ax.text(250, 1.03, "P3: I=1.2", ha="center", fontsize=8.4)
    ax.set_ylim(-0.04, 1.12)
    ax.set_xlim(0, 300)
    ax.set_xlabel("Circuit time t (s)")
    ax.set_ylabel("Mean capacitor voltage V(u) (V)")
    ax.set_title("(c) 16-node BA(m=3) dynamic-u trajectory (NGSpice vs Python)")
    ax.legend(loc="center right", fontsize=7.6, framealpha=0.92)
    ax.grid(alpha=0.25)

    # Panel (d): 3-arm metric comparison
    ax = axes[1, 1]
    arm_order = ["SPICE_FROZEN_LOW", "SPICE_FROZEN_HIGH", "SPICE_DYNAMIC_V7", "PY_DYNAMIC_V7"]
    arm_labels = ["SPICE\nfrozen_low", "SPICE\nfrozen_high", "SPICE\ndyn_V7", "Python\ndyn_V7"]
    x = np.arange(len(arm_order))
    w = 0.25
    p1_s = [next(r["sync"] for r in net_rows if r["arm"] == a and r["phase"] == "P1_I0.5") for a in arm_order]
    p3_s = [next(r["sync"] for r in net_rows if r["arm"] == a and r["phase"] == "P3_I1.2") for a in arm_order]
    p2_sd = [next(r["sd_x"] for r in net_rows if r["arm"] == a and r["phase"] == "P2_I0.0") for a in arm_order]
    ax.bar(x - w, p1_s, width=w, color="#1f6feb", label="P1 sync (I=0.5)")
    ax.bar(x, p3_s, width=w, color="#2e8b57", label="P3 sync (I=1.2)")
    ax.bar(x + w, p2_sd, width=w, color="#c0392b", label="P2 quiet sd_x (I=0.0)")
    ax.set_xticks(x)
    ax.set_xticklabels(arm_labels, fontsize=8.3)
    ax.set_ylabel("Synchrony / Voltage dispersion sd_x")
    ax.set_title("(d) 16-node 3-arm protocol: SPICE 2N2222 vs Python V7")
    ax.legend(loc="upper right", fontsize=8.0, framealpha=0.92)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout(pad=1.6)
    out_png = FIG_DIR / "p33_spice_gilbert_v7.png"
    fig.savefig(out_png, dpi=220)
    plt.close(fig)
    return out_png


def _load_csv_float(path: Path, float_cols: tuple[str, ...]) -> list[dict]:
    with open(path, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for c in float_cols:
            if c in r and r[c] != "":
                r[c] = float(r[c])
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="P33 NGSpice 46 2N2222 Gilbert Cell & 16-Node V7")
    parser.add_argument("--replot", action="store_true", help="Replot figure from existing CSVs + SPICE/Python traces")
    args = parser.parse_args()
    RESULTS.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    if args.replot:
        dc_rows = _load_csv_float(FIG_DIR / "p33_gilbert_dc_sweep.csv", ("V_u", "V_dv", "V_out_diff", "ideal_scaled", "V_out_norm", "ideal_norm", "I_supply_mA"))
        therm_rows = _load_csv_float(FIG_DIR / "p33_gilbert_thermal.csv", ("temp_C", "V_u", "V_out_diff", "V_out_norm", "ideal_tanh"))
        net_rows = _load_csv_float(FIG_DIR / "p33_spice_3arm_metrics.csv", ("sync", "u_mean", "u_mid_frac", "sd_x", "H_cont"))
        v_out = np.array([r["V_out_diff"] for r in dc_rows])
        pred = np.array([r["ideal_scaled"] for r in dc_rows])
        r2_2d = 1.0 - float(np.sum((v_out - pred) ** 2) / np.sum((v_out - np.mean(v_out)) ** 2))
        nrmse_2d = float(np.sqrt(np.mean((v_out - pred) ** 2)) / (np.max(v_out) - np.min(v_out)))
        # Re-read cached .dat for low power & traces
        raw_lp = _parse_gilbert_wrdata(RESULTS / "p33_gilbert_lowpower.dat")
        p_lp_uw = float(np.mean([r["I_supply"] for r in raw_lp]) * 7.5 * 1e6)
        summary = {"r2_2d": r2_2d, "nrmse_2d": nrmse_2d, "p_lowpower_uw": p_lp_uw}
        t_grid = np.arange(STEPS_TOTAL, dtype=float) * DT
        traces = {"t": t_grid}
        for arm in ("SPICE_FROZEN_LOW", "SPICE_FROZEN_HIGH", "SPICE_DYNAMIC_V7"):
            t_u, u_raw = _parse_wrdata(RESULTS / f"p33_16node_{arm.lower()}_u.dat", N_NODES)
            traces[f"{arm}_u"] = np.clip(_interp_uniform(t_u, u_raw, t_grid), 0.0, 1.0).mean(axis=1)
        adj = nx.to_numpy_array(nx.barabasi_albert_graph(N_NODES, M_BA, seed=SEED), dtype=float)
        rng_mask = np.random.RandomState(SEED)
        hr_mask = np.zeros(N_NODES, dtype=bool)
        hr_mask[rng_mask.choice(N_NODES, size=3, replace=False)] = True
        t_knots, noise_knots = _make_pwl_noise_knots(SEED)
        _, _, U_py = _run_python_twin(adj, hr_mask, t_knots, noise_knots, "PY_DYNAMIC_V7")
        traces["PY_DYNAMIC_V7_u"] = U_py.mean(axis=1)
    else:
        dc_rows, therm_rows, summary = run_part1_gilbert()
        net_rows, traces = run_part2_spice_16node()

    png = make_figure(dc_rows, therm_rows, net_rows, traces, summary)
    print(
        f"P33 complete. Gilbert R2={summary['r2_2d']:.5f}, NRMSE={summary['nrmse_2d']*100:.2f}%, "
        f"LP={summary['p_lowpower_uw']:.1f} uW. Figure saved to {png}"
    )


if __name__ == "__main__":
    main()
