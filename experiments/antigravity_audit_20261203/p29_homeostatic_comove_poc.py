#!/usr/bin/env python3
"""
p29 — POC Doute Homeostatique par Co-Mouvement (Audit Antigravity, 2026-12-03).

POURQUOI
--------
Le doute actuel (du ~ +|Lv| - u) forme une boucle POSITIVE avec la repulsion :
des que u > 0.5, le reseau diverge -> |Lv| monte -> u sature a 1.0 (97-99% du temps,
audit Fable §3) et devient indiscernable d'un u gele haut (Qwen A1).

L'idee testee ici inverse le principe en boucle HOMEOSTATIQUE NEGATIVE sur un
observable 100% physique et invariant d'echelle : la correlation locale de co-mouvement
(double filtre RC passe-bande sur v_i(t) et sa moyenne de voisinage) :
  - Si un noeud bouge en meute avec ses voisins (rho_i > r*) -> u_i monte (repulsion).
  - Si le noeud diverge deja (rho_i < r*) -> u_i redescend (ecoute / attraction).

CRITERES PRE-ENREGISTRES (poses AVANT execution, 10 graines, BA m=3 et BA m=5)
------------------------------------------------------------------------------
Protocole non stationnaire (9000 pas, vrai moyennage l_v = 4*(v_bar - v), lam_int=0) :
  Phase 1 (t=0..2999)    : I_stim = 0.5 (forcage modere)
  Phase 2 (t=3000..5999) : I_stim = 0.0 (retour au calme)
  Phase 3 (t=6000..8999) : I_stim = 1.2 (forcage fort)

Mesures sur la seconde moitie de chaque phase (150 instantanes, pas de 10) :
  G1 (Anti-synchro sous forcage) : en Phase 1 ET Phase 3, obs_comove reduit sync
     d'au moins 0.35 par rapport a frozen_low (moyenne 10 graines).
  G2 (Retour au calme en Phase 2) : en Phase 2 (I=0), u_mean redescend d'au moins 0.20
     sous sa valeur de Phase 1 ET sd_x diminue d'au moins 40% vs frozen_high.
  G3 (Vie au milieu) : u_mid_frac (part dans [0.2, 0.8]) >= 10% dans au moins 2/3 phases.
  G4 (Reactivation en Phase 3) : u_mean remonte d'au moins +0.15 vs Phase 2.
  G5 (Invariance topologique) : G1-G4 passent aussi sur BA m=5 (degre moyen ~10).

SORTIE : experiments/antigravity_audit_20261203/p29_homeostatic_comove.csv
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
sys.path.insert(0, str(ROOT / "src"))

from mem4ristor.metrics import (  # noqa: E402
    calculate_continuous_entropy,
    calculate_pairwise_synchrony,
)

SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]
N = 100
DT = 0.05
D_EFF = 0.15 / np.sqrt(N)
SIGMA_V = 0.05
PHASES = [
    ("P1_I0.5", 0.5, 0, 3000),
    ("P2_I0.0", 0.0, 3000, 6000),
    ("P3_I1.2", 1.2, 6000, 9000),
]
ARMS = ["frozen_low", "frozen_high", "current_pos", "obs_comove_r005", "obs_comove_r000"]


def run_one(adj: np.ndarray, arm: str, seed: int) -> dict[str, dict[str, float]]:
    rng = np.random.RandomState(seed)
    deg = adj.sum(axis=1)
    W_mean = adj / np.maximum(deg, 1.0)[:, None]
    L_norm = np.diag(np.full(N, 4.0)) - W_mean * 4.0

    # Masque heretique identique entre tous les bras (15%)
    hr_mask = np.zeros(N, dtype=bool)
    hr_mask[rng.choice(N, int(0.15 * N), replace=False)] = True

    # Pre-tirer le bruit pour que tous les bras voient exactement le meme flux stochastique
    total_steps = 9000
    noise_stream = rng.normal(0.0, SIGMA_V, (total_steps, N)) / np.sqrt(DT)

    v = np.zeros(N)
    w = np.zeros(N)
    if arm == "frozen_low":
        u = np.full(N, 0.05)
    elif arm == "frozen_high":
        u = np.full(N, 0.99)
    else:
        u = np.full(N, 0.05)

    # Filtre RC passe-bande 100% observable sur v(t) pour obs_comove
    v_fast = v.copy()
    v_slow = v.copy()
    ema_p = np.zeros(N)
    ema_x2 = np.full(N, 0.05)
    ema_y2 = np.full(N, 0.05)
    r_target = 0.05 if arm == "obs_comove_r005" else 0.00

    phase_snaps = {p[0]: {"v": [], "u": []} for p in PHASES}

    for pname, I_stim, t_start, t_end in PHASES:
        half = t_start + (t_end - t_start) // 2
        I_eff = np.full(N, float(I_stim))
        I_eff[hr_mask] *= -1.0

        for t in range(t_start, t_end):
            lv = -(L_norm @ v)
            uf = np.tanh(np.pi * (0.5 - u)) + 0.01
            eta = noise_stream[t]

            dv = v - (v ** 3) / 5.0 - w + I_eff + D_EFF * uf * lv - 0.15 * np.tanh(v) + eta
            dw = 0.08 * (v + 0.7 - 0.8 * w) - w / 1000.0

            v = v + dv * DT
            w = w + dw * DT

            if arm == "current_pos":
                sig = np.abs(lv)
                eps_ad = 0.02 * np.clip(1.0 + 2.0 * np.clip(sig, 0.0, 100.0), 1.0, 5.0)
                du = (eps_ad * (sig + 0.05 - u)) / 10.0
                u = np.clip(u + du * DT, 0.0, 1.0)
            elif arm in ("obs_comove_r005", "obs_comove_r000"):
                v_fast = v_fast + (v - v_fast) * (DT / 0.5)
                v_slow = v_slow + (v - v_slow) * (DT / 5.0)
                bp = v_fast - v_slow
                bp_nb = W_mean @ bp
                beta = 0.02
                ema_p = (1.0 - beta) * ema_p + beta * (bp * bp_nb)
                ema_x2 = (1.0 - beta) * ema_x2 + beta * (bp ** 2)
                ema_y2 = (1.0 - beta) * ema_y2 + beta * (bp_nb ** 2)
                local_r = ema_p / (np.sqrt(ema_x2 * ema_y2) + 1e-6)
                u = np.clip(u + 0.4 * (local_r - r_target) * DT, 0.0, 1.0)

            if t >= half and (t - half) % 10 == 0:
                phase_snaps[pname]["v"].append(v.copy())
                phase_snaps[pname]["u"].append(u.copy())

    metrics = {}
    for pname, _, _, _ in PHASES:
        V = np.asarray(phase_snaps[pname]["v"])
        U = np.asarray(phase_snaps[pname]["u"])
        metrics[pname] = {
            "sync": float(calculate_pairwise_synchrony(V)),
            "u_mean": float(U.mean()),
            "u_mid_frac": float(np.mean((U >= 0.2) & (U <= 0.8))),
            "sd_x": float(V.std(axis=1).mean()),
            "H_cont": float(np.mean([calculate_continuous_entropy(x) for x in V])),
        }
    return metrics


def evaluate_gates(agg: dict, arm_name: str, topo: str) -> dict[str, bool]:
    p1 = agg[(topo, arm_name, "P1_I0.5")]
    p2 = agg[(topo, arm_name, "P2_I0.0")]
    p3 = agg[(topo, arm_name, "P3_I1.2")]
    fl1 = agg[(topo, "frozen_low", "P1_I0.5")]
    fl3 = agg[(topo, "frozen_low", "P3_I1.2")]
    fh2 = agg[(topo, "frozen_high", "P2_I0.0")]

    g1 = ((fl1["sync_mean"] - p1["sync_mean"]) >= 0.35) and ((fl3["sync_mean"] - p3["sync_mean"]) >= 0.35)
    g2 = ((p1["u_mean_mean"] - p2["u_mean_mean"]) >= 0.20) and (p2["sd_x_mean"] <= 0.60 * fh2["sd_x_mean"])
    n_mid = sum(1 for px in (p1, p2, p3) if px["u_mid_frac_mean"] >= 0.10)
    g3 = n_mid >= 2
    g4 = (p3["u_mean_mean"] - p2["u_mean_mean"]) >= 0.15
    return {"G1": g1, "G2": g2, "G3": g3, "G4": g4, "ALL": (g1 and g2 and g3 and g4)}


def main() -> int:
    t0 = time.time()
    rows = []
    agg = {}
    for m in (3, 5):
        topo = f"BA_m{m}"
        print("=" * 100)
        print(f"TOPOLOGIE : {topo} (N={N}, 10 graines, vrai moyennage l_v = 4*(v_bar - v), lam_int=0)")
        print("=" * 100)
        graphs = [nx.to_numpy_array(nx.barabasi_albert_graph(N, m, seed=s), dtype=float) for s in SEEDS]

        for arm in ARMS:
            seed_res = [run_one(adj, arm, s) for adj, s in zip(graphs, SEEDS)]
            line = f"  {arm:<16}"
            for pname, _, _, _ in PHASES:
                entry = {"topo": topo, "arm": arm, "phase": pname, "n_seeds": len(SEEDS)}
                for key in ("sync", "u_mean", "u_mid_frac", "sd_x", "H_cont"):
                    vals = [r[pname][key] for r in seed_res]
                    entry[f"{key}_mean"] = float(np.mean(vals))
                    entry[f"{key}_std"] = float(np.std(vals, ddof=1))
                rows.append(entry)
                agg[(topo, arm, pname)] = entry
                line += (f" | {pname}: sync={entry['sync_mean']:+.2f} "
                         f"u={entry['u_mean_mean']:.2f}(mid={entry['u_mid_frac_mean']*100:2.0f}%) "
                         f"sd={entry['sd_x_mean']:.2f}")
            print(line)

    out_csv = HERE / "p29_homeostatic_comove.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.8g}" if isinstance(v, float) else v) for k, v in r.items()})

    print("\n" + "=" * 100)
    print("VERDICTS PRE-ENREGISTRES (G1-G5)")
    print("=" * 100)
    for arm_name in ("obs_comove_r005", "obs_comove_r000"):
        v3 = evaluate_gates(agg, arm_name, "BA_m3")
        v5 = evaluate_gates(agg, arm_name, "BA_m5")
        g5 = v3["ALL"] and v5["ALL"]
        print(f"  [{arm_name}]")
        for topo, v in (("BA_m3", v3), ("BA_m5", v5)):
            p1, p2, p3 = agg[(topo, arm_name, "P1_I0.5")], agg[(topo, arm_name, "P2_I0.0")], agg[(topo, arm_name, "P3_I1.2")]
            fl1, fl3 = agg[(topo, "frozen_low", "P1_I0.5")], agg[(topo, "frozen_low", "P3_I1.2")]
            fh2 = agg[(topo, "frozen_high", "P2_I0.0")]
            print(f"    {topo}: G1={'PASS' if v['G1'] else 'FAIL'} (dsync P1={fl1['sync_mean']-p1['sync_mean']:+.2f}, P3={fl3['sync_mean']-p3['sync_mean']:+.2f}) | "
                  f"G2={'PASS' if v['G2'] else 'FAIL'} (du={p1['u_mean_mean']-p2['u_mean_mean']:+.2f}, sd_ratio={p2['sd_x_mean']/fh2['sd_x_mean']:.2f}) | "
                  f"G3={'PASS' if v['G3'] else 'FAIL'} (mids={p1['u_mid_frac_mean']*100:.0f}%/{p2['u_mid_frac_mean']*100:.0f}%/{p3['u_mid_frac_mean']*100:.0f}%) | "
                  f"G4={'PASS' if v['G4'] else 'FAIL'} (du32={p3['u_mean_mean']-p2['u_mean_mean']:+.2f})")
        print(f"    => G5 (Invariance BA_m3 & BA_m5) : {'PASS' if g5 else 'FAIL'}")

    print(f"\n[OK] p29 termine en {time.time() - t0:.1f}s -> {out_csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
