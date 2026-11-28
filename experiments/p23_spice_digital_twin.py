#!/usr/bin/env python3
"""
P23 -- Jumeau numerique exact du circuit SPICE de Paper B (27 novembre 2026, Claude
Opus 5.5, demande de Julien -- avis externe Qwen, points A6/A7)

------------------------------------------------------------------------------------------
POURQUOI
------------------------------------------------------------------------------------------
Paper B affirme que le bruit thermique analogique (SPICE) fait sortir de la dead zone
(H 1.38 -> 4.30 bits, BA m=5, N=64) alors que le bruit gaussien numerique « ne le peut
pas, meme a 270x l'amplitude equivalente » ; il en conclut a une difference de NATURE
du bruit. Mais la comparaison oppose deux modeles differents : les netlists archives
(experiments/spice/results/mc50_*.cir) ont le doute fige a sigma_base = 0.05 (couplage
attractif fixe, f ~ +0.90), aucun stimulus, aucun heretique ; le cote Python etait le
modele complet (I_stim = 0.5, heretiques, doute dynamique).

Ce script integre EXACTEMENT les equations des netlists (generate_netlist de
spice_noise_resonance.py) par Euler a dt = 0.05, avec un bruit gaussien numerique de
meme statistique que trnoise(eta dt 0 0) : un courant d'ecart-type eta, tire a chaque
pas et tenu pendant le pas, injecte dans C_v. Meme graphe, memes conditions initiales,
memes facteurs d'echelle, meme metrique (H continue moyennee sur les 25 % finaux).

  T1 : a m = 5, le bruit NUMERIQUE reproduit-il l'echappement (points A, B, C) ?
  T2 : le meme circuit montre-t-il une dependance au degre (m = 1, 2, 3, 5, 8) ?
  --spice K : recoupe le jumeau par K vrais runs ngspice par point (A, B a m=5 ; et
              A, B a m=2 pour T2).

Sortie : figures/p23_spice_digital_twin.csv (+ figures/p23_spice_crosscheck.csv si --spice)
Usage  : python experiments/p23_spice_digital_twin.py [--spice 5]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, HERE)
from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402
from limit02_topology_sweep import make_ba  # noqa: E402  (meme generateur que les netlists)
from spice_dead_zone_test import (  # noqa: E402
    PHYS, N, T_END, DT, SEED, TAIL_FRAC, compute_scale_factors, parse_wrdata)

NORM = "degree_linear"
C_CLIP = (0.1, 5.0)
N_SEEDS = 50
POINTS = [("A", 0.10, 0.00), ("B", 0.50, 0.00), ("C", 0.50, 0.10)]
M_VALUES = [1, 2, 3, 5, 8]
OUT = os.path.join(HERE, "..", "figures", "p23_spice_digital_twin.csv")
OUT_X = os.path.join(HERE, "..", "figures", "p23_spice_crosscheck.csv")


def setup(m: int):
    """Graphe, conditions initiales et echelles EXACTEMENT comme spice_mismatch_50seeds.py."""
    adj = make_ba(N, m=m, seed=SEED)
    init_v = np.random.RandomState(SEED).uniform(-1.0, 1.0, N)
    return adj, init_v, compute_scale_factors(adj, NORM)


def c_values(sigma: float, k: int) -> np.ndarray:
    if sigma == 0.0:
        return np.ones(N)
    rng = np.random.RandomState(SEED + 3000 + k * 31 + int(sigma * 1000))
    return np.clip(rng.normal(1.0, sigma, N), *C_CLIP)


def twin(adj, scale, init_v, eta, c_vals, seed):
    a, b, eps, alpha = PHYS["a"], PHYS["b"], PHYS["eps"], PHYS["alpha"]
    eps_u, sb, delta, cub = PHYS["eps_u"], PHYS["sigma_base"], PHYS["leak_delta"], PHYS["v_cubic_divisor"]
    D_uni = PHYS["D"] / np.sqrt(N)
    deg = adj.sum(axis=1)
    rng = np.random.default_rng(seed)
    v, w, u = init_v.copy(), np.zeros(N), np.full(N, sb)
    n_steps = int(round(T_END / DT)) + 1
    tail = int(n_steps * (1 - TAIL_FRAC))
    H = []
    for k in range(1, n_steps):
        lap = adj @ v - deg * v
        i_dv = (v - v ** 3 / cub - w + D_uni * scale * (np.tanh(np.pi * (0.5 - u)) + delta) * lap
                - alpha * np.tanh(v))
        noise = eta * rng.standard_normal(N)          # trnoise(eta, dt) : courant tenu sur le pas
        dw = eps * (v + a - b * w)                    # Euler explicite : tout avec l'etat au debut du pas
        v = v + (i_dv + noise) / c_vals * DT
        w = w + dw * DT
        u = u + eps_u * (sb - u) * DT
        if k >= tail:
            H.append(calculate_continuous_entropy(v))
    return float(np.mean(H))


def spice_run(adj, scale, init_v, eta, c_vals, tag):
    from spice_noise_resonance import generate_netlist, run_ngspice
    from spice_dead_zone_test import RESULTS  # noqa: F401
    path = generate_netlist(adj, scale, init_v, T_END, DT, tag, noise_amp=eta, c_values=c_vals)
    run_ngspice(path)
    _, v_sp = parse_wrdata(path.with_suffix(".dat"))
    n = v_sp.shape[0]
    return float(np.mean([calculate_continuous_entropy(v_sp[k]) for k in range(int(n * (1 - TAIL_FRAC)), n)]))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--spice", type=int, default=0, help="nb de vrais runs ngspice par point")
    args = ap.parse_args()

    rows = []
    t0 = time.time()
    for m in M_VALUES:
        adj, init_v, scale = setup(m)
        pts = POINTS if m == 5 else POINTS[:2]
        for name, eta, sigma in pts:
            hs = np.array([twin(adj, scale, init_v, eta, c_values(sigma, k), 1000 + k)
                           for k in range(N_SEEDS)])
            rows.append({"m": m, "point": name, "eta": eta, "sigma_C": sigma, "n": N_SEEDS,
                         "H_mean": float(hs.mean()), "H_std": float(hs.std(ddof=1))})
            print(f"  jumeau  m={m}  {name} (eta={eta}, sC={sigma})  H = {hs.mean():.3f} +/- {hs.std(ddof=1):.3f}"
                  f"   [{time.time()-t0:.0f}s]")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"  CSV -> {OUT}")

    if args.spice:
        xs = []
        for m in (5, 2):
            adj, init_v, scale = setup(m)
            for name, eta, sigma in POINTS[:2]:
                hs = [spice_run(adj, scale, init_v, eta, c_values(sigma, k),
                                f"p23_{name}_BA_m{m}_N{N}_eta{eta:g}_s{k}") for k in range(args.spice)]
                xs.append({"m": m, "point": name, "eta": eta, "n": len(hs),
                           "H_spice_mean": float(np.mean(hs)), "H_spice_std": float(np.std(hs, ddof=1))})
                print(f"  ngspice m={m}  {name} (eta={eta})  H = {np.mean(hs):.3f} +/- {np.std(hs, ddof=1):.3f}"
                      f"   [{time.time()-t0:.0f}s]")
        with open(OUT_X, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(xs[0]))
            w.writeheader()
            for r in xs:
                w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
        print(f"  CSV -> {OUT_X}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
