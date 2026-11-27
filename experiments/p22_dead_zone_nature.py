#!/usr/bin/env python3
"""
P22 -- Nature de la « dead zone » endogene (27 novembre 2026, Claude Opus 5.5,
demande de Julien -- avis externe Qwen, point A4)

------------------------------------------------------------------------------------------
POURQUOI
------------------------------------------------------------------------------------------
Le preprint appelle le regime a haut degre « consensus » (« locks into consensus »,
« consensus overload », « forced consensus ») alors que tab:ba_m_sweep montre une
synchronie de paires ~0. Qwen (A4) : ce qui s'effondre serait la plage dynamique
(quenching d'amplitude), pas l'independance. Ce script mesure, sur le protocole EXACT de
tab:ba_m_sweep (experiments/scratch/limit02_regime_map_functional.py : BA, N=100,
3000 pas, queue 25 %, I_stim=0, cold start, degree_linear), ce que font les noeuds :

  sync          synchronie de paires (Pearson, meme fonction que la table)
  h_cont        entropie continue spatiale (meme calcul que la table)
  amp_t         amplitude temporelle : ecart-type de v(t) par noeud, moyenne sur les noeuds
  range_t       plage temporelle : max - min de v(t) par noeud, moyenne sur les noeuds
  spread_x      dispersion spatiale : ecart-type de v entre noeuds, moyenne dans le temps
  v_mean        valeur moyenne de v
  u_mean        doute moyen en fin de queue
  iqr_x         ecart interquartile spatial de v, moyenne dans le temps
  bins_occ      nombre de bins occupes (100 bins sur [-3, 3], comme h_cont), moyenne dans le temps
  top3_share    part des noeuds dans les 3 bins les plus peuples, moyenne dans le temps

Deux variantes : recablage par defaut du coeur (rewire_threshold=0.8, comme la table
publiee) et graphe fige (rewire_threshold=999, cf. audit Fable du 11/11).

Sortie : figures/p22_dead_zone_nature.csv (1 ligne par (rewire, m)) -- Guardian.
Usage  : python experiments/p22_dead_zone_nature.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
sys.path.insert(0, os.path.join(HERE, "scratch"))
from mem4ristor.core import Mem4Network  # noqa: E402
from mem4ristor.metrics import (  # noqa: E402
    calculate_continuous_entropy, calculate_pairwise_synchrony)
from limit02_regime_map_functional import make_ba  # noqa: E402  (meme generateur que la table)

N, STEPS, TAIL_FRAC, I_STIM = 100, 3000, 0.25, 0.0
SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]   # memes graines que la table
M_VALUES = [1, 2, 3, 4, 5, 6, 8, 10, 15]
REWIRE = {"default": 0.8, "frozen": 999.0}
OUT = os.path.join(HERE, "..", "figures", "p22_dead_zone_nature.csv")


def run_one(adj, seed, rewire):
    net = Mem4Network(size=10, heretic_ratio=0.15, seed=seed, adjacency_matrix=adj.copy(),
                      coupling_norm="degree_linear", cold_start=True,
                      rewire_threshold=rewire)
    tail = int(STEPS * (1 - TAIL_FRAC))
    V = []
    for step in range(STEPS):
        net.step(I_stimulus=I_STIM)
        if step >= tail:
            V.append(net.v.copy())
    V = np.asarray(V)
    edges = np.linspace(-3, 3, 101)
    counts = np.array([np.sort(np.histogram(v, edges)[0])[::-1] for v in V[::10]])
    q75, q25 = np.percentile(V, [75, 25], axis=1)
    return {
        "sync": calculate_pairwise_synchrony(V),
        "h_cont": float(np.mean([calculate_continuous_entropy(v) for v in V[::10]])),
        "amp_t": float(V.std(axis=0).mean()),
        "range_t": float((V.max(axis=0) - V.min(axis=0)).mean()),
        "spread_x": float(V.std(axis=1).mean()),
        "v_mean": float(V.mean()),
        "u_mean": float(np.mean(net.model.u)),
        "iqr_x": float(np.mean(q75 - q25)),
        "bins_occ": float((counts > 0).sum(axis=1).mean()),
        "top3_share": float(counts[:, :3].sum(axis=1).mean() / N),
    }


def main() -> int:
    rows = []
    for tag, rw in REWIRE.items():
        for m in M_VALUES:
            res = [run_one(make_ba(N, m, s), s, rw) for s in SEEDS]
            row = {"rewire": tag, "m": m, "n": len(res)}
            for k in res[0]:
                row[k] = float(np.mean([r[k] for r in res]))
            rows.append(row)
            print(f"  {tag:<7} m={m:>2}  sync={row['sync']:+.3f}  H={row['h_cont']:.2f}  "
                  f"amp_t={row['amp_t']:.3f}  range_t={row['range_t']:.3f}  "
                  f"spread_x={row['spread_x']:.3f}  v={row['v_mean']:+.3f}  u={row['u_mean']:.3f}  "
                  f"iqr={row['iqr_x']:.3f}  bins={row['bins_occ']:.1f}  top3={row['top3_share']:.2f}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n  CSV -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
