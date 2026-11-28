#!/usr/bin/env python3
"""P24 — Les heretiques ont besoin d'un stimulus (avis Qwen B4, 2026-11-28).

Question : que font les heretiques (heretic_ratio = 0.15) sur la grille 10x10 ?
Mecanisme : un heretique recoit le stimulus avec la polarite INVERSEE
(dynamics.py : I_eff[heretic_mask] *= -1). A I_stimulus = 0, -0 = 0 : ils ne
peuvent rien faire. Le quick-start du README tournait pourtant a I = 0.

Protocole : EXACTEMENT celui de verify_table1_preprint.py (tab:scaling, 4.09 bits) :
lattice 10x10, 3000 pas, cold start, 10 graines canoniques, H = moyenne sur les
25 derniers %, synchronie de Pearson sur la meme fenetre. Seuls les heretiques varient :
  HR15    heretic_ratio = 0.15 (la configuration publiee)
  ERASED  meme reseau, masque efface apres l'initialisation -> MEME flux aleatoire.
          C'est le controle propre : toute difference avec HR15 est l'effet des
          heretiques, et rien d'autre.
  HR0     heretic_ratio = 0 (comparaison naive : le placement des heretiques consomme
          des tirages aleatoires, donc decale le bruit -- difference de realisation,
          pas de dynamique).

Resultat (2026-11-28) :
  I = 0   : HR15 et ERASED identiques BIT A BIT (no-op exact).
  I = 0.5 : HR15 H = 4.086, sync = 0.036 ; ERASED H = 3.547, sync = 0.656.
            Les heretiques sont essentiels sous stimulus.
Piege mesure : l'entropie d'un INSTANTANE final, sur une graine, peut pointer dans
le mauvais sens (graine 42, I = 0.5, cold start, net.calculate_entropy() apres 3000
pas : 4.37 avec heretic_ratio = 0.15, 4.64 avec heretic_ratio = 0), parce que sans
heretiques le reseau oscille de facon synchrone et l'instantane tombe n'importe ou
dans le cycle. La synchronie, ou H moyenne sur la fenetre, montre l'effet.

Sortie : figures/p24_heretics_drive.csv
"""
import csv
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from mem4ristor.core import Mem4Network  # noqa: E402
from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402

STEPS = 3000
WARM = int(STEPS * 0.75)
SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]
OUT = os.path.join(HERE, "..", "figures", "p24_heretics_drive.csv")


def pairwise_sync(vh):
    c = np.corrcoef(np.asarray(vh).T)
    iu = np.triu_indices(c.shape[0], 1)
    return float(np.nanmean(c[iu]))


def run(mode, seed, I):
    net = Mem4Network(size=10, heretic_ratio=0.0 if mode == "HR0" else 0.15,
                      seed=seed, cold_start=True)
    if mode == "ERASED":
        net.model.heretic_mask[:] = False
    vh, v_final = [], None
    for t in range(STEPS):
        net.step(I_stimulus=I)
        if t >= WARM:
            vh.append(net.v.copy())
    v_final = net.v.copy()
    return (float(np.mean([calculate_continuous_entropy(v) for v in vh])),
            pairwise_sync(vh), v_final)


def main():
    rows = []
    finals = {}
    for I in (0.5, 0.0):
        for mode in ("HR15", "ERASED", "HR0"):
            res = [run(mode, s, I) for s in SEEDS]
            H = np.array([r[0] for r in res])
            S = np.array([r[1] for r in res])
            finals[(I, mode)] = [r[2] for r in res]
            rows.append([I, mode, H.mean(), H.std(), S.mean(), S.std(), len(SEEDS)])
            print(f"I={I} {mode:<7} H = {H.mean():.3f} +/- {H.std():.3f}   "
                  f"sync = {S.mean():.4f} +/- {S.std():.4f}", flush=True)
    for I in (0.5, 0.0):
        d = max(float(np.max(np.abs(a - b)))
                for a, b in zip(finals[(I, "HR15")], finals[(I, "ERASED")]))
        print(f"I={I} : max|v_final HR15 - ERASED| sur 10 graines = {d:.3e}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["I_stimulus", "mode", "H_mean", "H_std", "sync_mean", "sync_std", "n_seeds"])
        w.writerows(rows)
    print(f"[csv] {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
