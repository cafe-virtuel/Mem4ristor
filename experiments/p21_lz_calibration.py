#!/usr/bin/env python3
"""
P21 -- Etalonnage de la metrique C_LZ publiee (27 novembre 2026, Claude Opus 5.5,
demande de Julien -- avis externe Qwen, point A3 ; audit externe du 02/08, point I6)

------------------------------------------------------------------------------------------
POURQUOI
------------------------------------------------------------------------------------------
Le preprint lit C_LZ sur une echelle absolue : « ~0 structured/predictable ; ~1 random
walk » (sec:traj_minimality), « chaotic quadrant » au-dessus de 1.6, « structured » sous
0.85. Or calculate_temporal_lz_complexity (metrics.py) :
  - fait un parsing par dictionnaire de phrases (type LZ78), pas l'algorithme LZ76 ;
  - discretise en 5 symboles mais normalise par log2(T)/T, la normalisation d'un alphabet
    BINAIRE -- une sequence aleatoire a 5 symboles ne tend donc pas vers 1.
Ce script applique la fonction TELLE QUELLE (aucune modification du coeur) a des signaux
de reference, aux longueurs T des resultats publies, pour donner l'echelle reelle.

  T =  75 : fig:phase_space (lz_tail : derniers 25 % des 300 echantillons d'ablation_coordination.py)
  T = 300 : tab:ablations (lz_full : ablation_coordination.py, 3000 pas, 1 sur 10)
  T = 500 : tab:lz_regime / fig:lz_regime (fss_lz_sweep.py, derniers 25 % de 2000 pas)

Signaux (N = 100 traces par graine, 10 graines) :
  iid_uniform   bruit blanc uniforme           -> plafond « aleatoire »
  iid_gaussian  bruit blanc gaussien
  random_walk   marche aleatoire (somme de bruit gaussien)
  sine_10       sinusoide pure, 10 echantillons par periode, phase aleatoire
  sine_noisy    la meme + bruit gaussien d'ecart-type 0.1 x amplitude

Sortie : figures/p21_lz_calibration.csv (1 ligne par (T, signal)) -- Guardian.
Usage  : python experiments/p21_lz_calibration.py
"""
from __future__ import annotations

import csv
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from mem4ristor.metrics import calculate_temporal_lz_complexity  # noqa: E402

T_VALUES = [75, 300, 500]
N = 100
SEEDS = list(range(10))
OUT = os.path.join(HERE, "..", "figures", "p21_lz_calibration.csv")


def signal(name: str, T: int, rng: np.random.Generator) -> np.ndarray:
    if name == "iid_uniform":
        return rng.uniform(size=(T, N))
    if name == "iid_gaussian":
        return rng.normal(size=(T, N))
    if name == "random_walk":
        return np.cumsum(rng.normal(size=(T, N)), axis=0)
    t = np.arange(T)[:, None]
    s = np.sin(2 * np.pi * t / 10 + rng.uniform(0, 2 * np.pi, N))
    if name == "sine_10":
        return s
    if name == "sine_noisy":
        return s + 0.1 * rng.normal(size=(T, N))
    raise ValueError(name)


SIGNALS = ["iid_uniform", "iid_gaussian", "random_walk", "sine_10", "sine_noisy"]


def main() -> int:
    rows = []
    for T in T_VALUES:
        for name in SIGNALS:
            vals = [calculate_temporal_lz_complexity(signal(name, T, np.random.default_rng(s)))
                    for s in SEEDS]
            rows.append({"T": T, "signal": name, "n": len(vals),
                         "lz_mean": float(np.mean(vals)), "lz_std": float(np.std(vals))})
            print(f"  T={T:>4}  {name:<13} C_LZ = {np.mean(vals):.3f} +/- {np.std(vals):.3f}")
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print(f"\n  CSV -> {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
