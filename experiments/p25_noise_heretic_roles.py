#!/usr/bin/env python3
"""P25 — Bruit et heretiques : deux briseurs de symetrie aux roles distincts
(avis Qwen B5, 2026-11-28).

Le preprint (sec. Discussion) affirmait : « the Cold Start Protocol (Gaussian noise
at t=0, sigma_v = 0.1) breaks the symmetry [...] These two mechanisms [heretics +
symmetry-breaking initialization] are jointly necessary and sufficient ». Deux erreurs :
  - il n'y a PAS de bruit a t=0 : le cold start part de v = w = 0, et le bruit est
    CONTINU (sigma_v = 0.05, Euler-Maruyama, a chaque pas) ;
  - « jointly necessary » ne tient pas : on le mesure ici.

Protocole : celui de tab:scaling (verify_table1_preprint.py) — grille 10x10, cold
start, 3000 pas, 10 graines canoniques, H = moyenne sur les 25 derniers %, synchronie
de Pearson sur la meme fenetre. Plan croise 2 x 2 x 2 :
  I_stimulus in {0.5, 0}, heretic_ratio in {0.15, 0}, sigma_v in {0.05, 0}.
Une trajectoire parfaitement homogene (aucune variance) a une synchronie de 1 par
definition (tous les noeuds identiques) ; elle est ecrite comme telle.

Resultat (2026-11-28) :
  I = 0.5 : heretiques seuls (sans bruit) H = 3.924, sync = 0.114 -> ils suffisent ;
            bruit seul (sans heretiques) H = 3.476, sync = 0.666 -> ne protege pas
            de la synchronisation ; les deux : 4.086 / 0.036 (le chiffre publie) ;
            aucun des deux : consensus exact (H = 0, sync = 1).
  I = 0   : sans bruit, consensus exact avec OU sans heretiques ; le bruit est le
            seul briseur de symetrie.

Sortie : figures/p25_noise_heretic_roles.csv
"""
import csv
import itertools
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
OUT = os.path.join(HERE, "..", "figures", "p25_noise_heretic_roles.csv")


def pairwise_sync(vh):
    vh = np.asarray(vh)
    if np.all(vh.std(axis=0) < 1e-12):      # trajectoire figee : correlation indefinie
        spatial = float(np.max(vh.std(axis=1)))
        return 1.0 if spatial < 1e-9 else float("nan")
    with np.errstate(invalid="ignore", divide="ignore"):
        c = np.corrcoef(vh.T)
    iu = np.triu_indices(c.shape[0], 1)
    return float(np.nanmean(c[iu]))


def run(I, hr, sigma, seed):
    net = Mem4Network(size=10, heretic_ratio=hr, seed=seed, cold_start=True)
    net.model.cfg['noise']['sigma_v'] = sigma
    vh = []
    for t in range(STEPS):
        net.step(I_stimulus=I)
        if t >= WARM:
            vh.append(net.v.copy())
    vh = np.asarray(vh)
    H = float(np.mean([calculate_continuous_entropy(v) for v in vh]))
    S = pairwise_sync(vh)
    if np.max(vh.std(axis=1)) < 1e-9:       # noeuds identiques a chaque instant
        S = 1.0
    return H, S


def main():
    rows = []
    for I, hr, sigma in itertools.product((0.5, 0.0), (0.15, 0.0), (0.05, 0.0)):
        r = np.array([run(I, hr, sigma, s) for s in SEEDS])
        rows.append([I, hr, sigma, r[:, 0].mean(), r[:, 0].std(), r[:, 1].mean(), r[:, 1].std(), len(SEEDS)])
        print(f"I={I} hr={hr} sigma_v={sigma}: H = {r[:,0].mean():.3f} +/- {r[:,0].std():.3f}   "
              f"sync = {r[:,1].mean():.4f} +/- {r[:,1].std():.4f}", flush=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["I_stimulus", "heretic_ratio", "sigma_v", "H_mean", "H_std",
                    "sync_mean", "sync_std", "n_seeds"])
        w.writerows(rows)
    print(f"[csv] {os.path.abspath(OUT)}")


if __name__ == "__main__":
    main()
