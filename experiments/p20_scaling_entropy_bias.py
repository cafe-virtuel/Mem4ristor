#!/usr/bin/env python3
"""
P20 -- tab:scaling : la croissance de H_stable avec N est-elle un biais d'estimateur ?
(26 novembre 2026, Claude Opus 5.5, demande de Julien -- avis externe Qwen, point A2)

------------------------------------------------------------------------------------------
POURQUOI
------------------------------------------------------------------------------------------
tab:scaling publie H_stable = 3.21 / 4.09 / 4.40 bits pour N = 16 / 100 / 625, et le texte
conclut « entropy increasing with network size as more independent oscillatory modes
emerge ». Or H_stable est, a chaque pas, l'entropie plug-in de l'HISTOGRAMME SPATIAL des N
valeurs de v (100 bins sur [-3, 3]) : avec N echantillons, H <= log2(N). A N = 16 le
plafond est 4 bits. L'audit externe du 02/08 (I5) l'avait ecrit ; Qwen (25/11) l'a montre
en sous-echantillonnant un seul etat a 625 noeuds.

Ce script refait la mesure sur le protocole EXACT de tab:scaling (verify_table1_preprint.py :
cold start, I=0.5, eta=0.15, 3000 pas, derniers 25 %, 10 graines, recablage par defaut) et
pose trois questions, toutes a N EGAL pour qu'elles ne mesurent pas le N lui-meme :

  Q1 plafond     : log2(N) pour chaque taille (rappel arithmetique).
  Q2 sous-echant.: on garde la trajectoire du 25x25 et, a chaque pas, on tire 16 puis 100
                   noeuds au hasard. Si H(sous-ech. a 16) ~ H publie du 4x4 et H(a 100) ~ H
                   du 10x10, la tendance publiee s'explique par N seul.
  Q3 N egal      : chaque taille ramenee a 16 noeuds tires au hasard a chaque pas. Si les
                   trois tailles donnent alors le meme H, la taille du reseau ne change pas
                   la diversite des tensions.
  + Miller-Madow : H + (K-1)/(2 N ln2), K = bins occupes -- correction de biais standard,
                   donnee a titre indicatif (elle ne corrige pas un regime N << bins).

Sorties :
  figures/p20_scaling_entropy_bias.csv   1 ligne par (taille, estimateur) -- Guardian
  figures/p20_scaling_entropy_bias_raw.csv  1 ligne par (taille, graine)

Usage : python experiments/p20_scaling_entropy_bias.py
"""
from __future__ import annotations

import csv
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "src"))
from mem4ristor.core import Mem4Network  # noqa: E402  (meme import que verify_table1)
from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402

STEPS, WARMUP = 3000, int(3000 * 0.75)
SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]
SIZES = [4, 10, 25]
ETA, I_STIM = 0.15, 0.5
BINS, VMIN, VMAX = 100, -3.0, 3.0
SUB_RNG_SEED = 20261126
OUT = os.path.join(HERE, "..", "figures", "p20_scaling_entropy_bias.csv")
RAW = os.path.join(HERE, "..", "figures", "p20_scaling_entropy_bias_raw.csv")


def miller_madow(v: np.ndarray) -> float:
    counts, _ = np.histogram(v, bins=BINS, range=(VMIN, VMAX))
    n = counts.sum()
    p = counts[counts > 0] / n
    h = -np.sum(p * np.log2(p))
    k = np.count_nonzero(counts)
    return float(h + (k - 1) / (2 * n * np.log(2)))


def run(size: int, seed: int) -> np.ndarray:
    net = Mem4Network(size=size, heretic_ratio=ETA, seed=seed, cold_start=True)
    hist = []
    for step in range(STEPS):
        net.step(I_stimulus=I_STIM)
        if step >= WARMUP:
            hist.append(net.model.v.copy())
    return np.asarray(hist)  # (T, N)


def main() -> int:
    t0 = time.time()
    rng = np.random.default_rng(SUB_RNG_SEED)
    raw = []
    for size in SIZES:
        n = size * size
        for seed in SEEDS:
            V = run(size, seed)
            row = {"size": f"{size}x{size}", "N": n, "seed": seed,
                   "h_plugin": np.mean([calculate_continuous_entropy(v) for v in V]),
                   "h_miller_madow": np.mean([miller_madow(v) for v in V]),
                   "h_sub16": np.mean([calculate_continuous_entropy(rng.choice(v, 16, replace=False))
                                       for v in V])}
            row["h_sub100"] = (np.mean([calculate_continuous_entropy(rng.choice(v, 100, replace=False))
                                        for v in V]) if n >= 100 else float("nan"))
            row["v_spatial_std"] = float(np.mean(V.std(axis=1)))
            raw.append(row)
            print(f"  {size:>2}x{size:<2} seed {seed:>4}  H={row['h_plugin']:.3f}  "
                  f"MM={row['h_miller_madow']:.3f}  sub16={row['h_sub16']:.3f}  "
                  f"sub100={row['h_sub100']:.3f}  std_v={row['v_spatial_std']:.3f}")

    with open(RAW, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(raw[0]))
        w.writeheader()
        for r in raw:
            w.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})

    summary = []
    for size in SIZES:
        sel = [r for r in raw if r["size"] == f"{size}x{size}"]
        n = size * size
        for est in ("h_plugin", "h_miller_madow", "h_sub16", "h_sub100", "v_spatial_std"):
            x = np.array([r[est] for r in sel], dtype=float)
            if np.all(np.isnan(x)):
                continue
            # np.std ddof=0 : meme convention que verify_table1_preprint.py (tab:scaling)
            summary.append({"size": f"{size}x{size}", "N": n, "estimator": est,
                            "mean": float(x.mean()), "std": float(x.std()),
                            "ceiling_log2N": float(np.log2(min(n, BINS))) if est.startswith("h_plugin") else ""})
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})

    print("\n%-6s %5s %-16s %8s %7s" % ("size", "N", "estimateur", "moyenne", "std"))
    for r in summary:
        print("%-6s %5d %-16s %8.3f %7.3f" % (r["size"], r["N"], r["estimator"], r["mean"], r["std"]))
    print(f"\n  plafonds log2(N) : 16 -> {np.log2(16):.2f}, 100 -> {np.log2(100):.2f}, "
          f"625 -> {np.log2(625):.2f} (et log2(100 bins) = {np.log2(100):.2f})")
    print(f"  CSV -> {OUT}\n  CSV -> {RAW}\nP20 termine en {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
