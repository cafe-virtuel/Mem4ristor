"""p26 -- tab:lz_regime relu par m, sur les 5 graines (avis Qwen A.5 / A3, suite).

Ce que ce script verifie, a partir des CSV DEJA versionnes (aucune simulation) :

1. Le tableau tab:lz_regime est legende « seed-averaged, 5 seeds », mais chaque ligne
   est tiree d'UN bin de lambda2 de figures/fss_lz_sweep_agg.csv, qui ne contient qu'une
   partie des graines (la ligne adaptative m=6 n'en contient qu'UNE).
   -> on recalcule chaque (D, m) sur ses 5 graines depuis fss_lz_sweep_raw.csv.

2. Le texte dit que le protocole statique D=0.15 « exhibits C_LZ > 0.83 throughout » et
   que le regime C_LZ < 0.85 n'est « never [reached] for the static protocol in the
   swept range ». On lit la moyenne 5 graines du statique pour m = 3..10.

3. La docstring de metrics.calculate_temporal_lz_complexity annonce une valeur dans
   (0, 1] et « a fully random binary sequence converges to 1 ». On mesure des sequences
   i.i.d. binaires et a 5 symboles.

Sortie : figures/fss_lz_sweep_by_m.csv (une ligne par (D, m), 5 graines).
Usage  : .venv/Scripts/python.exe experiments/p26_lz_regime_by_m.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def main():
    raw = pd.read_csv(FIG / "fss_lz_sweep_raw.csv")
    agg = pd.read_csv(FIG / "fss_lz_sweep_agg.csv")

    by_m = (raw.groupby(["D", "m"])
               .agg(lambda2_mean=("lambda2", "mean"),
                    H_cont_mean=("H_cont", "mean"),
                    H_cont_std=("H_cont", "std"),
                    lz_mean=("lz_full", "mean"),
                    lz_std=("lz_full", "std"),
                    sync_mean=("synchrony", "mean"),
                    n_seeds=("seed", "nunique"))
               .reset_index())
    out = FIG / "fss_lz_sweep_by_m.csv"
    by_m.to_csv(out, index=False, float_format="%.6f")
    print(f"ecrit : {out.relative_to(ROOT)}")

    # 1. Lignes publiees : bin choisi vs 5 graines
    published = [  # (D, m, lambda2_bin du tableau)
        (0.5, 5, 3.00), (0.5, 6, 3.75), (0.5, 7, 4.75), (0.5, 10, 7.50),
        (0.15, 5, 3.00), (0.15, 6, 4.00), (0.15, 10, 7.75),
        (0.0, 5, 3.00), (0.0, 10, 7.50),
    ]
    print("\n1. tab:lz_regime -- bin publie vs moyenne 5 graines")
    print(f"{'D':>5} {'m':>3} | {'bin':>5} {'n':>2} {'H':>6} {'LZ':>6} | {'n':>2} {'H':>6} {'LZ':>6}")
    for D, m, b in published:
        a = agg[(agg.D == D) & (agg.m == m) & np.isclose(agg.lambda2_bin, b)].iloc[0]
        s = by_m[(by_m.D == D) & (by_m.m == m)].iloc[0]
        print(f"{D:>5} {m:>3} | {b:>5.2f} {int(a['count']):>2} {a.H_cont_mean:6.3f} {a.lz_mean:6.3f}"
              f" | {int(s.n_seeds):>2} {s.H_cont_mean:6.3f} {s.lz_mean:6.3f}")

    # 2. Statique D=0.15 sur 5 graines
    st = by_m[by_m.D == 0.15].set_index("m").lz_mean
    print("\n2. statique D=0.15, C_LZ moyen 5 graines :")
    print("   " + "  ".join(f"m={m}:{v:.3f}" for m, v in st.items()))
    print(f"   premier m sous 0.85 : {int(st[st < 0.85].index.min())} ;"
          f" valeurs sous 0.83 : m = {list(st[st < 0.83].index)}")
    ad = by_m[by_m.D == 0.5].set_index("m").lz_mean
    print(f"   adaptatif m=5 -> m=6 : {ad[5]:.3f} -> {ad[6]:.3f} ({(ad[6] / ad[5] - 1) * 100:+.1f} %)")

    # 3. Docstring LZ
    from mem4ristor.metrics import calculate_temporal_lz_complexity as lz
    print("\n3. calculate_temporal_lz_complexity sur des sequences i.i.d. (20 noeuds, graine 0)")
    for T in (75, 300, 2000):
        rng = np.random.RandomState(0)
        b2 = lz(rng.randint(0, 2, (T, 20)).astype(float))
        rng = np.random.RandomState(0)
        b5 = lz(rng.randint(0, 5, (T, 20)).astype(float))
        print(f"   T={T:>4} : binaire {b2:.3f}   5 symboles {b5:.3f}")


if __name__ == "__main__":
    main()
