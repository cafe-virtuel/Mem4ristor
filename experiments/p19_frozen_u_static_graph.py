#!/usr/bin/env python3
"""
P19 -- P17 et P18 rejoues A GRAPHE FIGE (26 novembre 2026, Claude Opus 5.5, demande de Julien)

------------------------------------------------------------------------------------------
POURQUOI
------------------------------------------------------------------------------------------
L'avis externe de Qwen (25/11/2026, point A1) redemontre ce que P17 avait etabli le 29/07 :
l'ablation FROZEN_U du preprint isole le REGIME de couplage, pas la DYNAMIQUE de u.
Avant de reecrire l'abstract dessus, il faut lever un confondant que P17 et P18 portent :

  Mem4Network recable le graphe par defaut (rewire_threshold = 0.8, decouvert le 11/11).
  Le recablage se declenche quand u > 0.8. Il etait donc ACTIF dans FULL (u -> 0.997) et
  dans le bras « u gele haut », mais INACTIF dans le bras « u gele a 0.05 ».
  La comparaison melangeait donc deux differences : le niveau de u ET le recablage.

Ce script rejoue les bras a l'identique, avec les fonctions run_arm de P17 et P18 telles
quelles, en remplacant SEULEMENT la classe reseau par une sous-classe a recablage coupe
(rewire_threshold = 999.0). Rien d'autre ne change : memes graines, memes pas, meme harnais.

------------------------------------------------------------------------------------------
SORTIES
------------------------------------------------------------------------------------------
  figures/p19_frozen_u_static_summary.csv   partie A, 1 ligne par (variante, bras) -- Guardian
  figures/p19_frozen_u_static_raw.csv       partie A, 1 ligne par run
  figures/p19_p18_static.csv                partie B, sortie de P18 a graphe fige

  Partie A : 4 bras de P17 (FULL, FROZ_005, FROZ_UBAR, FROZ_PROFILE), graines canoniques 0-9,
             en DEUX variantes : 'default' (recablage actif = protocole de tab:ablations ;
             doit reproduire p17 bit a bit) et 'static' (recablage coupe).
  Partie B : P18 complet (grille de u gele, deux protocoles, 20 graines), recablage coupe.

Usage :  python experiments/p19_frozen_u_static_graph.py [--skip-p18]
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments"))

import p17_frozen_u_level_vs_dynamics as p17  # noqa: E402
import p18_polarity_threshold_both_protocols as p18  # noqa: E402
from mem4ristor.topology import Mem4Network  # noqa: E402

STATIC_THRESHOLD = 999.0
SEEDS = list(range(10))
SUMMARY = ROOT / "figures" / "p19_frozen_u_static_summary.csv"
RAW = ROOT / "figures" / "p19_frozen_u_static_raw.csv"
P18_STATIC = ROOT / "figures" / "p19_p18_static.csv"


class StaticMem4Network(Mem4Network):
    """Mem4Network dont le recablage topologique est coupe. Seule difference."""

    def __init__(self, *args, **kwargs):
        kwargs["rewire_threshold"] = STATIC_THRESHOLD
        super().__init__(*args, **kwargs)


def set_network_class(cls) -> None:
    p17.Mem4Network = cls
    p18.Mem4Network = cls


def part_a() -> list[dict]:
    rows = []
    for variant, cls in (("default", Mem4Network), ("static", StaticMem4Network)):
        set_network_class(cls)
        print(f"\n[A/{variant}] FULL ...")
        full = {s: p17.run_arm("FULL", s) for s in SEEDS}
        u_bar = float(np.mean([full[s]["u_final"].mean() for s in SEEDS]))
        arms = {"FULL": full}
        print(f"[A/{variant}] u_bar mesure = {u_bar:.6f}")
        arms["FROZ_005"] = {s: p17.run_arm("FROZ_005", s, 0.05) for s in SEEDS}
        arms["FROZ_UBAR"] = {s: p17.run_arm("FROZ_UBAR", s, u_bar) for s in SEEDS}
        arms["FROZ_PROFILE"] = {s: p17.run_arm("FROZ_PROFILE", s, full[s]["u_final"])
                                for s in SEEDS}
        for arm, res in arms.items():
            drift = max(res[s]["u_drift"] for s in SEEDS)
            if arm != "FULL" and drift > 1e-12:
                raise RuntimeError(f"gel defaillant : {variant}/{arm} drift={drift}")
            for s in SEEDS:
                rows.append({"variant": variant, "arm": arm, "seed": s,
                             "u_frozen": "adaptive" if arm == "FULL" else
                             ("profile" if arm == "FROZ_PROFILE" else
                              f"{0.05 if arm == 'FROZ_005' else u_bar:.6f}"),
                             "synchrony": res[s]["synchrony"],
                             "lz_full": res[s]["lz_full"],
                             "u_mean_final": float(res[s]["u_final"].mean())})
    set_network_class(Mem4Network)
    return rows


def write_part_a(rows: list[dict]) -> None:
    RAW.parent.mkdir(parents=True, exist_ok=True)
    with RAW.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.10f}" if isinstance(v, float) else v) for k, v in r.items()})
    summary = []
    for variant in ("default", "static"):
        for arm in ("FULL", "FROZ_005", "FROZ_UBAR", "FROZ_PROFILE"):
            sel = [r for r in rows if r["variant"] == variant and r["arm"] == arm]
            sy = np.array([r["synchrony"] for r in sel])
            lz = np.array([r["lz_full"] for r in sel])
            um = np.array([r["u_mean_final"] for r in sel])
            # ddof=1 : meme convention que ablation_coordination_summary.csv (tab:ablations)
            summary.append({"variant": variant, "arm": arm, "n": len(sel),
                            "sync_mean": sy.mean(), "sync_std": sy.std(ddof=1),
                            "sync_max": sy.max(),
                            "lz_full_mean": lz.mean(), "lz_full_std": lz.std(ddof=1),
                            "u_mean_final": um.mean()})
    with SUMMARY.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary[0]))
        w.writeheader()
        for r in summary:
            w.writerow({k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()})
    print("\n%-8s %-13s %10s %8s %8s %8s %7s" % ("variant", "arm", "sync", "std", "LZ", "std", "u"))
    for r in summary:
        print("%-8s %-13s %+10.4f %8.4f %8.3f %8.3f %7.3f" % (
            r["variant"], r["arm"], r["sync_mean"], r["sync_std"],
            r["lz_full_mean"], r["lz_full_std"], r["u_mean_final"]))
    print(f"\n  CSV -> {SUMMARY}\n  CSV -> {RAW}")


def part_b() -> None:
    set_network_class(StaticMem4Network)
    p18.CSV_OUT = P18_STATIC
    print("\n" + "#" * 92 + "\n# PARTIE B -- P18 A GRAPHE FIGE\n" + "#" * 92)
    p18.main()
    set_network_class(Mem4Network)


def main() -> int:
    t0 = time.time()
    write_part_a(part_a())
    if "--skip-p18" not in sys.argv:
        part_b()
    print(f"\nP19 termine en {time.time() - t0:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
