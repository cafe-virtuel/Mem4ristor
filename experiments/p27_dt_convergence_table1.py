"""p27 -- Le pas dt = 0.05 est-il converge sur le chiffre phare ? (restes de l'avis Qwen, 28/11/2026)

Le preprint (L136, L579) affirme qu'un balayage systematique dt in {0.01, 0.02, 0.05, 0.10}
« sur 20 000 pas » a confirme la stabilite de dt = 0.05. Le seul balayage versionne,
experiments/scratch/dt_sensitivity.py, date du 27/04 -- AVANT le passage du bruit en
Euler-Maruyama (1er mai) -- et tourne a temps simule fixe (1 500 a 15 000 pas, jamais 20 000).

Ici : le protocole EXACT de la Table 1 (verify_table1_preprint.py : reseau 10x10, eta = 0.15,
I_stim = 0.5, cold start, derniers 25 %, 10 graines), au temps simule FIXE de la Table 1
(3000 pas x 0.05 = 150 unites), memes 10 graines, pour chaque dt. Gate : la ligne dt = 0.05
DOIT redonner 4.086280 (p2_table1_lattice.csv). On mesure H_stable (entropie continue
moyenne des instantanes) et la synchronie de Pearson, sur 750 instantanes regulierement
espaces quel que soit dt.

dt est surcharge apres construction comme le faisait dt_sensitivity.py
(model.dt + cfg) : dynamics.py lit self.dt a chaque pas, bruit compris (sqrt(dt)).

Sortie : figures/p27_dt_convergence_table1.csv
Usage  : .venv/Scripts/python.exe experiments/p27_dt_convergence_table1.py   (~2 min)
"""
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from mem4ristor.core import Mem4Network                      # noqa: E402
from mem4ristor.metrics import calculate_continuous_entropy  # noqa: E402

DTS = [0.01, 0.02, 0.05, 0.10]
T_SIM = 150.0          # = 3000 pas x 0.05 (Table 1)
N_SNAP = 750           # = derniers 25 % de 3000 pas a dt = 0.05
SEEDS = [42, 123, 777, 17, 256, 1337, 99, 314, 2024, 888]   # = verify_table1_preprint.py
SIZE, ETA, I_STIM = 10, 0.15, 0.5


def pairwise_sync(vh):
    vh = np.asarray(vh)
    c = np.corrcoef(vh.T)
    iu = np.triu_indices_from(c, k=1)
    return float(np.nanmean(c[iu]))


def run(dt, seed):
    n = int(round(T_SIM / dt))
    start = int(round(n * 0.75))
    keep = set(np.linspace(start, n - 1, N_SNAP).round().astype(int))
    net = Mem4Network(size=SIZE, heretic_ratio=ETA, seed=seed, cold_start=True)
    net.model.cfg['dynamics']['dt'] = dt
    net.model.dt = dt
    vh = []
    for s in range(n):
        net.step(I_stimulus=I_STIM)
        if s in keep:
            vh.append(net.model.v.copy())
    H = float(np.mean([calculate_continuous_entropy(v) for v in vh]))
    return n, H, pairwise_sync(vh), bool(np.all(np.isfinite(net.model.v)))


def main():
    rows = []
    for dt in DTS:
        Hs, Ss = [], []
        for seed in SEEDS:
            n, H, S, ok = run(dt, seed)
            assert ok, f"divergence dt={dt} seed={seed}"
            Hs.append(H); Ss.append(S)
        rows.append((dt, n, np.mean(Hs), np.std(Hs), np.mean(Ss), np.std(Ss)))
        print(f"dt={dt:.2f} pas={n:6d}  H={np.mean(Hs):.4f} +/- {np.std(Hs):.4f}"
              f"   sync={np.mean(Ss):.4f} +/- {np.std(Ss):.4f}")
    out = ROOT / "figures" / "p27_dt_convergence_table1.csv"
    with open(out, "w", newline="") as f:
        f.write("dt,n_steps,H_mean,H_std,sync_mean,sync_std\n")
        for r in rows:
            f.write("%.2f,%d,%.6f,%.6f,%.6f,%.6f\n" % r)
    ref = {r[0]: r for r in rows}
    d = ref[0.05][2] - ref[0.01][2]
    print(f"\nH(dt=0.05) - H(dt=0.01) = {d:+.4f} bits  (= {d / ref[0.05][3]:+.1f} ecarts-types inter-graines)")
    print(f"ecrit : {out.relative_to(ROOT)}")
    rewiring_part()


def rewiring_part():
    """Partie 2 : sur graphe explicite (BA m=3), le recablage est actif par defaut
    (rewire_threshold=0.8) et son delai rewire_cooldown=50 est compte en PAS. Changer dt
    change donc le taux de recablage par unite de temps. Protocole de dt_sensitivity.py
    (degree_linear, I_stim=0.3, eta=0.15, T=150, warmup 25 %, ~300 instantanes, 5 graines),
    recablage actif vs coupe (999.0)."""
    import warnings
    from mem4ristor.topology import Mem4Network as Net
    from mem4ristor.graph_utils import make_ba
    rows = []
    print("\nPartie 2 -- BA m=3, H_cont (histogramme de toutes les valeurs de v)")
    for rt in (0.8, 999.0):
        for dt in (0.01, 0.05):
            Hs = []
            for seed in range(5):
                n = int(round(T_SIM / dt)); w = int(round(n * 0.25))
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    net = Net(adjacency_matrix=make_ba(100, 3, seed), heretic_ratio=0.15, seed=seed,
                              coupling_norm='degree_linear', rewire_threshold=rt)
                    net.model.cfg['dynamics']['dt'] = dt
                    net.model.dt = dt
                    vs = []
                    for s in range(n):
                        net.step(I_stimulus=0.3)
                        if s >= w and s % max(1, n // 300) == 0:
                            vs.append(net.model.v.copy())
                Hs.append(calculate_continuous_entropy(np.array(vs).flatten()))
            rows.append((rt, dt, np.mean(Hs), np.std(Hs)))
            print(f"  rewire_threshold={rt:5}  dt={dt:.2f}  H_cont={np.mean(Hs):.4f} +/- {np.std(Hs):.4f}")
    out = ROOT / "figures" / "p27_dt_rewiring_ba.csv"
    with open(out, "w", newline="") as f:
        f.write("rewire_threshold,dt,H_cont_mean,H_cont_std\n")
        for r in rows:
            f.write("%.1f,%.2f,%.6f,%.6f\n" % r)
    print(f"ecrit : {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
