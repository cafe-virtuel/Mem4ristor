"""B3 (avis Qwen, 28/11/2026) : solve_rk45 est un SOUS-MODELE deterministe.

On verrouille ce qui est vrai, pas un souhait :
  - dans son domaine d'equivalence (sigma_v = 0, u loin des seuils d'hysteresis
    et de u_clamp), step() converge vers solve_rk45 a l'ORDRE 1 ;
  - hors de ce domaine (u qui franchit les seuils, hysteresis active par defaut),
    l'ecart NE se resorbe PAS quand dt -> 0 : ce sont d'autres equations.
Si un jour les deux integrateurs sont realignes, le second test echouera : c'est
voulu, il faudra alors mettre a jour la docstring de solve_rk45."""
import copy
import warnings

import networkx as nx
import numpy as np

from mem4ristor.dynamics import Mem4ristorV3

N, T, I = 50, 20.0, 0.3


def _setup(cross_thresholds: bool):
    G = nx.barabasi_albert_graph(N, 3, seed=7)
    A = nx.to_numpy_array(G)
    A = A / A.sum(axis=1, keepdims=True)
    m = Mem4ristorV3(seed=3)
    m.cfg['noise']['sigma_v'] = 0.0
    m._initialize_params(N, cold_start=False)
    if cross_thresholds:
        m.u = np.random.default_rng(5).uniform(0.3, 0.7, N)
        m.cfg['doubt']['k_u'] = 3.0
    ref = copy.deepcopy(m)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ref.solve_rk45((0.0, T), I_stimulus=I, adj_matrix=A)
    return m, ref, A


def _err(base, ref, A, dt):
    m = copy.deepcopy(base)
    m.dt = dt
    for _ in range(int(round(T / dt))):
        m.step(I_stimulus=I, coupling_input=A)
    return float(np.max(np.abs(m.v - ref.v)))


def test_step_converges_to_rk45_at_order_one_in_equivalence_domain():
    base, ref, A = _setup(cross_thresholds=False)
    e1, e2 = _err(base, ref, A, 0.05), _err(base, ref, A, 0.01)
    assert e2 < 0.01
    assert 4.0 < e1 / e2 < 6.0          # ordre 1 : dt / 5 -> erreur / 5


def test_step_does_not_converge_to_rk45_when_hysteresis_switches():
    base, ref, A = _setup(cross_thresholds=True)
    assert base.cfg['hysteresis']['enabled']   # le defaut du coeur
    e1, e2 = _err(base, ref, A, 0.05), _err(base, ref, A, 0.01)
    assert e2 > 0.5                      # plafond ~1.33, independant de dt
    assert e1 / e2 < 1.5                 # aucune convergence


def test_rk45_warns_when_sigma_v_key_missing():
    """L'alerte lisait un defaut de 0.0 et se taisait si la cle manquait, alors
    que le second membre tirait un bruit de 0.05."""
    m = Mem4ristorV3(seed=0)
    m._initialize_params(10, cold_start=True)
    m.cfg['noise'].pop('sigma_v', None)
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        m.solve_rk45((0.0, 0.5), I_stimulus=0.0)
    assert any("RK45 detected with sigma_v" in str(x.message) for x in w)
