"""B6 (avis Qwen, 28/11/2026) : le reseau ne doit jamais modifier la matrice
d'adjacence de l'APPELANT. Le recablage par le doute (actif par defaut) modifie la
matrice EN PLACE ; dans le chemin dense, le constructeur n'en faisait pas de copie,
si bien qu'un second run sur la meme variable partait d'un graphe deja recable."""
import networkx as nx
import numpy as np
import scipy.sparse as sp

from mem4ristor.core import Mem4Network


def _run(adj, steps=300):
    net = Mem4Network(adjacency_matrix=adj, coupling_norm="degree_linear", seed=3, cold_start=True)
    for _ in range(steps):
        net.step(I_stimulus=0.5)
    return net


def test_dense_caller_matrix_untouched_and_runs_reproducible():
    adj = nx.to_numpy_array(nx.barabasi_albert_graph(100, 5, seed=1))
    orig = adj.copy()
    net1 = _run(adj)
    assert net1.rewire_count > 0                    # le recablage a bien eu lieu
    assert np.array_equal(adj, orig)                # ... mais pas sur la matrice de l'appelant
    net2 = _run(adj)                                # meme variable, reutilisee
    assert np.array_equal(net1.v, net2.v)


def test_sparse_caller_matrix_untouched():
    s = sp.csr_matrix(nx.to_numpy_array(nx.barabasi_albert_graph(100, 5, seed=1)))
    s0 = s.copy()
    net = _run(s)
    assert net.rewire_count > 0
    assert (s != s0).nnz == 0
