"""B2 (avis Qwen, 28/11/2026) : les fonctions de trou spectral ne doivent jamais
rendre 0.0 -- signature d'un graphe deconnecte -- pour autre chose qu'un graphe
deconnecte.

- panne du solveur creux -> repli dense exact + RuntimeWarning (pas 0.0) ;
- reseau en stencil (grille connexe) -> refus explicite (pas 0.0)."""
import networkx as nx
import numpy as np
import pytest
import scipy.sparse as sp
import scipy.sparse.linalg as spl
from unittest.mock import patch

from mem4ristor.core import Mem4Network


def _ba_sparse():
    G = nx.barabasi_albert_graph(60, 3, seed=1)
    return Mem4Network(adjacency_matrix=sp.csr_matrix(nx.to_numpy_array(G)),
                       coupling_norm="degree_linear", seed=1)


def _dense_effective(net):
    D = net.model.cfg["coupling"]["D"]
    s = (net.node_weights * D) / (D / np.sqrt(net.N))
    return float(np.sort(np.real(np.linalg.eigvals(np.diag(s) @ net.L.toarray())))[1])


def test_effective_gap_sparse_failure_falls_back_to_dense():
    net = _ba_sparse()
    ref = _dense_effective(net)
    assert ref == pytest.approx(1.384, abs=1e-3)          # valeur de l'avis Qwen A.4
    with patch.object(spl, "eigs", side_effect=RuntimeError("panne simulee")):
        with pytest.warns(RuntimeWarning, match="repli sur le solveur dense"):
            got = net.get_effective_spectral_gap()
    assert got == pytest.approx(ref, rel=1e-9)
    assert got != 0.0


def test_effective_gap_nominal_matches_dense():
    net = _ba_sparse()
    assert net.get_effective_spectral_gap() == pytest.approx(_dense_effective(net), rel=1e-8)


@pytest.mark.parametrize("fn", ["get_spectral_gap", "get_effective_spectral_gap"])
def test_stencil_grid_is_refused_not_zero(fn):
    net = Mem4Network(size=10, seed=1)
    with pytest.raises(NotImplementedError, match="PAS 0"):
        getattr(net, fn)()
