"""B6 / I1 (avis Qwen, 28/11/2026) : modifier cfg['coupling']['D'] apres la
construction ne regle PAS le couplage (model.D_eff est fige). On verrouille le
comportement reel ET le garde-fou qui le signale."""
import warnings

import networkx as nx
import numpy as np
import pytest

from mem4ristor.core import Mem4Network

ADJ = nx.to_numpy_array(nx.barabasi_albert_graph(60, 3, seed=1))


def _net(norm="degree_linear"):
    return Mem4Network(adjacency_matrix=ADJ, coupling_norm=norm, seed=3,
                       cold_start=True, rewire_threshold=999.0)


def _final(net, steps=200):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for _ in range(steps):
            net.step(I_stimulus=0.5)
    return net.v.copy()


def test_D_magnitude_is_ignored_after_build():
    ref = _final(_net())
    n = _net(); n.model.cfg['coupling']['D'] = 0.30
    assert np.array_equal(_final(n), ref)          # 0.30 tourne comme 0.15


def test_warns_when_D_changed_without_D_eff():
    n = _net(); n.model.cfg['coupling']['D'] = 0.30
    with pytest.warns(RuntimeWarning, match="GRANDEUR est ignoree"):
        n.step(I_stimulus=0.5)


def test_warns_when_D_zero_but_D_eff_driven():
    n = _net(); n.model.cfg['coupling']['D'] = 0.0; n.model.D_eff = 0.05
    with pytest.warns(RuntimeWarning, match="COUPE"):
        n.step(I_stimulus=0.5)


def test_no_warning_when_D_and_D_eff_set_together():
    n = _net(); n.model.cfg['coupling']['D'] = 0.50; n.model.D_eff = 0.50 / np.sqrt(n.N)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        n.step(I_stimulus=0.5)


def test_no_warning_by_default():
    n = _net()
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        for _ in range(5):
            n.step(I_stimulus=0.5)
