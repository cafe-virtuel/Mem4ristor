"""Tri des compartiments (trouve le 16/11, corrige le 28/11/2026).

dynamics.py groupait les noeuds par np.argsort(np.argsort(u)), commente « stable » alors
que l'argsort par defaut ne l'est pas. u a des egalites permanentes (borne 1.0) : le
groupe des noeuds egaux dependait de l'algorithme de tri. On verrouille la semantique :
a u egal, le rang suit l'indice du noeud."""
import numpy as np

from mem4ristor.dynamics import compartment_labels


def _u_with_ties(N=100, seed=0):
    # moitie des noeuds saturee a 1.0 (la borne), melangee ; un bloc d'egalites qui
    # chevauche la frontiere K=3 (N/3 ~ 33 < 50 noeuds egaux au sommet)
    u = np.r_[np.full(N // 2, 1.0), np.linspace(0.1, 0.9, N - N // 2)]
    return u[np.random.RandomState(seed).permutation(N)]


def _expected(u, K):
    order = sorted(range(len(u)), key=lambda i: (u[i], i))   # u croissant, puis indice
    ranks = np.empty(len(u), int)
    ranks[order] = np.arange(len(u))
    return np.minimum((ranks * K) // len(u), K - 1)


def test_ties_follow_node_index():
    for N in (100, 400):
        u = _u_with_ties(N)
        for K in (2, 3, 10):
            assert np.array_equal(compartment_labels(u, K), _expected(u, K))


def test_old_unstable_expression_differed_on_ties():
    # Documente le defaut : sur ce cas, l'ancienne expression ne donne PAS l'ordre
    # par indice (vrai sur numpy 2.x, introsort). Si un jour numpy rend l'argsort par
    # defaut stable, ce test pourra etre retire -- le precedent reste le contrat.
    u = _u_with_ties(400)
    old = np.minimum((np.argsort(np.argsort(u)) * 3) // 400, 2)
    assert not np.array_equal(old, _expected(u, 3))


def test_group_sizes_and_order():
    u = np.linspace(0, 1, 99)
    lab = compartment_labels(u, 3)
    assert list(np.bincount(lab)) == [33, 33, 33]
    assert np.all(np.diff(lab) >= 0)          # u croissant -> groupes croissants
