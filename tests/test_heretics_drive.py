"""B4 (avis Qwen, 28/11/2026) : un heretique inverse la polarite du stimulus, rien
d'autre. Donc :
  - a I_stimulus = 0, effacer le masque des heretiques ne change RIEN (bit a bit) ;
  - sous stimulus, cela change la trajectoire.
Si un jour les heretiques recoivent un autre role (couplage, bruit...), le premier
test echouera : il faudra alors revoir la note du README et experiments/p24."""
import numpy as np
import pytest

from mem4ristor.core import Mem4Network


def _final_v(I, erase, steps=300):
    net = Mem4Network(size=10, heretic_ratio=0.15, seed=42, cold_start=True)
    assert net.model.heretic_mask.sum() > 0
    if erase:
        net.model.heretic_mask[:] = False
    for _ in range(steps):
        net.step(I_stimulus=I)
    return net.v.copy()


def test_heretics_are_exact_noop_without_stimulus():
    assert np.array_equal(_final_v(0.0, erase=False), _final_v(0.0, erase=True))


@pytest.mark.parametrize("I", [0.5, -0.5])
def test_heretics_act_under_stimulus(I):
    assert np.max(np.abs(_final_v(I, erase=False) - _final_v(I, erase=True))) > 0.1
