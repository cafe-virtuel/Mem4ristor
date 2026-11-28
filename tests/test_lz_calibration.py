"""B7 (avis Qwen A.5, 28/11/2026) : calculate_temporal_lz_complexity n'est PAS
bornee par 1. L'ancienne docstring disait « (0, 1], random binary -> 1 ». On
verrouille la calibration mesuree pour qu'aucune docstring ni aucun texte ne
puisse de nouveau lire C_LZ sur une echelle absolue sans qu'un test casse."""
import numpy as np
import pytest

from mem4ristor.metrics import calculate_temporal_lz_complexity as lz


@pytest.mark.parametrize("T", [75, 300, 2000])
def test_iid_five_symbols_far_above_one(T):
    x = np.random.RandomState(0).randint(0, 5, (T, 20)).astype(float)
    assert 2.7 < lz(x) < 3.0          # mesure : ~2.87


@pytest.mark.parametrize("T", [75, 300, 2000])
def test_iid_binary_above_one(T):
    x = np.random.RandomState(0).randint(0, 2, (T, 20)).astype(float)
    assert 1.5 < lz(x) < 2.1          # mesure : 1.67 - 1.96


def test_constant_is_zero():
    assert lz(np.zeros((300, 5))) == 0.0


def test_docstring_no_longer_claims_unit_interval():
    doc = lz.__doc__
    assert "NO absolute anchor" in doc
    assert "Returns a float in (0, 1]" not in doc
