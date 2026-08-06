import math

import pytest

from glnf_sort import preference


def test_usual_and_minimization() -> None:
    assert preference("usual", 5, 3) == 1.0
    assert preference("usual", 3, 5) == 0.0
    assert preference("usual", 3, 5, maximize=False) == 1.0


def test_linear_boundaries() -> None:
    assert preference("linear", 1, 0, q=1, p=3) == 0.0
    assert preference("linear", 2, 0, q=1, p=3) == pytest.approx(0.5)
    assert preference("linear", 3, 0, q=1, p=3) == 1.0


def test_gaussian() -> None:
    expected = 1.0 - math.exp(-0.5)
    assert preference("gaussian", 2, 0, s=2) == pytest.approx(expected)


def test_invalid_thresholds() -> None:
    with pytest.raises(ValueError):
        preference("linear", 2, 0, q=3, p=3)
