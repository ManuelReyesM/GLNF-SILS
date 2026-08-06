import pytest

from glnf_sort import Promethee


def test_single_usual_criterion_has_expected_flows() -> None:
    model = Promethee(
        {"score": {"type": "usual", "maximize": True}},
        {"score": 1.0},
        chunk_size=2,
    )
    result = model.flows(
        [
            {"id": "A", "score": 3},
            {"id": "B", "score": 2},
            {"id": "C", "score": 1},
        ]
    )

    assert result.phi_plus == pytest.approx({"A": 1.0, "B": 0.5, "C": 0.0})
    assert result.phi_minus == pytest.approx({"A": 0.0, "B": 0.5, "C": 1.0})
    assert result.phi == pytest.approx({"A": 1.0, "B": 0.0, "C": -1.0})
    assert result.ranking() == [("A", 1.0), ("B", 0.0), ("C", -1.0)]


def test_weights_are_normalized() -> None:
    model = Promethee(
        {
            "x": {"type": "usual"},
            "y": {"type": "usual"},
        },
        {"x": 2, "y": 1},
    )
    assert model.weights == pytest.approx({"x": 2 / 3, "y": 1 / 3})
