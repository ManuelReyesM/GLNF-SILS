import pytest

from glnf_sort import analyze_sorting_quality, compute_sils


PHI = {
    "r1": 1.0,
    "r2": 0.5,
    "r3": 0.0,
    "r4": -0.5,
    "a1": 0.8,
    "a2": 0.7,
    "a3": 0.3,
    "a4": 0.2,
    "a5": -0.2,
    "a6": -0.3,
}
ASSIGNMENT = {
    "a1": "C1",
    "a2": "C1",
    "a3": "C2",
    "a4": "C2",
    "a5": "C3",
    "a6": "C3",
}


def test_sils_matches_equations_9_to_13() -> None:
    result = compute_sils(
        PHI,
        ASSIGNMENT,
        ["C1", "C2", "C3"],
        ["r1", "r2", "r3", "r4"],
        fictitious_dissimilarity=0.2,
    )

    assert result.centroids == pytest.approx({"C1": 0.75, "C2": 0.25, "C3": -0.25})

    # Equation (10): (0 + |0.8-0.7| + |0.8-0.75|) / N_C1
    assert result.u["a1"] == pytest.approx(0.075)
    # Equation (12): ((0.8-0.3)+(0.8-0.2)+(0.8-0.25)) / (N_C2+1)
    assert result.l["a1"] == pytest.approx(0.55)
    assert result.h["a1"] == pytest.approx(0.2)

    expected = (0.55 - 0.075) / 0.55 - (0.2 - 0.075) / 0.2
    assert result.per_item["a1"] == pytest.approx(expected)


def test_singleton_uses_its_centroid_in_u() -> None:
    phi = {"r1": 1.0, "r2": 0.0, "r3": -1.0, "a": 0.8, "b": -0.5}
    result = compute_sils(
        phi,
        {"a": "C1", "b": "C2"},
        ["C1", "C2"],
        ["r1", "r2", "r3"],
        fictitious_dissimilarity=0.2,
    )
    assert result.u["a"] == pytest.approx(abs(0.8 - 0.5))


def test_overall_indicator_is_mean_absolute_not_signed_mean() -> None:
    result = compute_sils(
        PHI,
        ASSIGNMENT,
        ["C1", "C2", "C3"],
        ["r1", "r2", "r3", "r4"],
        fictitious_dissimilarity=0.2,
    )
    assert result.mean_abs == pytest.approx(
        sum(abs(value) for value in result.per_item.values()) / len(result.per_item)
    )
    diagnostics = analyze_sorting_quality(result)
    assert diagnostics["mean_abs_sils"] == result.mean_abs
