from glnf_sort import GLNFSorter


def _sorter() -> GLNFSorter:
    return GLNFSorter(
        {"x": {"type": "usual", "maximize": True}},
        {"x": 1.0},
        [
            {"id": "r1", "x": 10},
            {"id": "r2", "x": 5},
            {"id": "r3", "x": 0},
        ],
        category_names=["C1", "C2"],
    )


def test_inter_search_runs_when_only_one_side_has_candidates() -> None:
    sorter = _sorter()
    upper_best = {"id": "u1", "x": 4}
    upper_worst = {"id": "u2", "x": 3}
    fixed_lower = {"id": "l1", "x": 1}

    final, phi3 = sorter._inter_segment_search(
        {"C1": [upper_best, upper_worst], "C2": [fixed_lower]},
        {"C1": [], "C2": []},
        {"C1": [upper_best, upper_worst], "C2": [fixed_lower]},
    )

    assert phi3[("C1", "C2")] == {"u1": 1.0, "u2": -1.0}
    assert final["u1"] == "C1"
    assert final["u2"] == "C2"
    assert final["l1"] == "C2"


def test_complete_run_exposes_profile_flows_for_sils() -> None:
    sorter = _sorter()
    result = sorter.run(
        [
            {"id": "a1", "x": 8},
            {"id": "a2", "x": 6},
            {"id": "a3", "x": 4},
            {"id": "a4", "x": 2},
        ]
    )
    assert set(result.profile_flows) == {"r1", "r2", "r3"}
    assert set(result.final_assignment) == {"a1", "a2", "a3", "a4"}
