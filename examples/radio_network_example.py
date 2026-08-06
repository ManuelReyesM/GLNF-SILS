from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

"""Example inspired by radio-network measurement classification.

The data below are illustrative. Replace them with measured points from a
real drive-test campaign when using the package in a project.
"""

from glnf_sort import GLNFSorter, compute_sils

criteria = {
    "Clutter height (m)": {"type": "usual", "maximize": False},
    "Distance (m)": {"type": "linear", "maximize": False, "q": 39, "p": 500},
    "Mean Received Signal Strength (dBm)": {
        "type": "v_shape",
        "maximize": True,
        "p": 5,
    },
    "Signal Variation of Received Signal Strength (dBm)": {
        "type": "v_shape",
        "maximize": False,
        "p": 5.5,
    },
}

weights = {
    "Clutter height (m)": 0.15,
    "Distance (m)": 0.25,
    "Mean Received Signal Strength (dBm)": 0.45,
    "Signal Variation of Received Signal Strength (dBm)": 0.15,
}

profiles = [
    {
        "id": "r1",
        "Clutter height (m)": 1,
        "Distance (m)": 99,
        "Mean Received Signal Strength (dBm)": -50,
        "Signal Variation of Received Signal Strength (dBm)": 0,
    },
    {
        "id": "r2",
        "Clutter height (m)": 4,
        "Distance (m)": 205,
        "Mean Received Signal Strength (dBm)": -72.5,
        "Signal Variation of Received Signal Strength (dBm)": 4,
    },
    {
        "id": "r3",
        "Clutter height (m)": 5,
        "Distance (m)": 675,
        "Mean Received Signal Strength (dBm)": -80,
        "Signal Variation of Received Signal Strength (dBm)": 7,
    },
    {
        "id": "r4",
        "Clutter height (m)": 7,
        "Distance (m)": 1450,
        "Mean Received Signal Strength (dBm)": -85,
        "Signal Variation of Received Signal Strength (dBm)": 12,
    },
    {
        "id": "r5",
        "Clutter height (m)": 10,
        "Distance (m)": 2800,
        "Mean Received Signal Strength (dBm)": -100,
        "Signal Variation of Received Signal Strength (dBm)": 50,
    },
]

alternatives = [
    {
        "id": "P1",
        "Clutter height (m)": 4,
        "Distance (m)": 271,
        "Mean Received Signal Strength (dBm)": -68.0,
        "Signal Variation of Received Signal Strength (dBm)": 0,
    },
    {
        "id": "P2",
        "Clutter height (m)": 4,
        "Distance (m)": 281,
        "Mean Received Signal Strength (dBm)": -54.5,
        "Signal Variation of Received Signal Strength (dBm)": 29,
    },
    {
        "id": "P3",
        "Clutter height (m)": 4,
        "Distance (m)": 484,
        "Mean Received Signal Strength (dBm)": -74.5,
        "Signal Variation of Received Signal Strength (dBm)": 3,
    },
    {
        "id": "P4",
        "Clutter height (m)": 4,
        "Distance (m)": 1028,
        "Mean Received Signal Strength (dBm)": -79.5,
        "Signal Variation of Received Signal Strength (dBm)": 9,
    },
    {
        "id": "P5",
        "Clutter height (m)": 5,
        "Distance (m)": 2207,
        "Mean Received Signal Strength (dBm)": -87.0,
        "Signal Variation of Received Signal Strength (dBm)": 0,
    },
]

sorter = GLNFSorter(
    criteria=criteria,
    weights=weights,
    profiles=profiles,
    category_names=["Excelent", "Good", "Aceptable", "Critic"],
    out_of_bounds="clip",
)

result = sorter.run(alternatives)

sils = compute_sils(
    phi=result.phi1,
    assignment=result.final_assignment,
    category_order=sorter.category_names,
    profile_ids=[profile["id"] for profile in profiles],
    fictitious_dissimilarity=100.0,
)

print("Final Assignment:")
for item_id, category in result.final_assignment.items():
    print(f"  {item_id}: {category}")

print("\nCategory count:")
print(result.category_counts())

print("\nAbsolute mean SILS:")
print(sils.mean_abs)
