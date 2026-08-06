from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from glnf_sort import GLNFSorter, compute_sils

criteria = {
    "quality": {"type": "linear", "maximize": True, "q": 0, "p": 4},
    "cost": {"type": "linear", "maximize": False, "q": 0, "p": 40},
}
weights = {"quality": 0.6, "cost": 0.4}
profiles = [
    {"id": "r1", "quality": 10, "cost": 10},
    {"id": "r2", "quality": 7, "cost": 30},
    {"id": "r3", "quality": 4, "cost": 60},
    {"id": "r4", "quality": 0, "cost": 100},
]
alternatives = [
    {"id": "A", "quality": 9, "cost": 20},
    {"id": "B", "quality": 7, "cost": 35},
    {"id": "C", "quality": 5, "cost": 50},
    {"id": "D", "quality": 2, "cost": 85},
]

sorter = GLNFSorter(
    criteria,
    weights,
    profiles,
    category_names=["High", "Medium", "Low"],
)
glnf_result = sorter.run(alternatives)
print("Final assignment:", glnf_result.final_assignment)

sils_result = compute_sils(
    glnf_result.phi1,
    glnf_result.final_assignment,
    sorter.category_names,
    [profile["id"] for profile in profiles],
    fictitious_dissimilarity=0.2,
)
print("Mean absolute SILS:", sils_result.mean_abs)
print("Items outside +/-1:", sils_result.outside_limits[1.0])
