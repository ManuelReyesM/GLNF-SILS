# glnf-sort

'glnf-sort' is a Python package for multi-criteria decision analysis based on:

- **PROMETHEE II**, for computing positive, negative and net preference flows.
- **GLNF Sorting** (*Global Local Net Flow Sorting*), for assigning alternatives to ordered categories.
- **SILS** (*Silhouette for Sorting*), for assessing the quality and stability of the obtained assignments.

The package is designed as an independent Python adaptation of the PROMETHEE/GLNF methodology described by Barrera, Segura and Maroto, taking their publications and the R package 'PrometheeTools' as methodological references. It is intended to be reusable across different ranking and sorting problems, not only for one specific case study.

> **Project status:** version '0.1.0', initial alpha implementation. Before using this package for real operational decisions, validate the results against reference data and review the problem parametrization carefully.

## What problem does it solve?

In a multi-criteria sorting problem, a set of alternatives is evaluated according to several criteria. The goal is not only to rank the alternatives, but to assign them to predefined ordered categories, for example:

'''text
Excellent > Good > Acceptable > Critical
'''

GLNF Sorting uses limiting profiles to separate these ordered categories. It first performs a global assignment using PROMETHEE II flows and then applies local searches to refine the assignment of alternatives located near category boundaries.

## Development installation

Clone the repository and move into the project folder:

'''bash
git clone https://github.com/ManuelReyesM/glnf-sort.git
cd glnf-sort
'''

Create a virtual environment and install the package in editable mode.

### Windows PowerShell

'''powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
'''

### Linux/macOS

'''bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pytest
'''

The tests can also be executed directly because the repository adds the 'src' directory to the 'pytest' configuration:

'''bash
pytest
'''

## Minimal example

'''python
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
    criteria=criteria,
    weights=weights,
    profiles=profiles,
    category_names=["High", "Medium", "Low"],
)

result = sorter.run(alternatives)

sils = compute_sils(
    phi=result.phi1,
    assignment=result.final_assignment,
    category_order=sorter.category_names,
    profile_ids=[profile["id"] for profile in profiles],
    fictitious_dissimilarity=0.2,
)

print(result.final_assignment)
print(sils.mean_abs)
print(sils.outside_limits)
'''

## Radio network example

The repository includes a radio network planning example in:

'''text
examples/radio_network_example.py
'''

This example shows how to classify measurement points into ordered radio-quality categories using criteria such as:

- clutter height,
- transmitter-receiver distance,
- mean received signal strength,
- received signal strength variation.

This example is included to illustrate how the package can be applied to radio-propagation data, but the package itself is general and can be used with any set of alternatives and criteria.

## Package structure

'''text
glnf-sort/
│
├── src/
│   └── glnf_sort/
│       ├── __init__.py
│       ├── preference.py
│       ├── promethee.py
│       ├── glnf.py
│       └── sils.py
│
├── examples/
│   ├── basic_usage.py
│   └── radio_network_example.py
│
├── tests/
│   ├── conftest.py
│   ├── test_preference.py
│   ├── test_promethee.py
│   ├── test_glnf.py
│   └── test_sils.py
│
├── docs/
│   ├── API_ES.md
│   └── REFERENCES.md
│
├── README.md
├── ACKNOWLEDGEMENTS.md
├── CHANGELOG.md
├── CITATION.cff
├── LICENSE
├── MANIFEST.in
└── pyproject.toml
'''

## Main modules

### 'preference.py'

Implements the PROMETHEE preference functions: usual, U-shape, V-shape, level, linear and Gaussian. Each function transforms the difference between two alternatives into a preference degree between 0 and 1.

### 'promethee.py'

Implements PROMETHEE II. It computes positive, negative and net flows from a set of alternatives, criteria, weights and preference functions. The computation is performed in chunks with NumPy to reduce memory usage in problems with many alternatives.

### 'glnf.py'

Implements GLNF Sorting. For 'K' ordered categories, it requires 'K + 1' limiting profiles. The module performs the global search, the intra-category local search and the inter-category local search, returning both the initial and final assignments.

### 'sils.py'

Implements SILS using the full sorting-oriented formulation: category centroids, dissimilarities with respect to the current, upper and lower categories, treatment of extreme categories and global and per-category diagnostic indicators.

## Important notes about SILS

SILS should not be computed only from the flows of the alternatives. To reproduce the method correctly, the following elements are required:

1. Net flows obtained by applying PROMETHEE to alternatives and profiles together.
2. The 'K + 1' limiting profiles.
3. The centroid of each category.
4. Dissimilarities with respect to the current, upper and lower categories.

The basic interpretation used by the package is:

- 'SILS(i) < -1': possible assignment to the lower category.
- 'SILS(i) > 1': possible assignment to the upper category.
- '-1 <= SILS(i) <= 1': assignment within the basic control limits.

For global classification-quality assessment, the package uses the mean absolute SILS value. In general, a lower mean absolute value indicates a more stable classification.

## Performance

PROMETHEE is based on pairwise comparisons, so its computational complexity grows approximately as 'O(n²m)', where 'n' is the number of alternatives and 'm' is the number of criteria. To improve memory usage, flow computation is performed in chunks. The chunk size can be modified through the 'chunk_size' parameter.

## Methodological references

The full list of references is available in ['docs/REFERENCES.md'](docs/REFERENCES.md).

- Barrera, F., Segura, M., & Maroto, C. (2024). *Multiple criteria decision support system for customer segmentation using a sorting outranking method*. Expert Systems with Applications, 238, 122310. https://doi.org/10.1016/j.eswa.2023.122310
- Barrera, F., Segura, M., & Maroto, C. (2024). *Multicriteria sorting method based on global and local search for supplier segmentation*. International Transactions in Operational Research, 31(5), 3108-3134. https://doi.org/10.1111/itor.13288
- Barrera, F., Segura, M., & Maroto, C. (2023a). *PrometheeTools: PROMETHEE and GLNF for Ranking and Sorting Problems* (Version 0.1.0) [R package]. Comprehensive R Archive Network (CRAN). https://CRAN.R-project.org/package=PrometheeTools
- Barrera, F., Segura, M., & Maroto, C. (2023b). *PrometheeTools* (Development version) [R package]. GitHub. https://github.com/ifelipebj/PrometheeTools

## Attribution

This repository is an independent Python implementation based on the methodology published by Barrera, Segura and Maroto and on the functionality of the R package 'PrometheeTools'. It is not an official package by the original authors.

When using this package in academic work, please cite the methodological publications and the original 'PrometheeTools' package.

## License

This project is distributed under the MIT License. See ['LICENSE'](LICENSE) for details.
