"""Silhouette for Sorting (SILS)"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


@dataclass(frozen=True, slots=True)
class SILSResult:
    """Per-item SILS values and article-grounded aggregate diagnostics."""

    per_item: dict[str, float]
    u: dict[str, float]
    h: dict[str, float]
    l: dict[str, float]
    centroids: dict[str, float]
    counts: dict[str, int]
    mean_abs: float
    mean_signed: float
    per_category_mean_abs: dict[str, float]
    per_category_mean_signed: dict[str, float]
    outside_limits: dict[float, int]
    direction: dict[str, str]
    fictitious_upper: float
    fictitious_lower: float

    @property
    def sils(self) -> float:
        """Compatibility property: overall quality is the mean absolute SILS."""
        return self.mean_abs


def compute_sils(
    phi: Mapping[str, float],
    assignment: Mapping[str, str],
    category_order: Sequence[str],
    profile_ids: Sequence[str],
    *,
    fictitious_dissimilarity: float | tuple[float, float] = 100.0,
    control_limits: Sequence[float] = (1.0, 1.5),
    tolerance: float = 1e-12,
) -> SILSResult:
    """Compute SILS exactly from equations (9)-(13) of Barrera et al.

    phi must contain the global PROMETHEE net flows for both alternatives
    and limiting profiles, calculated together on A + R. profile_ids
    must contain K + 1 profile ids ordered from best to worst.

    The paper's methodological default is d_t = 100. Its 8,157-customer
    case study also evaluates the flexible value d_t = 0.2.
    """
    categories = list(category_order)
    profiles = list(profile_ids)
    if not categories:
        raise ValueError("At least one category is required")
    if len(categories) != len(set(categories)):
        raise ValueError("Category names must be unique")
    if len(profiles) != len(categories) + 1:
        raise ValueError("SILS requires K + 1 limiting profiles for K categories")
    if len(profiles) != len(set(profiles)):
        raise ValueError("Profile ids must be unique")

    d_upper, d_lower = _parse_fictitious(fictitious_dissimilarity)
    phi_values = {item_id: float(value) for item_id, value in phi.items()}

    missing_profiles = [profile_id for profile_id in profiles if profile_id not in phi_values]
    if missing_profiles:
        raise ValueError(f"Missing net flows for profiles: {missing_profiles}")

    groups: dict[str, list[str]] = {category: [] for category in categories}
    for item_id, category in assignment.items():
        if item_id not in phi_values:
            raise ValueError(f"Missing net flow for alternative {item_id!r}")
        if category not in groups:
            raise ValueError(f"Unknown category {category!r} for alternative {item_id!r}")
        groups[category].append(item_id)

    centroids = {
        category: (phi_values[profiles[index]] + phi_values[profiles[index + 1]]) / 2.0
        for index, category in enumerate(categories)
    }
    counts = {category: len(groups[category]) for category in categories}

    per_item: dict[str, float] = {}
    u_values: dict[str, float] = {}
    h_values: dict[str, float] = {}
    l_values: dict[str, float] = {}
    direction: dict[str, str] = {}

    for category_index, category in enumerate(categories):
        current_ids = groups[category]
        current_count = len(current_ids)
        if current_count == 0:
            continue

        upper_category = categories[category_index - 1] if category_index > 0 else None
        lower_category = (
            categories[category_index + 1]
            if category_index < len(categories) - 1
            else None
        )

        for item_id in current_ids:
            x = phi_values[item_id]

            # Equation (10): the self-distance is included in the sum (and is
            # zero), the category centroid is added, and the denominator is N_h.
            u_i = (
                sum(abs(x - phi_values[other_id]) for other_id in current_ids)
                + abs(x - centroids[category])
            ) / current_count

            # Equations (11) and (12) intentionally use directed differences,
            # not absolute distances.
            if upper_category is None:
                h_i = d_upper
            else:
                upper_ids = groups[upper_category]
                h_i = (
                    sum(phi_values[other_id] - x for other_id in upper_ids)
                    + (centroids[upper_category] - x)
                ) / (len(upper_ids) + 1)

            if lower_category is None:
                l_i = d_lower
            else:
                lower_ids = groups[lower_category]
                l_i = (
                    sum(x - phi_values[other_id] for other_id in lower_ids)
                    + (x - centroids[lower_category])
                ) / (len(lower_ids) + 1)

            first_term = _normalized_difference(l_i, u_i, tolerance)
            second_term = _normalized_difference(h_i, u_i, tolerance)
            sils_i = first_term - second_term

            # Only absorb microscopic floating-point spillover beyond the
            # theoretical interval. Material violations remain visible.
            if 2.0 < sils_i <= 2.0 + tolerance:
                sils_i = 2.0
            elif -2.0 - tolerance <= sils_i < -2.0:
                sils_i = -2.0

            per_item[item_id] = sils_i
            u_values[item_id] = u_i
            h_values[item_id] = h_i
            l_values[item_id] = l_i
            if sils_i > 1.0:
                direction[item_id] = "higher"
            elif sils_i < -1.0:
                direction[item_id] = "lower"
            else:
                direction[item_id] = "current"

    values = list(per_item.values())
    mean_abs = sum(abs(value) for value in values) / len(values) if values else 0.0
    mean_signed = sum(values) / len(values) if values else 0.0

    per_category_mean_abs: dict[str, float] = {}
    per_category_mean_signed: dict[str, float] = {}
    for category in categories:
        category_values = [per_item[item_id] for item_id in groups[category]]
        if category_values:
            per_category_mean_abs[category] = sum(
                abs(value) for value in category_values
            ) / len(category_values)
            per_category_mean_signed[category] = sum(category_values) / len(category_values)

    normalized_limits = sorted({abs(float(limit)) for limit in control_limits})
    outside_limits = {
        limit: sum(abs(value) > limit for value in values)
        for limit in normalized_limits
    }

    return SILSResult(
        per_item=per_item,
        u=u_values,
        h=h_values,
        l=l_values,
        centroids=centroids,
        counts=counts,
        mean_abs=mean_abs,
        mean_signed=mean_signed,
        per_category_mean_abs=per_category_mean_abs,
        per_category_mean_signed=per_category_mean_signed,
        outside_limits=outside_limits,
        direction=direction,
        fictitious_upper=d_upper,
        fictitious_lower=d_lower,
    )


def analyze_sorting_quality(result: SILSResult) -> dict[str, object]:
    """Return diagnostics without inventing unsupported quality thresholds.

    The article interprets lower mean absolute SILS as better and uses control
    limits such as +/-1 and +/-1.5. It does not define generic labels such as
    "good" or "poor" from arbitrary mean cut-offs, so this helper does not
    create them.
    """
    return {
        "mean_abs_sils": result.mean_abs,
        "mean_signed_sils": result.mean_signed,
        "per_category_mean_abs": result.per_category_mean_abs.copy(),
        "outside_limits": result.outside_limits.copy(),
        "higher_reallocation_candidates": [
            item_id for item_id, value in result.per_item.items() if value > 1.0
        ],
        "lower_reallocation_candidates": [
            item_id for item_id, value in result.per_item.items() if value < -1.0
        ],
    }


def _normalized_difference(neighbour: float, current: float, tolerance: float) -> float:
    denominator = max(neighbour, current)
    numerator = neighbour - current
    if abs(denominator) <= tolerance:
        if abs(numerator) <= tolerance:
            return 0.0
        raise ValueError(
            "SILS encountered a zero denominator with non-zero numerator. "
            "Check category order and the net-flow values used as dissimilarities."
        )
    return numerator / denominator


def _parse_fictitious(value: float | tuple[float, float]) -> tuple[float, float]:
    if isinstance(value, tuple):
        if len(value) != 2:
            raise ValueError("fictitious_dissimilarity tuple must contain (upper, lower)")
        upper, lower = float(value[0]), float(value[1])
    else:
        upper = lower = float(value)
    if upper < 0.0 or lower < 0.0:
        raise ValueError("Fictitious dissimilarities must be non-negative")
    return upper, lower
