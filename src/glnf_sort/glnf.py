"""Global Local Net Flow (GLNF) sorting."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .promethee import Alternative, FlowResult, Promethee


@dataclass(frozen=True, slots=True)
class GLNFResult:
    """All intermediate and final outputs of GLNF sorting."""

    global_assignment: dict[str, str]
    final_assignment: dict[str, str]
    phi1: dict[str, float]
    phi2: dict[str, dict[str, float]]
    phi3: dict[tuple[str, str], dict[str, float]]
    profile_flows: dict[str, float]
    global_flows: FlowResult

    def category_counts(self, *, final: bool = True) -> dict[str, int]:
        source = self.final_assignment if final else self.global_assignment
        counts: dict[str, int] = {}
        for category in source.values():
            counts[category] = counts.get(category, 0) + 1
        return counts


class GLNFSorter:
    """Classify alternatives into ordered categories with GLNF sorting.

    Categories and the K + 1 limiting profiles must be ordered from best
    to worst, exactly as in the article.
    """

    def __init__(
        self,
        criteria: Mapping[str, Mapping[str, Any]],
        weights: Mapping[str, float],
        profiles: Sequence[Alternative],
        *,
        category_names: Sequence[str] | None = None,
        normalize_weights: bool = True,
        tolerance: float = 1e-9,
        chunk_size: int = 256,
        out_of_bounds: str = "raise",
    ) -> None:
        self.profiles = [dict(profile) for profile in profiles]
        if len(self.profiles) < 2:
            raise ValueError("At least two limiting profiles are required")

        self.category_names = list(category_names) if category_names is not None else [
            f"C{i + 1}" for i in range(len(self.profiles) - 1)
        ]
        if len(self.profiles) != len(self.category_names) + 1:
            raise ValueError("GLNF requires K + 1 profiles for K categories")
        if len(self.category_names) != len(set(self.category_names)):
            raise ValueError("Category names must be unique")
        if out_of_bounds not in {"raise", "clip"}:
            raise ValueError("out_of_bounds must be 'raise' or 'clip'")

        self.tolerance = float(tolerance)
        self.out_of_bounds = out_of_bounds
        self.promethee = Promethee(
            criteria,
            weights,
            normalize_weights=normalize_weights,
            tolerance=tolerance,
            chunk_size=chunk_size,
        )
        _validate_ids(self.profiles, "profiles")

        self.result: GLNFResult | None = None

    def run(self, alternatives: Sequence[Alternative]) -> GLNFResult:
        """Run the global, intra-segment and inter-segment GLNF searches."""
        alternatives_copy = [dict(alternative) for alternative in alternatives]
        _validate_ids(alternatives_copy, "alternatives")

        profile_ids = [profile["id"] for profile in self.profiles]
        alternative_ids = [alternative["id"] for alternative in alternatives_copy]
        if set(profile_ids) & set(alternative_ids):
            raise ValueError("Alternative and profile ids must be disjoint")

        global_flows = self.promethee.flows(alternatives_copy + self.profiles)
        phi1 = global_flows.phi.copy()
        profile_flows = {profile_id: phi1[profile_id] for profile_id in profile_ids}
        profile_phi = [profile_flows[profile_id] for profile_id in profile_ids]

        for index in range(len(profile_phi) - 1):
            if profile_phi[index] + self.tolerance < profile_phi[index + 1]:
                raise ValueError(
                    "Limiting profiles are not ordered by non-increasing net flow: "
                    f"phi({profile_ids[index]})={profile_phi[index]:.6g} < "
                    f"phi({profile_ids[index + 1]})={profile_phi[index + 1]:.6g}"
                )

        global_assignment = self._global_assignment(
            alternatives_copy,
            phi1,
            profile_phi,
        )
        groups = _group_alternatives(
            alternatives_copy,
            global_assignment,
            self.category_names,
        )
        phi2, preferred, non_preferred = self._intra_segment_search(groups)
        final_assignment, phi3 = self._inter_segment_search(
            groups,
            preferred,
            non_preferred,
        )

        result = GLNFResult(
            global_assignment=global_assignment,
            final_assignment=final_assignment,
            phi1=phi1,
            phi2=phi2,
            phi3=phi3,
            profile_flows=profile_flows,
            global_flows=global_flows,
        )
        self.result = result
        return result

    def _global_assignment(
        self,
        alternatives: Sequence[Alternative],
        phi1: Mapping[str, float],
        profile_phi: Sequence[float],
    ) -> dict[str, str]:
        assignment: dict[str, str] = {}

        for alternative in alternatives:
            item_id = alternative["id"]
            value = phi1[item_id]
            category_index: int | None = None

            # Iterating from the best category makes an equality with an internal
            # limiting profile belong to the upper category, as specified by the
            # article's global allocation rule.
            for index in range(len(self.category_names)):
                if (
                    value <= profile_phi[index] + self.tolerance
                    and value >= profile_phi[index + 1] - self.tolerance
                ):
                    category_index = index
                    break

            if category_index is None:
                if self.out_of_bounds == "raise":
                    raise ValueError(
                        f"Alternative {item_id!r} has phi={value:.6g}, outside the "
                        f"limiting-profile interval [{profile_phi[-1]:.6g}, "
                        f"{profile_phi[0]:.6g}]. Profiles should represent the "
                        "worst and best possible evaluations."
                    )
                category_index = 0 if value > profile_phi[0] else len(self.category_names) - 1

            assignment[item_id] = self.category_names[category_index]

        return assignment

    def _intra_segment_search(
        self,
        groups: Mapping[str, Sequence[Alternative]],
    ) -> tuple[
        dict[str, dict[str, float]],
        dict[str, list[Alternative]],
        dict[str, list[Alternative]],
    ]:
        phi2: dict[str, dict[str, float]] = {}
        preferred = {category: [] for category in self.category_names}
        non_preferred = {category: [] for category in self.category_names}

        for category in self.category_names:
            alternatives = list(groups.get(category, []))
            if not alternatives:
                phi2[category] = {}
                continue
            if len(alternatives) == 1:
                local_phi = {alternatives[0]["id"]: 0.0}
            else:
                local_phi = self.promethee.flows(alternatives).phi.copy()
            phi2[category] = local_phi

            for alternative in alternatives:
                if local_phi[alternative["id"]] >= -self.tolerance:
                    preferred[category].append(alternative)
                else:
                    non_preferred[category].append(alternative)

        return phi2, preferred, non_preferred

    def _inter_segment_search(
        self,
        groups: Mapping[str, Sequence[Alternative]],
        preferred: Mapping[str, Sequence[Alternative]],
        non_preferred: Mapping[str, Sequence[Alternative]],
    ) -> tuple[dict[str, str], dict[tuple[str, str], dict[str, float]]]:
        final_assignment = {
            alternative["id"]: category
            for category, alternatives in groups.items()
            for alternative in alternatives
        }
        phi3: dict[tuple[str, str], dict[str, float]] = {}

        for index in range(len(self.category_names) - 1):
            upper = self.category_names[index]
            lower = self.category_names[index + 1]
            candidates = list(non_preferred.get(upper, [])) + list(preferred.get(lower, []))

            if not candidates:
                continue
            _validate_ids(candidates, f"boundary {upper}/{lower}")

            if len(candidates) == 1:
                local_phi = {candidates[0]["id"]: 0.0}
            else:
                local_phi = self.promethee.flows(candidates).phi.copy()
            phi3[(upper, lower)] = local_phi

            for alternative in candidates:
                item_id = alternative["id"]
                final_assignment[item_id] = (
                    upper if local_phi[item_id] >= -self.tolerance else lower
                )

        return final_assignment, phi3


# Familiar name retained for users migrating from the original files.
GLNF = GLNFSorter


def _validate_ids(items: Sequence[Alternative], label: str) -> None:
    ids: list[str] = []
    for position, item in enumerate(items):
        if "id" not in item:
            raise ValueError(f"{label} item at position {position} has no 'id'")
        item_id = item["id"]
        if not isinstance(item_id, str) or not item_id:
            raise ValueError(f"Every id in {label} must be a non-empty string")
        ids.append(item_id)
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate ids found in {label}")


def _group_alternatives(
    alternatives: Sequence[Alternative],
    assignment: Mapping[str, str],
    categories: Sequence[str],
) -> dict[str, list[Alternative]]:
    groups = {category: [] for category in categories}
    for alternative in alternatives:
        groups[assignment[alternative["id"]]].append(alternative)
    return groups
