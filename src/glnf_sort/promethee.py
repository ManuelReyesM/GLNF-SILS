"""PROMETHEE II net-flow calculation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

Alternative = Mapping[str, Any]
CriterionConfig = Mapping[str, Any]


@dataclass(frozen=True, slots=True)
class FlowResult:
    """PROMETHEE II positive, negative and net flows."""

    ids: tuple[str, ...]
    phi_plus: dict[str, float]
    phi_minus: dict[str, float]
    phi: dict[str, float]

    def ranking(self) -> list[tuple[str, float]]:
        """Return alternatives sorted by descending net flow."""
        return sorted(self.phi.items(), key=lambda item: item[1], reverse=True)


class Promethee:
    """Compute PROMETHEE II flows for alternatives evaluated on many criteria.

    Parameters use the same dictionary shape as the user's original code::

        criteria = {
            "cost": {"type": "linear", "maximize": False, "q": 0, "p": 10},
            "quality": {"type": "usual", "maximize": True},
        }
    """

    def __init__(
        self,
        criteria: Mapping[str, CriterionConfig],
        weights: Mapping[str, float],
        *,
        normalize_weights: bool = True,
        check_weight_sum: bool = True,
        tolerance: float = 1e-9,
        chunk_size: int = 256,
    ) -> None:
        if not criteria:
            raise ValueError("At least one criterion is required")
        if chunk_size < 1:
            raise ValueError("chunk_size must be >= 1")

        self.criteria = {name: dict(config) for name, config in criteria.items()}
        self.weights = {name: float(value) for name, value in weights.items()}
        self.tolerance = float(tolerance)
        self.chunk_size = int(chunk_size)

        unknown_weights = set(self.weights) - set(self.criteria)
        if unknown_weights:
            raise ValueError(f"Weights supplied for unknown criteria: {sorted(unknown_weights)}")

        for name in self.criteria:
            self.weights.setdefault(name, 0.0)

        if any(not np.isfinite(weight) or weight < 0.0 for weight in self.weights.values()):
            raise ValueError("Weights must be finite and non-negative")

        if normalize_weights:
            total = sum(self.weights.values())
            if total <= 0.0:
                raise ValueError("At least one weight must be positive")
            self.weights = {name: value / total for name, value in self.weights.items()}

        if check_weight_sum and abs(sum(self.weights.values()) - 1.0) > self.tolerance:
            raise ValueError(
                f"Weights must sum to 1; current sum is {sum(self.weights.values()):.12g}"
            )

        self._active = [
            (name, self.criteria[name], self.weights[name])
            for name in self.criteria
            if self.weights[name] > 0.0
        ]
        if not self._active:
            raise ValueError("No active criterion: all weights are zero")

        self.result: FlowResult | None = None
        self.phi_plus: dict[str, float] = {}
        self.phi_minus: dict[str, float] = {}
        self.phi: dict[str, float] = {}

    def flows(self, alternatives: Sequence[Alternative]) -> FlowResult:
        """Calculate PROMETHEE II flows using equations (4)-(7) of the paper.

        The implementation is vectorized in blocks. It remains an ``O(n^2 m)``
        pairwise method, but avoids storing the complete ``n x n`` matrix.
        """
        ids, values = self._validate_and_matrix(alternatives)
        n = len(ids)
        if n < 2:
            raise ValueError("PROMETHEE flows require at least two alternatives")

        positive = np.zeros(n, dtype=float)
        negative = np.zeros(n, dtype=float)

        for start in range(0, n, self.chunk_size):
            stop = min(start + self.chunk_size, n)
            aggregated = np.zeros((stop - start, n), dtype=float)

            for criterion_index, (_, config, weight) in enumerate(self._active):
                row_values = values[start:stop, criterion_index][:, None]
                all_values = values[:, criterion_index][None, :]
                deviation = row_values - all_values
                if not bool(config.get("maximize", True)):
                    deviation = -deviation
                aggregated += weight * _preference_array(deviation, config)

            positive[start:stop] = aggregated.sum(axis=1)
            negative += aggregated.sum(axis=0)

        denominator = float(n - 1)
        positive /= denominator
        negative /= denominator
        net = positive - negative

        result = FlowResult(
            ids=tuple(ids),
            phi_plus={item_id: float(positive[i]) for i, item_id in enumerate(ids)},
            phi_minus={item_id: float(negative[i]) for i, item_id in enumerate(ids)},
            phi={item_id: float(net[i]) for i, item_id in enumerate(ids)},
        )
        self.result = result
        self.phi_plus = result.phi_plus.copy()
        self.phi_minus = result.phi_minus.copy()
        self.phi = result.phi.copy()
        return result

    def ranking(self) -> list[tuple[str, float]]:
        """Return the ranking from the most recent call to :meth:`flows`."""
        if self.result is None:
            raise RuntimeError("Call flows() before ranking()")
        return self.result.ranking()

    def _validate_and_matrix(
        self,
        alternatives: Sequence[Alternative],
    ) -> tuple[list[str], np.ndarray]:
        ids: list[str] = []
        rows: list[list[float]] = []
        active_names = [name for name, _, _ in self._active]

        for position, alternative in enumerate(alternatives):
            if "id" not in alternative:
                raise ValueError(f"Alternative at position {position} has no 'id'")
            item_id = alternative["id"]
            if not isinstance(item_id, str) or not item_id:
                raise ValueError("Every alternative id must be a non-empty string")
            ids.append(item_id)

            row: list[float] = []
            for name in active_names:
                if name not in alternative:
                    raise ValueError(f"Alternative {item_id!r} has no value for criterion {name!r}")
                try:
                    value = float(alternative[name])
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"Criterion {name!r} of alternative {item_id!r} is not numeric"
                    ) from exc
                if not np.isfinite(value):
                    raise ValueError(
                        f"Criterion {name!r} of alternative {item_id!r} must be finite"
                    )
                row.append(value)
            rows.append(row)

        if len(ids) != len(set(ids)):
            raise ValueError("Alternative ids must be unique")

        return ids, np.asarray(rows, dtype=float)


def _preference_array(deviation: np.ndarray, config: CriterionConfig) -> np.ndarray:
    kind = config.get("type")

    if kind == "usual":
        return (deviation > 0.0).astype(float)

    if kind == "u_shape":
        q = _threshold(config, "q", minimum=0.0)
        return (deviation > q).astype(float)

    if kind == "v_shape":
        p = _threshold(config, "p", strictly_positive=True)
        return np.clip(deviation / p, 0.0, 1.0)

    if kind == "level":
        q, p = _q_p(config)
        level_value = float(config.get("level_value", config.get("v", 0.5)))
        if not 0.0 < level_value < 1.0:
            raise ValueError("level_value must satisfy 0 < level_value < 1")
        return np.where(
            deviation <= q,
            0.0,
            np.where(deviation <= p, level_value, 1.0),
        )

    if kind == "linear":
        q, p = _q_p(config)
        return np.clip((deviation - q) / (p - q), 0.0, 1.0)

    if kind == "gaussian":
        s = _threshold(config, "s", strictly_positive=True)
        result = 1.0 - np.exp(-(deviation * deviation) / (2.0 * s * s))
        return np.where(deviation <= 0.0, 0.0, result)

    raise ValueError(f"Unknown preference function: {kind!r}")


def _threshold(
    config: CriterionConfig,
    key: str,
    *,
    minimum: float | None = None,
    strictly_positive: bool = False,
) -> float:
    if key not in config or config[key] is None:
        raise ValueError(f"Preference function {config.get('type')!r} requires {key!r}")
    value = float(config[key])
    if not np.isfinite(value):
        raise ValueError(f"Threshold {key!r} must be finite")
    if strictly_positive and value <= 0.0:
        raise ValueError(f"Threshold {key!r} must be > 0")
    if minimum is not None and value < minimum:
        raise ValueError(f"Threshold {key!r} must be >= {minimum}")
    return value


def _q_p(config: CriterionConfig) -> tuple[float, float]:
    q = _threshold(config, "q", minimum=0.0)
    p = _threshold(config, "p", strictly_positive=True)
    if p <= q:
        raise ValueError("Linear and level functions require p > q")
    return q, p
