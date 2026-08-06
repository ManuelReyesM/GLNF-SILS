"""PROMETHEE preference functions (Types I-VI)."""

from __future__ import annotations

import math
from typing import Literal

PreferenceType = Literal[
    "usual",
    "u_shape",
    "v_shape",
    "level",
    "linear",
    "gaussian",
]


def preference(
    preference_type: PreferenceType | str,
    a: float,
    b: float,
    *,
    maximize: bool = True,
    p: float | None = None,
    q: float | None = None,
    s: float | None = None,
    level_value: float = 0.5,
) -> float:
    """Return the unicriterion preference degree ``P(a, b)`` in ``[0, 1]``.

    The deviation is ``a - b`` for a maximized criterion and ``b - a`` for
    a minimized criterion.
    """
    a_value = float(a)
    b_value = float(b)
    if not math.isfinite(a_value) or not math.isfinite(b_value):
        raise ValueError("Criterion values must be finite numbers")

    d = a_value - b_value if maximize else b_value - a_value

    if preference_type == "usual":
        return 1.0 if d > 0.0 else 0.0

    if preference_type == "u_shape":
        q_value = _non_negative(q, "q", preference_type)
        return 1.0 if d > q_value else 0.0

    if preference_type == "v_shape":
        p_value = _positive(p, "p", preference_type)
        if d <= 0.0:
            return 0.0
        if d >= p_value:
            return 1.0
        return d / p_value

    if preference_type == "level":
        q_value, p_value = _ordered_thresholds(q, p, preference_type)
        if not 0.0 < level_value < 1.0:
            raise ValueError("level_value must satisfy 0 < level_value < 1")
        if d <= q_value:
            return 0.0
        if d <= p_value:
            return float(level_value)
        return 1.0

    if preference_type == "linear":
        q_value, p_value = _ordered_thresholds(q, p, preference_type)
        if d <= q_value:
            return 0.0
        if d >= p_value:
            return 1.0
        return (d - q_value) / (p_value - q_value)

    if preference_type == "gaussian":
        s_value = _positive(s, "s", preference_type)
        if d <= 0.0:
            return 0.0
        return 1.0 - math.exp(-(d * d) / (2.0 * s_value * s_value))

    raise ValueError(f"Unknown preference function: {preference_type!r}")


def _non_negative(value: float | None, name: str, kind: str) -> float:
    if value is None:
        raise ValueError(f"{kind} requires {name}")
    result = float(value)
    if not math.isfinite(result) or result < 0.0:
        raise ValueError(f"{name} must be a finite number >= 0")
    return result


def _positive(value: float | None, name: str, kind: str) -> float:
    if value is None:
        raise ValueError(f"{kind} requires {name}")
    result = float(value)
    if not math.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be a finite number > 0")
    return result


def _ordered_thresholds(
    q: float | None,
    p: float | None,
    kind: str,
) -> tuple[float, float]:
    q_value = _non_negative(q, "q", kind)
    p_value = _positive(p, "p", kind)
    if p_value <= q_value:
        raise ValueError(f"{kind} requires p > q")
    return q_value, p_value


# Backwards-compatible name used by the original files.
pref_func = preference
