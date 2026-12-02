"""Reverse stress test: the smallest severity k (scenario = baseline + k * (severely adverse -
baseline)) at which a bank's projected CET1 ratio touches the 4.5% minimum."""

from __future__ import annotations

from collections.abc import Callable

K_MAX = 20.0
TOL = 1e-4


def breaking_severity(
    min_ratio_at: Callable[[float], float], floor: float, k_max: float = K_MAX
) -> float | None:
    """Bisection on k in [0, k_max]; None if the bank never breaches within k_max."""
    if min_ratio_at(0.0) <= floor:
        return 0.0
    if min_ratio_at(k_max) > floor:
        return None
    lo, hi = 0.0, k_max
    while hi - lo > TOL:
        mid = 0.5 * (lo + hi)
        if min_ratio_at(mid) <= floor:
            hi = mid
        else:
            lo = mid
    return hi
