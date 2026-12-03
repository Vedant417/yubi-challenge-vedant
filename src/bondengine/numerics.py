from __future__ import annotations

import math
from collections.abc import Callable

ValueAndSlope = Callable[[float], tuple[float, float]]


class SolverError(ValueError):
    pass


def solve_decreasing(
    value_and_slope: ValueAndSlope,
    target: float,
    lo: float,
    hi: float,
    *,
    x0: float,
    tolerance: float,
    max_iterations: int = 100,
) -> float:
    """Root of a strictly decreasing function via Newton steps guarded by a shrinking bracket."""
    value_lo, _ = value_and_slope(lo)
    value_hi, _ = value_and_slope(hi)
    if not value_hi <= target <= value_lo:
        raise SolverError(
            f"target {target:.6f} is outside [{value_hi:.6f}, {value_lo:.6f}] on [{lo}, {hi}]"
        )

    x = min(max(x0, lo), hi)
    for _ in range(max_iterations):
        value, slope = value_and_slope(x)
        error = value - target
        if abs(error) <= tolerance:
            return x
        if error > 0:
            lo = x
        else:
            hi = x
        newton = x - error / slope if slope < 0 else math.nan
        x = newton if lo < newton < hi else 0.5 * (lo + hi)
        if hi - lo <= 1e-15:
            return x
    raise SolverError(f"did not converge in {max_iterations} iterations")