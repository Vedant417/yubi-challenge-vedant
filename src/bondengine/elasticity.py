from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

HUBER_K = 1.345
MAD_TO_SIGMA = 1.4826
Z_95 = 1.959963984540054


class ElasticityError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class ElasticityEstimate:
    elasticity: float
    std_error: float
    r_squared: float
    observations: int
    center_log_price: float
    center_log_quantity: float
    downweighted: int

    @property
    def ci95(self) -> tuple[float, float]:
        half = Z_95 * self.std_error
        return self.elasticity - half, self.elasticity + half

    @property
    def is_elastic(self) -> bool:
        return self.elasticity < -1.0

    def demand(self, price: float) -> float:
        _require_positive("price", price)
        log_q = self.center_log_quantity + self.elasticity * (
            math.log(price) - self.center_log_price
        )
        return math.exp(log_q)

    def clearing_price(self, quantity: float) -> float:
        _require_positive("quantity", quantity)
        if abs(self.elasticity) < 1e-12:
            raise ElasticityError("demand is perfectly inelastic; no unique clearing price")
        log_p = self.center_log_price + (
            math.log(quantity) - self.center_log_quantity
        ) / self.elasticity
        return math.exp(log_p)

    def yield_semi_elasticity(self, modified_duration: float) -> float:
        """Relative change in demand per unit change in yield: d ln Q / dy."""
        return -self.elasticity * modified_duration

    def demand_change_per_bp(self, modified_duration: float) -> float:
        return math.expm1(self.yield_semi_elasticity(modified_duration) * 1e-4)


def estimate_elasticity(
    prices: Sequence[float] | np.ndarray,
    quantities: Sequence[float] | np.ndarray,
    *,
    robust: bool = True,
    max_iterations: int = 50,
) -> ElasticityEstimate:
    p = np.asarray(prices, dtype=float)
    q = np.asarray(quantities, dtype=float)
    if p.ndim != 1 or p.shape != q.shape:
        raise ElasticityError("prices and quantities must be one-dimensional and equal length")
    if p.size < 3:
        raise ElasticityError(f"need at least 3 observations, got {p.size}")
    if not (np.isfinite(p).all() and np.isfinite(q).all()):
        raise ElasticityError("observations contain non-finite values")
    if (p <= 0).any() or (q <= 0).any():
        raise ElasticityError("prices and quantities must be strictly positive")

    log_p = np.log(p)
    log_q = np.log(q)
    x = log_p - log_p.mean()
    if float(x @ x) < 1e-18:
        raise ElasticityError("prices do not vary; elasticity is not identifiable")

    weights = np.ones_like(x)
    slope, intercept = _weighted_fit(x, log_q, weights)
    if robust:
        for _ in range(max_iterations):
            residuals = log_q - (intercept + slope * x)
            scale = MAD_TO_SIGMA * float(np.median(np.abs(residuals - np.median(residuals))))
            if scale == 0.0:
                break
            u = np.abs(residuals) / (HUBER_K * scale)
            updated = np.where(u <= 1.0, 1.0, 1.0 / np.maximum(u, 1e-300))
            converged = float(np.max(np.abs(updated - weights))) < 1e-10
            weights = updated
            slope, intercept = _weighted_fit(x, log_q, weights)
            if converged:
                break

    residuals = log_q - (intercept + slope * x)
    w_sum = float(weights.sum())
    x_bar = float(weights @ x) / w_sum
    y_bar = float(weights @ log_q) / w_sum
    sxx = float(weights @ (x - x_bar) ** 2)
    sse = float(weights @ residuals**2)
    sst = float(weights @ (log_q - y_bar) ** 2)
    dof = p.size - 2
    std_error = math.sqrt(sse / dof / sxx) if dof > 0 else math.inf

    return ElasticityEstimate(
        elasticity=slope,
        std_error=std_error,
        r_squared=1.0 - sse / sst if sst > 0 else 1.0,
        observations=int(p.size),
        center_log_price=float(log_p.mean()),
        center_log_quantity=intercept,
        downweighted=int((weights < 1.0).sum()),
    )


def _weighted_fit(x: np.ndarray, y: np.ndarray, w: np.ndarray) -> tuple[float, float]:
    w_sum = float(w.sum())
    x_bar = float(w @ x) / w_sum
    y_bar = float(w @ y) / w_sum
    dx = x - x_bar
    sxx = float(w @ dx**2)
    slope = float(w @ (dx * (y - y_bar))) / sxx
    return slope, y_bar - slope * x_bar


def _require_positive(name: str, value: float) -> None:
    if not (math.isfinite(value) and value > 0):
        raise ElasticityError(f"{name} must be positive and finite, got {value}")