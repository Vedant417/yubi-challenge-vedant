from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from functools import lru_cache

import numpy as np

from bondengine.bond import Bond
from bondengine.schedule import accrual_fraction, build_schedule, notional_fraction

YIELD_FLOOR = -0.5
YIELD_CAP = 5.0
_PRICE_TOLERANCE = 1e-12
_MAX_ITERATIONS = 100


class PricingError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CashflowProfile:
    amounts: np.ndarray
    periods: np.ndarray
    accrued: float
    frequency: int
    ex_coupon: bool


@dataclass(frozen=True, slots=True)
class PriceResult:
    isin: str
    settlement: date
    yield_to_maturity: float
    clean_price: float
    dirty_price: float
    accrued_interest: float
    macaulay_duration: float
    modified_duration: float
    convexity: float
    dv01: float


@lru_cache(maxsize=65536)
def cashflow_profile(bond: Bond, settlement: date) -> CashflowProfile:
    schedule = build_schedule(bond)
    try:
        idx = schedule.period_index(settlement)
    except ValueError as exc:
        raise PricingError(f"{bond.isin}: {exc}") from None

    current = schedule.periods[idx]
    ex_date = current.accrual_end - timedelta(days=bond.ex_coupon_days)
    ex_coupon = bond.ex_coupon_days > 0 and settlement >= ex_date

    annual = 100.0 * bond.coupon_rate
    if ex_coupon:
        accrued = -annual * accrual_fraction(bond, current, settlement, current.accrual_end)
    else:
        accrued = annual * accrual_fraction(bond, current, current.accrual_start, settlement)

    remaining = schedule.periods[idx:]
    amounts = np.fromiter((p.coupon for p in remaining), dtype=float, count=len(remaining))
    amounts[-1] += bond.redemption
    if ex_coupon:
        amounts[0] -= current.coupon

    frequency = int(bond.frequency)
    first = frequency * notional_fraction(bond, current, settlement, current.accrual_end)
    periods = first + np.arange(len(remaining), dtype=float)

    amounts.flags.writeable = False
    periods.flags.writeable = False
    return CashflowProfile(amounts, periods, accrued, frequency, ex_coupon)


def price_from_yield(bond: Bond, settlement: date, ytm: float) -> PriceResult:
    profile = cashflow_profile(bond, settlement)
    _check_yield(ytm, profile.frequency)
    return _result(bond, settlement, profile, ytm)


def yield_from_price(bond: Bond, settlement: date, clean_price: float) -> PriceResult:
    if not (math.isfinite(clean_price) and clean_price > 0):
        raise PricingError(f"{bond.isin}: clean price must be positive, got {clean_price}")
    profile = cashflow_profile(bond, settlement)
    ytm = solve_yield(profile, clean_price + profile.accrued)
    return _result(bond, settlement, profile, ytm)


def solve_yield(profile: CashflowProfile, dirty_target: float) -> float:
    lo, hi = YIELD_FLOOR, YIELD_CAP
    if not _dirty(profile, hi) <= dirty_target <= _dirty(profile, lo):
        raise PricingError(
            f"dirty price {dirty_target:.6f} implies a yield outside [{lo:.0%}, {hi:.0%}]"
        )

    ytm = 0.05
    for _ in range(_MAX_ITERATIONS):
        price, slope = _price_and_slope(profile, ytm)
        error = price - dirty_target
        if abs(error) <= _PRICE_TOLERANCE * max(1.0, dirty_target):
            return ytm
        if error > 0:
            lo = ytm
        else:
            hi = ytm
        newton = ytm - error / slope
        ytm = newton if lo < newton < hi else 0.5 * (lo + hi)
        if hi - lo < 1e-15:
            return ytm
    raise PricingError("yield solver did not converge")


def _dirty(profile: CashflowProfile, ytm: float) -> float:
    base = 1.0 + ytm / profile.frequency
    return float(profile.amounts @ base**-profile.periods)


def _price_and_slope(profile: CashflowProfile, ytm: float) -> tuple[float, float]:
    base = 1.0 + ytm / profile.frequency
    pv = profile.amounts * base**-profile.periods
    price = float(pv.sum())
    slope = -float(pv @ profile.periods) / (profile.frequency * base)
    return price, slope


def _result(bond: Bond, settlement: date, profile: CashflowProfile, ytm: float) -> PriceResult:
    f = profile.frequency
    base = 1.0 + ytm / f
    t = profile.periods
    pv = profile.amounts * base**-t
    dirty = float(pv.sum())
    macaulay = float(pv @ t) / (f * dirty)
    modified = macaulay / base
    convexity = float(pv @ (t * (t + 1.0))) / (f * f * base * base * dirty)
    return PriceResult(
        isin=bond.isin,
        settlement=settlement,
        yield_to_maturity=ytm,
        clean_price=dirty - profile.accrued,
        dirty_price=dirty,
        accrued_interest=profile.accrued,
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=modified * dirty * 1e-4,
    )


def _check_yield(ytm: float, frequency: int) -> None:
    if not math.isfinite(ytm) or 1.0 + ytm / frequency <= 0:
        raise PricingError(f"yield {ytm} is not valid for frequency {frequency}")