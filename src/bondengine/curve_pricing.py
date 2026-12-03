from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondengine.bond import Bond
from bondengine.market import MarketDataError, MarketSnapshot, ZeroCurve
from bondengine.numerics import SolverError, solve_decreasing
from bondengine.pricing import (
    PRICE_TOLERANCE,
    CashflowProfile,
    PricingError,
    cashflow_profile,
    solve_yield,
)

SPREAD_FLOOR = -0.10
SPREAD_CAP = 1.0


@dataclass(frozen=True, slots=True)
class CurveValuation:
    isin: str
    settlement: date
    clean_price: float
    dirty_price: float
    accrued_interest: float
    yield_to_maturity: float
    z_spread: float
    cs01: float


@dataclass(frozen=True, slots=True)
class _Discounting:
    amounts: np.ndarray
    tau: np.ndarray
    risk_free: np.ndarray


def dirty_from_curve(
    bond: Bond, settlement: date, curve: ZeroCurve, spread: float = 0.0
) -> float:
    discounting = _discounting(curve, cashflow_profile(bond, settlement), settlement)
    return _value_and_slope(discounting, spread)[0]


def z_spread(bond: Bond, settlement: date, curve: ZeroCurve, clean_price: float) -> float:
    if not (math.isfinite(clean_price) and clean_price > 0):
        raise PricingError(f"{bond.isin}: clean price must be positive, got {clean_price}")
    profile = cashflow_profile(bond, settlement)
    discounting = _discounting(curve, profile, settlement)
    return _solve_spread(discounting, clean_price + profile.accrued, bond.isin)


def fair_value(bond: Bond, settlement: date, market: MarketSnapshot) -> CurveValuation:
    profile = cashflow_profile(bond, settlement)
    discounting = _discounting(market.curve, profile, settlement)
    credit = market.spread_curve(bond.rating).spread(discounting.tau)
    pv = discounting.amounts * discounting.risk_free * np.exp(-credit * discounting.tau)
    dirty = float(pv.sum())

    spread = _solve_spread(discounting, dirty, bond.isin)
    _, slope = _value_and_slope(discounting, spread)
    return CurveValuation(
        isin=bond.isin,
        settlement=settlement,
        clean_price=dirty - profile.accrued,
        dirty_price=dirty,
        accrued_interest=profile.accrued,
        yield_to_maturity=solve_yield(profile, dirty),
        z_spread=spread,
        cs01=-slope * 1e-4,
    )


def _discounting(curve: ZeroCurve, profile: CashflowProfile, settlement: date) -> _Discounting:
    if settlement < curve.as_of:
        raise MarketDataError(f"settlement {settlement} precedes curve date {curve.as_of}")
    t_settle = curve.time(settlement)
    t_pay = np.fromiter(
        (curve.time(d) for d in profile.payment_dates),
        dtype=float,
        count=len(profile.payment_dates),
    )
    t_pay = np.maximum(t_pay, t_settle)
    return _Discounting(
        amounts=profile.amounts,
        tau=t_pay - t_settle,
        risk_free=curve.discount(t_pay) / curve.discount(t_settle),
    )


def _value_and_slope(discounting: _Discounting, spread: float) -> tuple[float, float]:
    pv = discounting.amounts * discounting.risk_free * np.exp(-spread * discounting.tau)
    return float(pv.sum()), -float(pv @ discounting.tau)


def _solve_spread(discounting: _Discounting, dirty_target: float, isin: str) -> float:
    try:
        return solve_decreasing(
            lambda s: _value_and_slope(discounting, s),
            dirty_target,
            SPREAD_FLOOR,
            SPREAD_CAP,
            x0=0.01,
            tolerance=PRICE_TOLERANCE * max(1.0, dirty_target),
        )
    except SolverError as exc:
        raise PricingError(f"{isin}: implied z-spread: {exc}") from None