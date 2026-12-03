from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np

from bondengine.bond import Bond
from bondengine.pricing import (
    PRICE_TOLERANCE,
    YIELD_CAP,
    YIELD_FLOOR,
    PricingError,
    cashflow_profile,
)

MAX_ITERATIONS = 100


@dataclass(frozen=True, slots=True, eq=False)
class PackedBook:
    isins: tuple[str, ...]
    settlements: tuple[date, ...]
    amounts: np.ndarray
    periods: np.ndarray
    frequency: np.ndarray
    accrued: np.ndarray
    errors: dict[int, str]

    def __len__(self) -> int:
        return len(self.isins)


@dataclass(frozen=True, slots=True, eq=False)
class BatchResult:
    isins: tuple[str, ...]
    yield_to_maturity: np.ndarray
    clean_price: np.ndarray
    dirty_price: np.ndarray
    accrued_interest: np.ndarray
    macaulay_duration: np.ndarray
    modified_duration: np.ndarray
    convexity: np.ndarray
    dv01: np.ndarray
    errors: dict[int, str]

    @property
    def ok(self) -> np.ndarray:
        mask = np.ones(len(self.isins), dtype=bool)
        mask[list(self.errors)] = False
        return mask


def pack(bonds: Sequence[Bond], settlements: date | Sequence[date]) -> PackedBook:
    n = len(bonds)
    if isinstance(settlements, date):
        settlements = [settlements] * n
    elif len(settlements) != n:
        raise ValueError(f"got {len(settlements)} settlement dates for {n} bonds")

    profiles = []
    errors: dict[int, str] = {}
    for i, (bond, settlement) in enumerate(zip(bonds, settlements, strict=True)):
        try:
            profiles.append(cashflow_profile(bond, settlement))
        except PricingError as exc:
            profiles.append(None)
            errors[i] = str(exc)

    width = max((len(p.amounts) for p in profiles if p is not None), default=1)
    amounts = np.zeros((n, width))
    periods = np.zeros((n, width))
    frequency = np.ones(n)
    accrued = np.zeros(n)
    for i, profile in enumerate(profiles):
        if profile is None:
            continue
        k = len(profile.amounts)
        amounts[i, :k] = profile.amounts
        periods[i, :k] = profile.periods
        frequency[i] = profile.frequency
        accrued[i] = profile.accrued

    for array in (amounts, periods, frequency, accrued):
        array.flags.writeable = False
    return PackedBook(
        isins=tuple(b.isin for b in bonds),
        settlements=tuple(settlements),
        amounts=amounts,
        periods=periods,
        frequency=frequency,
        accrued=accrued,
        errors=errors,
    )


def batch_price_from_yield(book: PackedBook, yields: float | Sequence[float]) -> BatchResult:
    y = np.broadcast_to(np.asarray(yields, dtype=float), (len(book),)).copy()
    errors = dict(book.errors)
    with np.errstate(invalid="ignore"):
        bad = ~np.isfinite(y) | (1.0 + y / book.frequency <= 0)
    for i in np.flatnonzero(bad):
        errors.setdefault(int(i), f"yield {y[i]} is not valid for frequency {book.frequency[i]:g}")
    return _analytics(book, y, errors)


def batch_yield_from_price(book: PackedBook, clean_prices: float | Sequence[float]) -> BatchResult:
    n = len(book)
    clean = np.broadcast_to(np.asarray(clean_prices, dtype=float), (n,))
    errors = dict(book.errors)
    target = clean + book.accrued
    tolerance = PRICE_TOLERANCE * np.maximum(1.0, np.abs(target))

    with np.errstate(invalid="ignore"):
        bad_price = ~np.isfinite(clean) | (clean <= 0)
    for i in np.flatnonzero(bad_price):
        errors.setdefault(int(i), f"clean price must be positive, got {clean[i]}")

    lo = np.full(n, YIELD_FLOOR)
    hi = np.full(n, YIELD_CAP)
    every_row = np.arange(n)
    price_at_lo, _ = _price_and_slope(book, every_row, lo)
    price_at_hi, _ = _price_and_slope(book, every_row, hi)
    with np.errstate(invalid="ignore"):
        bracketed = (price_at_hi <= target) & (target <= price_at_lo)
    for i in np.flatnonzero(~bracketed):
        errors.setdefault(
            int(i), f"implied yield outside [{YIELD_FLOOR:.0%}, {YIELD_CAP:.0%}]"
        )

    y = np.full(n, 0.05)
    active = np.ones(n, dtype=bool)
    active[list(errors)] = False
    for _ in range(MAX_ITERATIONS):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        current = y[idx]
        price, slope = _price_and_slope(book, idx, current)
        error = price - target[idx]
        done = np.abs(error) <= tolerance[idx]
        rising = error > 0
        new_lo = np.where(rising, current, lo[idx])
        new_hi = np.where(rising, hi[idx], current)
        newton = current - error / slope
        inside = (newton > new_lo) & (newton < new_hi)
        stepped = np.where(inside, newton, 0.5 * (new_lo + new_hi))
        y[idx] = np.where(done, current, stepped)
        lo[idx] = new_lo
        hi[idx] = new_hi
        active[idx] = ~done & ((new_hi - new_lo) > 1e-15)

    for i in np.flatnonzero(active):
        errors.setdefault(int(i), f"yield solver did not converge in {MAX_ITERATIONS} iterations")
    return _analytics(book, y, errors)


def _discount(base: np.ndarray, first: np.ndarray, width: int) -> np.ndarray:
    v = 1.0 / base
    ladder = np.empty((v.size, width))
    ladder[:, 0] = v**first
    ladder[:, 1:] = v[:, None]
    return np.cumprod(ladder, axis=1)


def _price_and_slope(
    book: PackedBook, idx: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if idx.size == len(book):
        amounts, periods, frequency = book.amounts, book.periods, book.frequency
    else:
        amounts, periods, frequency = book.amounts[idx], book.periods[idx], book.frequency[idx]
    base = 1.0 + y / frequency
    pv = amounts * _discount(base, periods[:, 0], periods.shape[1])
    price = pv.sum(axis=1)
    slope = -(pv * periods).sum(axis=1) / (frequency * base)
    return price, slope


def _analytics(book: PackedBook, y: np.ndarray, errors: dict[int, str]) -> BatchResult:
    y = y.copy()
    y[list(errors)] = np.nan
    f = book.frequency
    t = book.periods
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        base = 1.0 + y / f
        pv = book.amounts * _discount(base, t[:, 0], t.shape[1])
        dirty = pv.sum(axis=1)
        macaulay = (pv * t).sum(axis=1) / (f * dirty)
        modified = macaulay / base
        convexity = (pv * t * (t + 1.0)).sum(axis=1) / (f * f * base * base * dirty)
    dirty[list(errors)] = np.nan
    return BatchResult(
        isins=book.isins,
        yield_to_maturity=y,
        clean_price=dirty - book.accrued,
        dirty_price=dirty,
        accrued_interest=book.accrued.copy(),
        macaulay_duration=macaulay,
        modified_duration=modified,
        convexity=convexity,
        dv01=modified * dirty * 1e-4,
        errors=errors,
    )