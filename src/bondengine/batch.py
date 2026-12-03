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
MIN_BLOCK_WIDTH = 4
TILE_CELLS = 1 << 17


@dataclass(frozen=True, slots=True, eq=False)
class Block:
    rows: np.ndarray
    amounts: np.ndarray
    periods: np.ndarray
    frequency: np.ndarray


@dataclass(frozen=True, slots=True, eq=False)
class PackedBook:
    isins: tuple[str, ...]
    settlements: tuple[date, ...]
    blocks: tuple[Block, ...]
    frequency: np.ndarray
    accrued: np.ndarray
    errors: dict[int, str]

    def __len__(self) -> int:
        return len(self.isins)

    @property
    def cells(self) -> int:
        return sum(b.amounts.size for b in self.blocks)

    @property
    def fill_ratio(self) -> float:
        filled = sum(int(np.count_nonzero(b.periods)) for b in self.blocks)
        return filled / self.cells if self.cells else 1.0

    @property
    def nbytes(self) -> int:
        return sum(b.amounts.nbytes + b.periods.nbytes for b in self.blocks)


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

    frequency = np.ones(n)
    accrued = np.zeros(n)
    lengths = np.zeros(n, dtype=np.int64)
    for i, profile in enumerate(profiles):
        if profile is not None:
            frequency[i] = profile.frequency
            accrued[i] = profile.accrued
            lengths[i] = len(profile.amounts)

    widths = _block_width(lengths)
    blocks = []
    for width in np.unique(widths[lengths > 0]):
        same_width = np.flatnonzero((widths == width) & (lengths > 0))
        tile = max(1, TILE_CELLS // int(width))
        for start in range(0, same_width.size, tile):
            rows = same_width[start : start + tile].copy()
            amounts = np.zeros((rows.size, int(width)))
            periods = np.zeros((rows.size, int(width)))
            for r, i in enumerate(rows):
                k = lengths[i]
                amounts[r, :k] = profiles[i].amounts
                periods[r, :k] = profiles[i].periods
            blocks.append(
                Block(
                    rows=_frozen(rows),
                    amounts=_frozen(amounts),
                    periods=_frozen(periods),
                    frequency=_frozen(frequency[rows]),
                )
            )

    return PackedBook(
        isins=tuple(b.isin for b in bonds),
        settlements=tuple(settlements),
        blocks=tuple(blocks),
        frequency=_frozen(frequency),
        accrued=_frozen(accrued),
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

    blocked = np.zeros(n, dtype=bool)
    blocked[list(errors)] = True
    y = np.full(n, np.nan)
    for block in book.blocks:
        rows = block.rows
        solved, outside, stalled = _solve_block(
            block, target[rows], tolerance[rows], ~blocked[rows]
        )
        y[rows] = solved
        for i in rows[outside]:
            errors.setdefault(int(i), f"implied yield outside [{YIELD_FLOOR:.0%}, {YIELD_CAP:.0%}]")
        for i in rows[stalled]:
            errors.setdefault(
                int(i), f"yield solver did not converge in {MAX_ITERATIONS} iterations"
            )
    return _analytics(book, y, errors)


def _solve_block(
    block: Block, target: np.ndarray, tolerance: np.ndarray, usable: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m = target.size
    lo = np.full(m, YIELD_FLOOR)
    hi = np.full(m, YIELD_CAP)
    every_row = np.arange(m)
    price_at_lo, _ = _price_and_slope(block, every_row, lo)
    price_at_hi, _ = _price_and_slope(block, every_row, hi)
    with np.errstate(invalid="ignore"):
        bracketed = (price_at_hi <= target) & (target <= price_at_lo)
    outside = usable & ~bracketed

    y = np.full(m, 0.05)
    active = usable & bracketed
    for _ in range(MAX_ITERATIONS):
        idx = np.flatnonzero(active)
        if idx.size == 0:
            break
        current = y[idx]
        price, slope = _price_and_slope(block, idx, current)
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
    return y, outside, active


def _price_and_slope(
    block: Block, idx: np.ndarray, y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    if idx.size == block.rows.size:
        amounts, periods, frequency = block.amounts, block.periods, block.frequency
    else:
        amounts, periods, frequency = block.amounts[idx], block.periods[idx], block.frequency[idx]
    base = 1.0 + y / frequency
    pv = amounts * _discount(base, periods[:, 0], periods.shape[1])
    price = pv.sum(axis=1)
    slope = -(pv * periods).sum(axis=1) / (frequency * base)
    return price, slope


def _analytics(book: PackedBook, y: np.ndarray, errors: dict[int, str]) -> BatchResult:
    n = len(book)
    y = y.copy()
    y[list(errors)] = np.nan
    dirty = np.full(n, np.nan)
    macaulay = np.full(n, np.nan)
    convexity = np.full(n, np.nan)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        for block in book.blocks:
            rows, f, t = block.rows, block.frequency, block.periods
            base = 1.0 + y[rows] / f
            pv = block.amounts * _discount(base, t[:, 0], t.shape[1])
            value = pv.sum(axis=1)
            dirty[rows] = value
            macaulay[rows] = (pv * t).sum(axis=1) / (f * value)
            convexity[rows] = (pv * t * (t + 1.0)).sum(axis=1) / (f * f * base * base * value)
        modified = macaulay / (1.0 + y / book.frequency)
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


def _discount(base: np.ndarray, first: np.ndarray, width: int) -> np.ndarray:
    v = 1.0 / base
    ladder = np.empty((v.size, width))
    ladder[:, 0] = v**first
    ladder[:, 1:] = v[:, None]
    return np.cumprod(ladder, axis=1)


def _block_width(lengths: np.ndarray) -> np.ndarray:
    exponent = np.ceil(np.log2(np.maximum(lengths, 1)))
    return np.maximum(MIN_BLOCK_WIDTH, 2 ** exponent.astype(np.int64))


def _frozen(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array