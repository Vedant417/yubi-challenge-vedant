from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from typing import Any

import numpy as np

ArrayLike = float | Sequence[float] | np.ndarray


class MarketDataError(ValueError):
    pass


def _nodes(name: str, tenors: ArrayLike, values: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    t = np.array(tenors, dtype=float, ndmin=1)
    v = np.array(values, dtype=float, ndmin=1)
    if t.ndim != 1 or t.size == 0 or t.shape != v.shape:
        raise MarketDataError(f"{name}: tenors and values must be non-empty and equal length")
    if not (np.isfinite(t).all() and np.isfinite(v).all()):
        raise MarketDataError(f"{name}: contains non-finite values")
    if t[0] <= 0 or (np.diff(t) <= 0).any():
        raise MarketDataError(f"{name}: tenors must be positive and strictly increasing")
    if (np.abs(v) >= 1).any():
        raise MarketDataError(f"{name}: rates must be decimals (0.07, not 7)")
    t.flags.writeable = False
    v.flags.writeable = False
    return t, v


@dataclass(frozen=True, slots=True, eq=False)
class ZeroCurve:
    as_of: date
    tenors: np.ndarray
    rates: np.ndarray
    _knot_t: np.ndarray = field(init=False, repr=False)
    _knot_log_df: np.ndarray = field(init=False, repr=False)
    _tail_slope: float = field(init=False, repr=False)

    def __post_init__(self) -> None:
        t, r = _nodes("zero curve", self.tenors, self.rates)
        knot_t = np.concatenate(([0.0], t))
        knot_log_df = np.concatenate(([0.0], -r * t))
        forwards = -np.diff(knot_log_df) / np.diff(knot_t)
        if (np.abs(forwards) >= 1).any():
            raise MarketDataError("zero curve: implied forward rates must stay below 100%")
        tail = (knot_log_df[-1] - knot_log_df[-2]) / (knot_t[-1] - knot_t[-2])
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "rates", r)
        object.__setattr__(self, "_knot_t", knot_t)
        object.__setattr__(self, "_knot_log_df", knot_log_df)
        object.__setattr__(self, "_tail_slope", float(tail))

    def time(self, d: date) -> float:
        return (d - self.as_of).days / 365.0

    def discount(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if (t < 0).any():
            raise MarketDataError("cannot discount to a time before the curve date")
        log_df = np.interp(t, self._knot_t, self._knot_log_df)
        beyond = t > self._knot_t[-1]
        extrapolated = self._knot_log_df[-1] + self._tail_slope * (t - self._knot_t[-1])
        return np.exp(np.where(beyond, extrapolated, log_df))

    def zero_rate(self, t: ArrayLike) -> np.ndarray:
        t = np.asarray(t, dtype=float)
        if (t <= 0).any():
            raise MarketDataError("zero rate is defined for positive times only")
        return -np.log(self.discount(t)) / t

    def forward_rate(self, t1: float, t2: float) -> float:
        if not 0 <= t1 < t2:
            raise MarketDataError("forward rate needs 0 <= t1 < t2")
        df1, df2 = self.discount([t1, t2])
        return float(np.log(df1 / df2) / (t2 - t1))


@dataclass(frozen=True, slots=True, eq=False)
class SpreadCurve:
    tenors: np.ndarray
    spreads: np.ndarray

    def __post_init__(self) -> None:
        t, s = _nodes("spread curve", self.tenors, self.spreads)
        object.__setattr__(self, "tenors", t)
        object.__setattr__(self, "spreads", s)

    def spread(self, t: ArrayLike) -> np.ndarray:
        return np.interp(np.asarray(t, dtype=float), self.tenors, self.spreads)


@dataclass(frozen=True, slots=True, eq=False)
class MarketSnapshot:
    curve: ZeroCurve
    spreads: Mapping[str, SpreadCurve]

    @property
    def as_of(self) -> date:
        return self.curve.as_of

    def spread_curve(self, rating: str | None) -> SpreadCurve:
        if rating is None:
            raise MarketDataError("bond has no rating; cannot select a credit spread curve")
        try:
            return self.spreads[rating.strip().upper()]
        except KeyError:
            raise MarketDataError(f"no spread curve for rating {rating!r}") from None

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> MarketSnapshot:
        try:
            zero = data["zero_curve"]
            curve = ZeroCurve(
                as_of=date.fromisoformat(data["as_of"]),
                tenors=zero["tenors"],
                rates=zero["rates"],
            )
            spreads = {
                rating.strip().upper(): SpreadCurve(tenors=node["tenors"], spreads=node["spreads"])
                for rating, node in data.get("spreads", {}).items()
            }
        except KeyError as exc:
            raise MarketDataError(f"market data missing field {exc.args[0]!r}") from None
        except (TypeError, ValueError) as exc:
            if isinstance(exc, MarketDataError):
                raise
            raise MarketDataError(str(exc)) from exc
        return cls(curve=curve, spreads=spreads)