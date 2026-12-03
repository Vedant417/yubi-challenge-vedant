from __future__ import annotations

from bisect import bisect_right
from calendar import monthrange
from dataclasses import dataclass
from datetime import date
from functools import lru_cache

from bondengine.bond import Bond, TermSheetError
from bondengine.daycount import DayCount, year_fraction


@dataclass(frozen=True, slots=True)
class CouponPeriod:
    accrual_start: date
    accrual_end: date
    payment_date: date
    coupon: float
    is_stub: bool
    grid_index: int


@dataclass(frozen=True, slots=True)
class Schedule:
    bond: Bond
    periods: tuple[CouponPeriod, ...]
    accrual_ends: tuple[date, ...]

    @property
    def maturity_payment_date(self) -> date:
        return self.periods[-1].payment_date

    def period_index(self, d: date) -> int:
        if d < self.periods[0].accrual_start:
            raise ValueError(f"{d} is before issue date {self.periods[0].accrual_start}")
        idx = bisect_right(self.accrual_ends, d)
        if idx == len(self.periods):
            raise ValueError(f"{d} is on or after maturity {self.accrual_ends[-1]}")
        return idx


def add_months(d: date, months: int, *, end_of_month: bool = False) -> date:
    year, month0 = divmod(d.year * 12 + d.month - 1 + months, 12)
    month = month0 + 1
    last_day = monthrange(year, month)[1]
    if end_of_month and d.day == monthrange(d.year, d.month)[1]:
        return date(year, month, last_day)
    return date(year, month, min(d.day, last_day))


def accrual_fraction(bond: Bond, period: CouponPeriod, start: date, end: date) -> float:
    if bond.day_count is not DayCount.ACT_ACT_ICMA:
        return year_fraction(bond.day_count, start, end)
    return notional_fraction(bond, period, start, end)


def notional_fraction(bond: Bond, period: CouponPeriod, start: date, end: date) -> float:
    total = 0.0
    k = period.grid_index
    while True:
        notional_start, notional_end = _grid(bond, k + 1), _grid(bond, k)
        lo, hi = max(start, notional_start), min(end, notional_end)
        if hi > lo:
            total += year_fraction(
                DayCount.ACT_ACT_ICMA,
                lo,
                hi,
                period_start=notional_start,
                period_end=notional_end,
                frequency=int(bond.frequency),
            )
        if notional_start <= start:
            return total
        k += 1

@lru_cache(maxsize=8192)
def build_schedule(bond: Bond) -> Schedule:
    n = _period_count(bond)
    periods: list[CouponPeriod] = []
    start = bond.issue_date
    for k in range(n - 1, -1, -1):
        end = _grid(bond, k)
        skeleton = CouponPeriod(start, end, end, 0.0, False, k)
        fraction = accrual_fraction(bond, skeleton, start, end)
        periods.append(
            CouponPeriod(
                accrual_start=start,
                accrual_end=end,
                payment_date=bond.calendar.adjust(end, bond.business_day_convention),
                coupon=100.0 * bond.coupon_rate * fraction,
                is_stub=start != _grid(bond, k + 1),
                grid_index=k,
            )
        )
        start = end
    return Schedule(
        bond=bond,
        periods=tuple(periods),
        accrual_ends=tuple(p.accrual_end for p in periods),
    )


def _grid(bond: Bond, k: int) -> date:
    return add_months(
        bond.maturity_date, -k * bond.frequency.months, end_of_month=bond.end_of_month
    )


def _period_count(bond: Bond) -> int:
    floor = bond.first_coupon_date or bond.issue_date
    k = 0
    while _grid(bond, k) > floor:
        k += 1
    if bond.first_coupon_date is None:
        return k
    if _grid(bond, k) != bond.first_coupon_date:
        raise TermSheetError(
            [f"first_coupon_date {bond.first_coupon_date} is off the coupon grid from maturity"],
            isin=bond.isin,
        )
    return k + 1