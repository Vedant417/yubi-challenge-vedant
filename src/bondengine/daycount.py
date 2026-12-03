from __future__ import annotations

from calendar import isleap
from datetime import date
from enum import StrEnum


class DayCount(StrEnum):
    ACT_360 = "ACT/360"
    ACT_365F = "ACT/365F"
    THIRTY_360 = "30/360"
    THIRTY_E_360 = "30E/360"
    ACT_ACT_ISDA = "ACT/ACT ISDA"
    ACT_ACT_ICMA = "ACT/ACT ICMA"


_ALIASES: dict[str, DayCount] = {
    "ACT/360": DayCount.ACT_360,
    "A/360": DayCount.ACT_360,
    "ACTUAL/360": DayCount.ACT_360,
    "ACT/365F": DayCount.ACT_365F,
    "ACT/365 FIXED": DayCount.ACT_365F,
    "A/365F": DayCount.ACT_365F,
    "30/360": DayCount.THIRTY_360,
    "30/360 US": DayCount.THIRTY_360,
    "BOND BASIS": DayCount.THIRTY_360,
    "30E/360": DayCount.THIRTY_E_360,
    "EUROBOND BASIS": DayCount.THIRTY_E_360,
    "ACT/ACT ISDA": DayCount.ACT_ACT_ISDA,
    "ACT/ACT": DayCount.ACT_ACT_ICMA,
    "ACT/ACT ICMA": DayCount.ACT_ACT_ICMA,
    "ACT/ACT ISMA": DayCount.ACT_ACT_ICMA,
}

_VALID_FREQUENCIES = frozenset({1, 2, 4, 12})


def parse_day_count(label: str) -> DayCount:
    key = " ".join(label.upper().split())
    try:
        return _ALIASES[key]
    except KeyError:
        raise ValueError(f"unsupported day-count convention: {label!r}") from None


def day_count(convention: DayCount, start: date, end: date) -> int:
    """Number of accrual days between two dates under the given convention."""
    if convention is DayCount.THIRTY_360:
        return _thirty_360(start, end, european=False)
    if convention is DayCount.THIRTY_E_360:
        return _thirty_360(start, end, european=True)
    return (end - start).days


def year_fraction(
    convention: DayCount,
    start: date,
    end: date,
    *,
    period_start: date | None = None,
    period_end: date | None = None,
    frequency: int | None = None,
) -> float:
    if end < start:
        raise ValueError(f"end {end} precedes start {start}")
    if start == end:
        return 0.0

    match convention:
        case DayCount.ACT_360:
            return (end - start).days / 360
        case DayCount.ACT_365F:
            return (end - start).days / 365
        case DayCount.THIRTY_360 | DayCount.THIRTY_E_360:
            return day_count(convention, start, end) / 360
        case DayCount.ACT_ACT_ISDA:
            return _act_act_isda(start, end)
        case DayCount.ACT_ACT_ICMA:
            return _act_act_icma(start, end, period_start, period_end, frequency)

    raise ValueError(f"unhandled convention {convention}")


def _thirty_360(start: date, end: date, *, european: bool) -> int:
    d1, d2 = start.day, end.day
    if european:
        d1, d2 = min(d1, 30), min(d2, 30)
    else:
        if d1 == 31:
            d1 = 30
        if d2 == 31 and d1 == 30:
            d2 = 30
    return 360 * (end.year - start.year) + 30 * (end.month - start.month) + (d2 - d1)


def _days_in_year(year: int) -> int:
    return 366 if isleap(year) else 365


def _act_act_isda(start: date, end: date) -> float:
    if start.year == end.year:
        return (end - start).days / _days_in_year(start.year)
    head = (date(start.year + 1, 1, 1) - start).days / _days_in_year(start.year)
    tail = (end - date(end.year, 1, 1)).days / _days_in_year(end.year)
    return head + tail + (end.year - start.year - 1)


def _act_act_icma(
    start: date,
    end: date,
    period_start: date | None,
    period_end: date | None,
    frequency: int | None,
) -> float:
    if period_start is None or period_end is None or frequency is None:
        raise ValueError("ACT/ACT ICMA requires period_start, period_end and frequency")
    if frequency not in _VALID_FREQUENCIES:
        raise ValueError(f"unsupported coupon frequency: {frequency}")
    period_days = (period_end - period_start).days
    if period_days <= 0:
        raise ValueError("coupon period must have positive length")
    return (end - start).days / (frequency * period_days)