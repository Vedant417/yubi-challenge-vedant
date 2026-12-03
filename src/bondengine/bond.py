from __future__ import annotations

import math
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from enum import IntEnum
from typing import Any

from bondengine.calendar import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCount, parse_day_count


class TermSheetError(ValueError):
    def __init__(self, problems: list[str], isin: str | None = None) -> None:
        self.problems = problems
        self.isin = isin
        super().__init__(f"{isin or '<unknown>'}: " + "; ".join(problems))


class Frequency(IntEnum):
    ANNUAL = 1
    SEMI_ANNUAL = 2
    QUARTERLY = 4
    MONTHLY = 12

    @property
    def months(self) -> int:
        return 12 // self.value

    @classmethod
    def parse(cls, value: str | int) -> Frequency:
        if isinstance(value, int):
            return cls(value)
        key = value.strip().upper().replace("-", "_").replace(" ", "_")
        key = {"SEMIANNUAL": "SEMI_ANNUAL", "ANNUALLY": "ANNUAL"}.get(key, key)
        try:
            return cls[key]
        except KeyError:
            raise ValueError(f"unsupported coupon frequency: {value!r}") from None


@dataclass(frozen=True, slots=True, kw_only=True)
class Bond:
    isin: str
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: Frequency = Frequency.SEMI_ANNUAL
    day_count: DayCount = DayCount.ACT_ACT_ICMA
    business_day_convention: BusinessDayConvention = BusinessDayConvention.FOLLOWING
    calendar: HolidayCalendar = WEEKENDS_ONLY
    settlement_days: int = 1
    face_value: float = 100.0
    redemption: float = 100.0
    first_coupon_date: date | None = None
    end_of_month: bool = False
    ex_coupon_days: int = 0
    currency: str = "INR"
    rating: str | None = None

    def __post_init__(self) -> None:
        problems = list(self._problems())
        if problems:
            raise TermSheetError(problems, isin=self.isin)

    @property
    def is_zero_coupon(self) -> bool:
        return self.coupon_rate == 0.0

    @property
    def regular_coupon(self) -> float:
        return 100.0 * self.coupon_rate / self.frequency

    def settlement_date(self, trade_date: date) -> date:
        return self.calendar.add_business_days(trade_date, self.settlement_days)

    @classmethod
    def from_mapping(
        cls,
        data: Mapping[str, Any],
        calendars: Mapping[str, HolidayCalendar] | None = None,
    ) -> Bond:
        isin = data.get("isin")
        try:
            return cls(
                isin=str(data["isin"]),
                issue_date=_to_date(data["issue_date"]),
                maturity_date=_to_date(data["maturity_date"]),
                coupon_rate=float(data["coupon_rate"]),
                frequency=Frequency.parse(data.get("frequency", "SEMI_ANNUAL")),
                day_count=parse_day_count(data.get("day_count", "ACT/ACT ICMA")),
                business_day_convention=BusinessDayConvention(
                    str(data.get("business_day_convention", "FOLLOWING")).upper()
                ),
                calendar=_resolve_calendar(data.get("calendar"), calendars or {}),
                settlement_days=int(data.get("settlement_days", 1)),
                face_value=float(data.get("face_value", 100.0)),
                redemption=float(data.get("redemption", 100.0)),
                first_coupon_date=_to_optional_date(data.get("first_coupon_date")),
                end_of_month=_to_bool(data.get("end_of_month", False)),
                ex_coupon_days=int(data.get("ex_coupon_days", 0)),
                currency=str(data.get("currency", "INR")),
                rating=data.get("rating"),
            )
        except TermSheetError:
            raise
        except KeyError as exc:
            raise TermSheetError([f"missing field {exc.args[0]!r}"], isin=isin) from None
        except (TypeError, ValueError) as exc:
            raise TermSheetError([str(exc)], isin=isin) from exc

    def _problems(self) -> Iterator[str]:
        if not self.isin.strip():
            yield "isin must not be empty"
        if self.maturity_date <= self.issue_date:
            yield "maturity_date must be after issue_date"
        if not (math.isfinite(self.coupon_rate) and 0.0 <= self.coupon_rate < 1.0):
            yield f"coupon_rate must be a decimal in [0, 1), got {self.coupon_rate}"
        if not isinstance(self.frequency, Frequency):
            yield f"frequency must be a Frequency, got {self.frequency!r}"
        elif not 0 <= self.ex_coupon_days < 28 * self.frequency.months:
            yield f"ex_coupon_days out of range for {self.frequency.name}: {self.ex_coupon_days}"
        if not isinstance(self.day_count, DayCount):
            yield f"day_count must be a DayCount, got {self.day_count!r}"
        for name in ("face_value", "redemption"):
            value = getattr(self, name)
            if not (math.isfinite(value) and value > 0):
                yield f"{name} must be positive, got {value}"
        if self.settlement_days < 0:
            yield f"settlement_days must be non-negative, got {self.settlement_days}"
        fcd = self.first_coupon_date
        if fcd is not None and not self.issue_date < fcd <= self.maturity_date:
            yield "first_coupon_date must fall after issue_date and on or before maturity_date"


def _to_date(value: date | str) -> date:
    return value if isinstance(value, date) else date.fromisoformat(value)


def _to_optional_date(value: date | str | None) -> date | None:
    return None if value in (None, "") else _to_date(value)


def _to_bool(value: bool | str | int) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"true", "1", "yes", "y"}
    return bool(value)


def _resolve_calendar(
    name: str | None, calendars: Mapping[str, HolidayCalendar]
) -> HolidayCalendar:
    if name in (None, "", WEEKENDS_ONLY.name):
        return WEEKENDS_ONLY
    try:
        return calendars[name]
    except KeyError:
        raise ValueError(f"unknown calendar {name!r}") from None