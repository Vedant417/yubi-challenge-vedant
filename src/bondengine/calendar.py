from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from enum import StrEnum

SATURDAY, SUNDAY = 5, 6


class BusinessDayConvention(StrEnum):
    UNADJUSTED = "UNADJUSTED"
    FOLLOWING = "FOLLOWING"
    MODIFIED_FOLLOWING = "MODIFIED_FOLLOWING"
    PRECEDING = "PRECEDING"
    MODIFIED_PRECEDING = "MODIFIED_PRECEDING"


@dataclass(frozen=True, slots=True)
class HolidayCalendar:
    name: str
    holidays: frozenset[date] = field(default_factory=frozenset)
    weekend: frozenset[int] = frozenset({SATURDAY, SUNDAY})

    def __post_init__(self) -> None:
        if not self.weekend <= set(range(7)):
            raise ValueError(f"weekend days must be in 0..6, got {sorted(self.weekend)}")
        if len(self.weekend) == 7:
            raise ValueError("calendar must have at least one business weekday")

    @classmethod
    def from_dates(cls, name: str, holidays: Iterable[date]) -> HolidayCalendar:
        return cls(name=name, holidays=frozenset(holidays))

    def is_business_day(self, d: date) -> bool:
        return d.weekday() not in self.weekend and d not in self.holidays

    def adjust(self, d: date, convention: BusinessDayConvention) -> date:
        match convention:
            case BusinessDayConvention.UNADJUSTED:
                return d
            case BusinessDayConvention.FOLLOWING:
                return self._roll(d, 1)
            case BusinessDayConvention.PRECEDING:
                return self._roll(d, -1)
            case BusinessDayConvention.MODIFIED_FOLLOWING:
                rolled = self._roll(d, 1)
                return rolled if rolled.month == d.month else self._roll(d, -1)
            case BusinessDayConvention.MODIFIED_PRECEDING:
                rolled = self._roll(d, -1)
                return rolled if rolled.month == d.month else self._roll(d, 1)
        raise ValueError(f"unhandled business-day convention {convention}")

    def add_business_days(self, d: date, n: int) -> date:
        if n == 0:
            return self._roll(d, 1)
        step = 1 if n > 0 else -1
        remaining = abs(n)
        current = d
        while remaining:
            current += timedelta(days=step)
            if self.is_business_day(current):
                remaining -= 1
        return current

    def union(self, other: HolidayCalendar) -> HolidayCalendar:
        return HolidayCalendar(
            name=f"{self.name}+{other.name}",
            holidays=self.holidays | other.holidays,
            weekend=self.weekend | other.weekend,
        )

    def _roll(self, d: date, step: int) -> date:
        while not self.is_business_day(d):
            d += timedelta(days=step)
        return d


WEEKENDS_ONLY = HolidayCalendar(name="WEEKENDS_ONLY")