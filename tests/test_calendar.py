from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.calendar import (
    WEEKENDS_ONLY,
    BusinessDayConvention,
    HolidayCalendar,
)

BDC = BusinessDayConvention
SAT_31_AUG = date(2024, 8, 31)
SAT_1_JUN = date(2024, 6, 1)
INDEPENDENCE_DAY = date(2024, 8, 15)

dates = st.dates(min_value=date(2000, 1, 1), max_value=date(2050, 12, 31))
holiday_sets = st.frozensets(dates, max_size=30)
rolling = st.sampled_from([c for c in BDC if c is not BDC.UNADJUSTED])


class TestAdjustment:
    @pytest.mark.parametrize(
        ("convention", "expected"),
        [
            (BDC.UNADJUSTED, date(2024, 8, 31)),
            (BDC.FOLLOWING, date(2024, 9, 2)),
            (BDC.MODIFIED_FOLLOWING, date(2024, 8, 30)),
            (BDC.PRECEDING, date(2024, 8, 30)),
        ],
    )
    def test_month_end_saturday(self, convention, expected):
        assert WEEKENDS_ONLY.adjust(SAT_31_AUG, convention) == expected

    def test_modified_preceding_stays_in_month(self):
        assert WEEKENDS_ONLY.adjust(SAT_1_JUN, BDC.PRECEDING) == date(2024, 5, 31)
        assert WEEKENDS_ONLY.adjust(SAT_1_JUN, BDC.MODIFIED_PRECEDING) == date(2024, 6, 3)

    def test_holiday_is_skipped(self):
        cal = HolidayCalendar.from_dates("IN", [INDEPENDENCE_DAY])
        assert cal.adjust(INDEPENDENCE_DAY, BDC.FOLLOWING) == date(2024, 8, 16)
        assert cal.adjust(INDEPENDENCE_DAY, BDC.PRECEDING) == date(2024, 8, 14)

    def test_custom_weekend(self):
        friday_saturday = HolidayCalendar(name="GULF", weekend=frozenset({4, 5}))
        assert friday_saturday.adjust(SAT_31_AUG, BDC.FOLLOWING) == date(2024, 9, 1)


class TestBusinessDayArithmetic:
    def test_t_plus_one_over_weekend(self):
        assert WEEKENDS_ONLY.add_business_days(date(2024, 8, 30), 1) == date(2024, 9, 2)

    def test_t_plus_one_over_weekend_and_holiday(self):
        cal = HolidayCalendar.from_dates("X", [date(2024, 9, 2)])
        assert cal.add_business_days(date(2024, 8, 30), 1) == date(2024, 9, 3)

    def test_negative_offset(self):
        assert WEEKENDS_ONLY.add_business_days(date(2024, 9, 2), -1) == date(2024, 8, 30)

    def test_zero_offset_rolls_forward(self):
        assert WEEKENDS_ONLY.add_business_days(SAT_31_AUG, 0) == date(2024, 9, 2)


class TestInvariants:
    @given(holiday_sets, dates, rolling)
    def test_adjusted_date_is_business_day(self, holidays, d, convention):
        cal = HolidayCalendar.from_dates("H", holidays)
        assert cal.is_business_day(cal.adjust(d, convention))

    @given(holiday_sets, dates, st.sampled_from(list(BDC)))
    def test_business_days_are_fixed_points(self, holidays, d, convention):
        cal = HolidayCalendar.from_dates("H", holidays)
        if cal.is_business_day(d):
            assert cal.adjust(d, convention) == d

    @given(dates, st.sampled_from([BDC.MODIFIED_FOLLOWING, BDC.MODIFIED_PRECEDING]))
    def test_modified_conventions_never_change_month(self, d, convention):
        assert WEEKENDS_ONLY.adjust(d, convention).month == d.month

    @given(holiday_sets, dates, st.integers(1, 60))
    def test_business_day_offsets_round_trip(self, holidays, d, n):
        cal = HolidayCalendar.from_dates("H", holidays)
        start = cal.adjust(d, BDC.FOLLOWING)
        forward = cal.add_business_days(start, n)
        assert cal.is_business_day(forward)
        assert cal.add_business_days(forward, -n) == start


class TestConstruction:
    def test_union_merges_holidays_and_weekends(self):
        a = HolidayCalendar.from_dates("A", [date(2024, 1, 26)])
        b = HolidayCalendar(
            name="B",
            holidays=frozenset({date(2024, 8, 15)}),
            weekend=frozenset({4}),
        )
        joint = a.union(b)
        assert joint.name == "A+B"
        assert not joint.is_business_day(date(2024, 1, 26))
        assert not joint.is_business_day(date(2024, 8, 15))
        assert joint.weekend == frozenset({4, 5, 6})

    def test_rejects_full_week_weekend(self):
        with pytest.raises(ValueError, match="at least one"):
            HolidayCalendar(name="X", weekend=frozenset(range(7)))

    def test_rejects_invalid_weekday(self):
        with pytest.raises(ValueError, match="0..6"):
            HolidayCalendar(name="X", weekend=frozenset({7}))

    def test_calendar_is_immutable(self):
        with pytest.raises(AttributeError):
            WEEKENDS_ONLY.name = "changed"