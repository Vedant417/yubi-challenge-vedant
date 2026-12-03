from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.daycount import (
    DayCount,
    day_count,
    parse_day_count,
    year_fraction,
)

REL = 1e-12
dates = st.dates(min_value=date(1990, 1, 1), max_value=date(2080, 12, 31))


class TestKnownValues:
    def test_act_360(self):
        assert year_fraction(DayCount.ACT_360, date(2024, 1, 15), date(2024, 7, 15)) == 182 / 360

    def test_act_365f_ignores_leap_day(self):
        assert year_fraction(DayCount.ACT_365F, date(2024, 1, 1), date(2025, 1, 1)) == 366 / 365

    @pytest.mark.parametrize(
        ("start", "end", "us_days", "eu_days"),
        [
            (date(2024, 1, 31), date(2024, 2, 29), 29, 29),
            (date(2024, 1, 30), date(2024, 3, 31), 60, 60),
            (date(2024, 1, 15), date(2024, 3, 31), 76, 75),
            (date(2024, 5, 31), date(2024, 8, 31), 90, 90),
        ],
    )
    def test_thirty_360_month_end_rules(self, start, end, us_days, eu_days):
        assert day_count(DayCount.THIRTY_360, start, end) == us_days
        assert day_count(DayCount.THIRTY_E_360, start, end) == eu_days

    def test_act_act_isda_spans_leap_boundary(self):
        result = year_fraction(DayCount.ACT_ACT_ISDA, date(2023, 11, 1), date(2024, 3, 1))
        assert result == pytest.approx(61 / 365 + 60 / 366, rel=REL)

    def test_act_act_isda_within_leap_year(self):
        result = year_fraction(DayCount.ACT_ACT_ISDA, date(2024, 1, 1), date(2024, 12, 31))
        assert result == 365 / 366

    def test_act_act_isda_anniversary_is_whole_years(self):
        result = year_fraction(DayCount.ACT_ACT_ISDA, date(2022, 7, 1), date(2025, 7, 1))
        assert result == pytest.approx(3.0, rel=REL)

    def test_act_act_icma_quarter_of_year(self):
        result = year_fraction(
            DayCount.ACT_ACT_ICMA,
            date(2024, 1, 15),
            date(2024, 4, 15),
            period_start=date(2024, 1, 15),
            period_end=date(2024, 7, 15),
            frequency=2,
        )
        assert result == 0.25

    def test_us_thirty_360_is_not_additive_across_the_31st(self):
        a, mid, b = date(2001, 5, 13), date(2001, 10, 31), date(2002, 5, 13)
        us, eu = DayCount.THIRTY_360, DayCount.THIRTY_E_360
        assert day_count(us, a, mid) + day_count(us, mid, b) == 361
        assert day_count(us, a, b) == 360
        assert day_count(eu, a, mid) + day_count(eu, mid, b) == day_count(eu, a, b) == 360

        a, mid, b = date(2000, 5, 29), date(2000, 5, 30), date(2000, 5, 31)
        assert day_count(us, a, mid) + day_count(us, mid, b) == day_count(us, a, b) - 1


class TestInvariants:
    @given(st.sampled_from(list(DayCount)), dates)
    def test_zero_length_is_zero(self, convention, d):
        kwargs = {"period_start": d, "period_end": d, "frequency": 2}
        assert year_fraction(convention, d, d, **kwargs) == 0.0

    @given(
        st.sampled_from(
            [DayCount.ACT_360, DayCount.ACT_365F, DayCount.ACT_ACT_ISDA, DayCount.THIRTY_E_360]
        ),
        dates,
        dates,
        dates,
    )
    def test_actual_conventions_are_additive(self, convention, a, b, c):
        a, b, c = sorted((a, b, c))
        whole = year_fraction(convention, a, c)
        parts = year_fraction(convention, a, b) + year_fraction(convention, b, c)
        assert whole == pytest.approx(parts, rel=REL, abs=1e-15)

    @given(st.integers(1990, 2079), st.integers(1, 50))
    def test_isda_calendar_years_are_integral(self, year, span):
        result = year_fraction(DayCount.ACT_ACT_ISDA, date(year, 1, 1), date(year + span, 1, 1))
        assert result == pytest.approx(span, rel=REL)

    @given(dates, dates)
    def test_eurobond_never_exceeds_us_basis(self, a, b):
        start, end = sorted((a, b))
        assert day_count(DayCount.THIRTY_E_360, start, end) <= day_count(
            DayCount.THIRTY_360, start, end
        )

    @given(st.sampled_from([1, 2, 4, 12]), dates, st.integers(28, 370))
    def test_icma_full_period_equals_one_over_frequency(self, frequency, start, length):
        end = date.fromordinal(start.toordinal() + length)
        result = year_fraction(
            DayCount.ACT_ACT_ICMA,
            start,
            end,
            period_start=start,
            period_end=end,
            frequency=frequency,
        )
        assert result == pytest.approx(1 / frequency, rel=REL)


class TestRejections:
    def test_reversed_dates(self):
        with pytest.raises(ValueError, match="precedes"):
            year_fraction(DayCount.ACT_360, date(2024, 2, 1), date(2024, 1, 1))

    def test_icma_without_period(self):
        with pytest.raises(ValueError, match="requires"):
            year_fraction(DayCount.ACT_ACT_ICMA, date(2024, 1, 1), date(2024, 2, 1))

    def test_icma_bad_frequency(self):
        with pytest.raises(ValueError, match="frequency"):
            year_fraction(
                DayCount.ACT_ACT_ICMA,
                date(2024, 1, 1),
                date(2024, 2, 1),
                period_start=date(2024, 1, 1),
                period_end=date(2024, 7, 1),
                frequency=3,
            )

    def test_unknown_label(self):
        with pytest.raises(ValueError, match="unsupported"):
            parse_day_count("ACT/366")


@pytest.mark.parametrize(
    ("label", "expected"),
    [
        ("act/360", DayCount.ACT_360),
        ("  Actual/360 ", DayCount.ACT_360),
        ("30/360 us", DayCount.THIRTY_360),
        ("Eurobond   Basis", DayCount.THIRTY_E_360),
        ("ACT/ACT", DayCount.ACT_ACT_ICMA),
    ],
)
def test_parse_aliases(label, expected):
    assert parse_day_count(label) is expected