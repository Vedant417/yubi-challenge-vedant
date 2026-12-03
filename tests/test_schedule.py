from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.bond import Bond, Frequency, TermSheetError
from bondengine.daycount import DayCount
from bondengine.schedule import accrual_fraction, add_months, build_schedule

REL = 1e-12


def make_bond(**overrides) -> Bond:
    fields = {
        "isin": "INE001A07TS3",
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2026, 1, 15),
        "coupon_rate": 0.0725,
    }
    fields.update(overrides)
    return Bond(**fields)


class TestAddMonths:
    @pytest.mark.parametrize(
        ("start", "months", "eom", "expected"),
        [
            (date(2024, 1, 31), 1, False, date(2024, 2, 29)),
            (date(2024, 2, 29), 1, True, date(2024, 3, 31)),
            (date(2024, 2, 29), 1, False, date(2024, 3, 29)),
            (date(2024, 1, 30), 1, True, date(2024, 2, 29)),
            (date(2024, 1, 15), -1, False, date(2023, 12, 15)),
            (date(2024, 3, 31), -13, False, date(2023, 2, 28)),
        ],
    )
    def test_month_arithmetic(self, start, months, eom, expected):
        assert add_months(start, months, end_of_month=eom) == expected


class TestRegularSchedule:
    def test_semi_annual_dates_and_coupons(self):
        schedule = build_schedule(make_bond())
        assert schedule.accrual_ends == (
            date(2024, 7, 15),
            date(2025, 1, 15),
            date(2025, 7, 15),
            date(2026, 1, 15),
        )
        for period in schedule.periods:
            assert not period.is_stub
            assert period.coupon == pytest.approx(3.625, rel=REL)

    def test_weekend_moves_payment_not_accrual(self):
        bond = make_bond(issue_date=date(2023, 12, 15), maturity_date=date(2026, 6, 15))
        june = build_schedule(bond).periods[0]
        assert june.accrual_end == date(2024, 6, 15)
        assert june.payment_date == date(2024, 6, 17)
        assert june.coupon == pytest.approx(3.625, rel=REL)

    def test_act_360_coupons_follow_actual_days(self):
        bond = make_bond(
            maturity_date=date(2025, 1, 15), coupon_rate=0.06, day_count=DayCount.ACT_360
        )
        first, second = build_schedule(bond).periods
        assert first.coupon == pytest.approx(6.0 * 182 / 360, rel=REL)
        assert second.coupon == pytest.approx(6.0 * 184 / 360, rel=REL)

    def test_zero_coupon_has_no_coupon_cash(self):
        schedule = build_schedule(make_bond(coupon_rate=0.0))
        assert all(p.coupon == 0.0 for p in schedule.periods)


class TestStubs:
    def test_short_front_stub(self):
        bond = make_bond(issue_date=date(2024, 3, 1), coupon_rate=0.08)
        stub, *rest = build_schedule(bond).periods
        assert stub.is_stub
        assert stub.accrual_start == date(2024, 3, 1)
        assert stub.accrual_end == date(2024, 7, 15)
        assert stub.coupon == pytest.approx(8.0 * 136 / 364, rel=REL)
        assert not any(p.is_stub for p in rest)

    def test_long_front_stub(self):
        bond = make_bond(
            issue_date=date(2024, 3, 1),
            first_coupon_date=date(2025, 1, 15),
            coupon_rate=0.08,
        )
        schedule = build_schedule(bond)
        assert len(schedule.periods) == 3
        stub = schedule.periods[0]
        assert stub.is_stub
        assert stub.accrual_end == date(2025, 1, 15)
        assert stub.coupon == pytest.approx(8.0 * (0.5 + 136 / 364), rel=REL)

    def test_first_coupon_off_grid_is_rejected(self):
        bond = make_bond(issue_date=date(2024, 3, 1), first_coupon_date=date(2025, 1, 10))
        with pytest.raises(TermSheetError, match="off the coupon grid"):
            build_schedule(bond)


class TestEndOfMonth:
    def test_eom_pins_to_last_day(self):
        bond = make_bond(
            issue_date=date(2024, 6, 30), maturity_date=date(2026, 6, 30), end_of_month=True
        )
        assert build_schedule(bond).accrual_ends == (
            date(2024, 12, 31),
            date(2025, 6, 30),
            date(2025, 12, 31),
            date(2026, 6, 30),
        )

    def test_without_eom_day_is_kept(self):
        bond = make_bond(issue_date=date(2024, 6, 30), maturity_date=date(2026, 6, 30))
        ends = build_schedule(bond).accrual_ends
        assert date(2024, 12, 30) in ends
        assert date(2025, 12, 30) in ends

    def test_no_day_drift_after_short_month(self):
        bond = make_bond(
            issue_date=date(2024, 8, 31),
            maturity_date=date(2026, 8, 31),
            frequency=Frequency.QUARTERLY,
        )
        ends = build_schedule(bond).accrual_ends
        assert date(2025, 2, 28) in ends
        assert date(2025, 8, 31) in ends


class TestPeriodLookup:
    def test_coupon_date_starts_new_period(self):
        schedule = build_schedule(make_bond())
        assert schedule.period_index(date(2024, 7, 14)) == 0
        assert schedule.period_index(date(2024, 7, 15)) == 1

    def test_before_issue_raises(self):
        with pytest.raises(ValueError, match="before issue"):
            build_schedule(make_bond()).period_index(date(2023, 12, 31))

    def test_at_maturity_raises(self):
        with pytest.raises(ValueError, match="maturity"):
            build_schedule(make_bond()).period_index(date(2026, 1, 15))

    def test_schedule_is_cached(self):
        bond = make_bond()
        assert build_schedule(bond) is build_schedule(bond)


@st.composite
def random_bonds(draw):
    issue = draw(st.dates(date(2000, 1, 1), date(2040, 12, 31)))
    maturity = add_months(issue, draw(st.integers(1, 240))) + timedelta(
        days=draw(st.integers(0, 40))
    )
    return Bond(
        isin="TEST",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(st.floats(0.0, 0.2)),
        frequency=draw(st.sampled_from(list(Frequency))),
        day_count=draw(st.sampled_from(list(DayCount))),
        end_of_month=draw(st.booleans()),
    )


class TestInvariants:
    @settings(deadline=None)
    @given(random_bonds())
    def test_periods_tile_the_bond_life(self, bond):
        periods = build_schedule(bond).periods
        assert periods[0].accrual_start == bond.issue_date
        assert periods[-1].accrual_end == bond.maturity_date
        for earlier, later in zip(periods, periods[1:], strict=False):
            assert earlier.accrual_end == later.accrual_start
            assert earlier.accrual_end < later.accrual_end

    @settings(deadline=None)
    @given(random_bonds())
    def test_only_the_first_period_can_be_a_stub(self, bond):
        periods = build_schedule(bond).periods
        assert not any(p.is_stub for p in periods[1:])

    @settings(deadline=None)
    @given(random_bonds())
    def test_payment_dates_are_business_days(self, bond):
        for period in build_schedule(bond).periods:
            assert bond.calendar.is_business_day(period.payment_date)

    @settings(deadline=None)
    @given(random_bonds())
    def test_regular_icma_coupons_are_exact(self, bond):
        if bond.day_count is not DayCount.ACT_ACT_ICMA:
            return
        for period in build_schedule(bond).periods:
            if not period.is_stub:
                assert period.coupon == pytest.approx(bond.regular_coupon, rel=REL, abs=1e-12)

    @settings(deadline=None)
    @given(random_bonds(), st.floats(0.0, 1.0))
    def test_accrual_is_additive_inside_every_period(self, bond, split):
        slack = 1 / 360 if bond.day_count is DayCount.THIRTY_360 else 0.0
        for period in build_schedule(bond).periods:
            span = (period.accrual_end - period.accrual_start).days
            mid = period.accrual_start + timedelta(days=int(span * split))
            whole = accrual_fraction(bond, period, period.accrual_start, period.accrual_end)
            left = accrual_fraction(bond, period, period.accrual_start, mid)
            right = accrual_fraction(bond, period, mid, period.accrual_end)
            excess = left + right - whole
            assert -1e-12 <= excess <= slack + 1e-12
            assert 0.0 <= left <= whole + slack