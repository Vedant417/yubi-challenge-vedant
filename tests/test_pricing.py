from datetime import date, timedelta

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.bond import Bond, Frequency
from bondengine.daycount import DayCount
from bondengine.pricing import (
    PricingError,
    cashflow_profile,
    price_from_yield,
    yield_from_price,
)
from bondengine.schedule import add_months

REL = 1e-12


def make_bond(**overrides) -> Bond:
    fields = {
        "isin": "INE001A07TS3",
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": 0.0725,
    }
    fields.update(overrides)
    return Bond(**fields)


def dirty(bond: Bond, settlement: date, ytm: float) -> float:
    return price_from_yield(bond, settlement, ytm).dirty_price


class TestClosedForms:
    def test_par_on_coupon_date(self):
        result = price_from_yield(make_bond(), date(2024, 7, 15), 0.0725)
        assert result.accrued_interest == 0.0
        assert result.clean_price == pytest.approx(100.0, rel=REL)

    def test_par_at_issue(self):
        assert price_from_yield(make_bond(), date(2024, 1, 15), 0.0725).clean_price == (
            pytest.approx(100.0, rel=REL)
        )

    def test_mid_period_clean_price_below_par(self):
        y, f, a = 0.0725, 2, 0.5
        result = price_from_yield(make_bond(), date(2024, 4, 15), y)
        expected = 100.0 * (1 + y / f) ** a - 100.0 * a * y / f
        assert result.clean_price == pytest.approx(expected, rel=REL)
        assert result.clean_price < 100.0

    def test_zero_coupon(self):
        bond = make_bond(coupon_rate=0.0)
        result = price_from_yield(bond, date(2024, 1, 15), 0.06)
        assert result.dirty_price == pytest.approx(100.0 / 1.03**10, rel=REL)
        assert result.macaulay_duration == pytest.approx(5.0, rel=REL)
        assert result.modified_duration == pytest.approx(5.0 / 1.03, rel=REL)

    def test_thirty_360_accrued(self):
        bond = make_bond(coupon_rate=0.06, day_count=DayCount.THIRTY_360)
        assert price_from_yield(bond, date(2024, 3, 15), 0.06).accrued_interest == (
            pytest.approx(1.0, rel=REL)
        )


class TestExCoupon:
    def test_inside_window_accrued_is_negative(self):
        bond = make_bond(ex_coupon_days=7)
        profile = cashflow_profile(bond, date(2024, 7, 10))
        assert profile.ex_coupon
        assert profile.accrued == pytest.approx(-7.25 * 5 / 364, rel=REL)
        assert profile.amounts[0] == pytest.approx(0.0, abs=1e-12)

    def test_window_boundary(self):
        bond = make_bond(ex_coupon_days=7)
        assert cashflow_profile(bond, date(2024, 7, 8)).ex_coupon
        assert not cashflow_profile(bond, date(2024, 7, 7)).ex_coupon

    def test_ex_price_equals_cum_price_less_coupon_value(self):
        settlement, y = date(2024, 7, 10), 0.08
        cum = make_bond()
        ex = make_bond(ex_coupon_days=7)
        profile = cashflow_profile(cum, settlement)
        coupon_pv = 3.625 * (1 + y / 2) ** -profile.periods[0]
        assert dirty(ex, settlement, y) == pytest.approx(dirty(cum, settlement, y) - coupon_pv)


class TestRiskMeasures:
    def test_convexity_matches_finite_difference(self):
        bond, settlement, y, h = make_bond(), date(2024, 4, 15), 0.07, 1e-4
        p0 = dirty(bond, settlement, y)
        numeric = (dirty(bond, settlement, y + h) + dirty(bond, settlement, y - h) - 2 * p0) / (
            h * h * p0
        )
        assert price_from_yield(bond, settlement, y).convexity == pytest.approx(numeric, rel=1e-5)

    def test_dv01_matches_one_basis_point_move(self):
        bond, settlement, y = make_bond(), date(2024, 4, 15), 0.07
        bump = dirty(bond, settlement, y - 0.00005) - dirty(bond, settlement, y + 0.00005)
        assert price_from_yield(bond, settlement, y).dv01 == pytest.approx(bump, rel=1e-6)


class TestSolverEdges:
    @pytest.mark.parametrize("clean", [20.0, 60.0, 100.0, 180.0, 250.0])
    def test_deep_discount_and_premium(self, clean):
        bond = make_bond(maturity_date=date(2054, 1, 15))
        result = yield_from_price(bond, date(2024, 4, 15), clean)
        assert result.clean_price == pytest.approx(clean, rel=1e-10)

    def test_price_implying_impossible_yield(self):
        with pytest.raises(PricingError, match="outside"):
            yield_from_price(make_bond(), date(2024, 4, 15), 1e6)

    @pytest.mark.parametrize("clean", [0.0, -5.0, float("nan"), float("inf")])
    def test_invalid_price(self, clean):
        with pytest.raises(PricingError, match="positive"):
            yield_from_price(make_bond(), date(2024, 4, 15), clean)

    def test_invalid_yield(self):
        with pytest.raises(PricingError, match="not valid"):
            price_from_yield(make_bond(), date(2024, 4, 15), -3.0)

    @pytest.mark.parametrize("settlement", [date(2023, 12, 1), date(2029, 1, 15)])
    def test_settlement_outside_life(self, settlement):
        with pytest.raises(PricingError):
            price_from_yield(make_bond(), settlement, 0.07)


class TestDeterminism:
    def test_repeated_calls_are_bit_identical(self):
        first = yield_from_price(make_bond(), date(2024, 4, 15), 98.765)
        for _ in range(5):
            assert yield_from_price(make_bond(), date(2024, 4, 15), 98.765) == first

    def test_cached_arrays_are_read_only(self):
        profile = cashflow_profile(make_bond(), date(2024, 4, 15))
        with pytest.raises(ValueError):
            profile.amounts[0] = 0.0


@st.composite
def bond_and_settlement(draw):
    issue = draw(st.dates(date(2000, 1, 1), date(2040, 12, 31)))
    maturity = add_months(issue, draw(st.integers(1, 360))) + timedelta(
        days=draw(st.integers(0, 40))
    )
    bond = Bond(
        isin="TEST",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=draw(st.floats(0.0, 0.15)),
        frequency=draw(st.sampled_from(list(Frequency))),
        day_count=draw(st.sampled_from(list(DayCount))),
        end_of_month=draw(st.booleans()),
    )
    offset = draw(st.integers(0, (maturity - issue).days - 1))
    return bond, issue + timedelta(days=offset)


yields = st.floats(-0.02, 0.30)


class TestInvariants:
    @settings(deadline=None)
    @given(bond_and_settlement(), yields)
    def test_price_yield_round_trip(self, case, y):
        bond, settlement = case
        priced = price_from_yield(bond, settlement, y)
        solved = yield_from_price(bond, settlement, priced.clean_price)
        assert solved.dirty_price == pytest.approx(priced.dirty_price, rel=1e-10)
        assert solved.yield_to_maturity == pytest.approx(y, abs=1e-7)

    @settings(deadline=None)
    @given(bond_and_settlement(), yields)
    def test_price_strictly_decreases_with_yield(self, case, y):
        bond, settlement = case
        assert dirty(bond, settlement, y) > dirty(bond, settlement, y + 0.001)

    @settings(deadline=None)
    @given(bond_and_settlement(), yields)
    def test_modified_duration_matches_slope(self, case, y):
        bond, settlement = case
        h = 1e-5
        result = price_from_yield(bond, settlement, y)
        slope = (dirty(bond, settlement, y + h) - dirty(bond, settlement, y - h)) / (2 * h)
        assert result.modified_duration == pytest.approx(
            -slope / result.dirty_price, rel=1e-5, abs=1e-8
        )

    @settings(deadline=None)
    @given(bond_and_settlement(), yields)
    def test_clean_plus_accrued_is_dirty(self, case, y):
        bond, settlement = case
        r = price_from_yield(bond, settlement, y)
        assert r.clean_price + r.accrued_interest == pytest.approx(r.dirty_price, rel=REL)
        assert r.convexity > 0
        assert 0 < r.macaulay_duration <= (bond.maturity_date - settlement).days / 365 + 0.1