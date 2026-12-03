import math
from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.bond import Bond
from bondengine.curve_pricing import dirty_from_curve, fair_value, z_spread
from bondengine.market import MarketDataError, MarketSnapshot, SpreadCurve, ZeroCurve
from bondengine.pricing import PricingError

AS_OF = date(2024, 4, 15)
TENORS = [0.25, 1, 2, 5, 10]
RATES = [0.068, 0.070, 0.071, 0.072, 0.073]
SNAPSHOT = {
    "as_of": "2024-04-15",
    "zero_curve": {"tenors": TENORS, "rates": RATES},
    "spreads": {"aaa": {"tenors": [1, 10], "spreads": [0.008, 0.008]}},
}


def curve(**overrides) -> ZeroCurve:
    fields = {"as_of": AS_OF, "tenors": TENORS, "rates": RATES}
    fields.update(overrides)
    return ZeroCurve(**fields)


def make_bond(**overrides) -> Bond:
    fields = {
        "isin": "INE001A07TS3",
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": 0.0725,
        "rating": "AAA",
    }
    fields.update(overrides)
    return Bond(**fields)


class TestZeroCurve:
    def test_reproduces_input_nodes(self):
        assert curve().zero_rate(TENORS) == pytest.approx(RATES, rel=1e-12)

    def test_discount_at_zero_is_one(self):
        assert float(curve().discount(0.0)) == 1.0

    def test_log_linear_between_nodes(self):
        expected = math.exp(-(0.142 + (0.360 - 0.142) / 3))
        assert float(curve().discount(3.0)) == pytest.approx(expected, rel=1e-12)

    def test_flat_forward_extrapolation(self):
        c = curve()
        assert c.forward_rate(5, 10) == pytest.approx(0.074, rel=1e-12)
        assert c.forward_rate(10, 30) == pytest.approx(0.074, rel=1e-12)

    def test_single_node_curve_is_flat(self):
        flat = curve(tenors=[1.0], rates=[0.065])
        assert flat.zero_rate([0.1, 1.0, 30.0]) == pytest.approx([0.065] * 3, rel=1e-12)

    def test_nodes_are_read_only(self):
        with pytest.raises(ValueError):
            curve().rates[0] = 0.5

    @pytest.mark.parametrize(
        ("tenors", "rates", "message"),
        [
            ([1, 0.5], [0.07, 0.07], "increasing"),
            ([0, 1], [0.07, 0.07], "positive"),
            ([1, 2], [7.0, 7.1], "decimals"),
            ([1, 2], [0.07, float("nan")], "non-finite"),
            ([1, 2], [0.07], "equal length"),
            ([], [], "non-empty"),
        ],
    )
    def test_rejects_bad_nodes(self, tenors, rates, message):
        with pytest.raises(MarketDataError, match=message):
            curve(tenors=tenors, rates=rates)

    def test_rejects_bad_queries(self):
        c = curve()
        with pytest.raises(MarketDataError):
            c.discount(-0.1)
        with pytest.raises(MarketDataError):
            c.zero_rate(0.0)
        with pytest.raises(MarketDataError):
            c.forward_rate(2, 1)

    @given(
        st.lists(st.floats(0.01, 40), min_size=1, max_size=12, unique=True),
        st.data(),
    )
    def test_random_curves_reproduce_nodes_or_are_rejected(self, raw_tenors, data):
        tenors = sorted(raw_tenors)
        if np.diff(tenors).size and np.diff(tenors).min() < 1e-6:
            return
        rates = data.draw(
            st.lists(st.floats(-0.02, 0.2), min_size=len(tenors), max_size=len(tenors))
        )
        try:
            c = curve(tenors=tenors, rates=rates)
        except MarketDataError as exc:
            assert "forward" in str(exc)
            return
        assert c.zero_rate(tenors) == pytest.approx(rates, rel=1e-9, abs=1e-12)
        assert (c.discount(np.linspace(0, 60, 121)) > 0).all()

    def test_rejects_absurd_implied_forward(self):
        with pytest.raises(MarketDataError, match="forward"):
            curve(tenors=[1.0, 1.0078125], rates=[0.0, 0.125])


class TestSnapshot:
    def test_rating_lookup_is_case_insensitive(self):
        snapshot = MarketSnapshot.from_mapping(SNAPSHOT)
        assert snapshot.as_of == AS_OF
        assert float(snapshot.spread_curve(" Aaa ").spread(3.0)) == pytest.approx(0.008)

    def test_spread_curve_extrapolates_flat(self):
        sc = SpreadCurve(tenors=[1, 5], spreads=[0.01, 0.02])
        assert sc.spread([0.1, 3, 30]) == pytest.approx([0.01, 0.015, 0.02])

    def test_missing_field(self):
        with pytest.raises(MarketDataError, match="zero_curve"):
            MarketSnapshot.from_mapping({"as_of": "2024-04-15"})

    def test_bad_date(self):
        with pytest.raises(MarketDataError):
            MarketSnapshot.from_mapping({**SNAPSHOT, "as_of": "15-04-2024"})

    @pytest.mark.parametrize(("rating", "message"), [(None, "no rating"), ("BB", "BB")])
    def test_unknown_or_missing_rating(self, rating, message):
        with pytest.raises(MarketDataError, match=message):
            MarketSnapshot.from_mapping(SNAPSHOT).spread_curve(rating)


class TestCurvePricing:
    def test_zero_coupon_on_flat_curve(self):
        bond = make_bond(coupon_rate=0.0)
        flat = curve(tenors=[1.0], rates=[0.07])
        tau = (bond.maturity_date - AS_OF).days / 365
        expected = 100.0 * math.exp(-(0.07 + 0.01) * tau)
        assert dirty_from_curve(bond, AS_OF, flat, 0.01) == pytest.approx(expected, rel=1e-12)

    def test_stale_curve_uses_forward_discounting(self):
        bond = make_bond(coupon_rate=0.0)
        flat = curve(as_of=AS_OF - timedelta(days=3), tenors=[1.0], rates=[0.07])
        tau = (bond.maturity_date - AS_OF).days / 365
        assert dirty_from_curve(bond, AS_OF, flat) == pytest.approx(
            100.0 * math.exp(-0.07 * tau), rel=1e-12
        )

    def test_settlement_before_curve_date(self):
        with pytest.raises(MarketDataError, match="precedes"):
            dirty_from_curve(make_bond(), AS_OF - timedelta(days=1), curve())

    def test_fair_value_recovers_flat_spread(self):
        snapshot = MarketSnapshot.from_mapping(SNAPSHOT)
        valuation = fair_value(make_bond(), date(2024, 4, 16), snapshot)
        assert valuation.z_spread == pytest.approx(0.008, rel=1e-9)
        assert valuation.clean_price + valuation.accrued_interest == pytest.approx(
            valuation.dirty_price, rel=1e-12
        )

    def test_cs01_matches_one_basis_point_move(self):
        bond, settlement, c = make_bond(), date(2024, 4, 16), curve()
        snapshot = MarketSnapshot.from_mapping(SNAPSHOT)
        valuation = fair_value(bond, settlement, snapshot)
        s = valuation.z_spread
        bump = dirty_from_curve(bond, settlement, c, s - 0.00005) - dirty_from_curve(
            bond, settlement, c, s + 0.00005
        )
        assert valuation.cs01 == pytest.approx(bump, rel=1e-6)

    def test_unrated_bond_cannot_be_fair_valued(self):
        snapshot = MarketSnapshot.from_mapping(SNAPSHOT)
        with pytest.raises(MarketDataError, match="no rating"):
            fair_value(make_bond(rating=None), date(2024, 4, 16), snapshot)

    def test_impossible_spread(self):
        with pytest.raises(PricingError, match="z-spread"):
            z_spread(make_bond(), date(2024, 4, 16), curve(), 1000.0)

    @pytest.mark.parametrize("clean", [0.0, -1.0, float("nan")])
    def test_invalid_price(self, clean):
        with pytest.raises(PricingError, match="positive"):
            z_spread(make_bond(), date(2024, 4, 16), curve(), clean)

    @settings(deadline=None)
    @given(st.floats(-0.02, 0.25), st.integers(0, 1700))
    def test_z_spread_round_trip(self, spread, offset):
        bond, c = make_bond(), curve()
        settlement = AS_OF + timedelta(days=offset)
        snapshot = MarketSnapshot.from_mapping(SNAPSHOT)
        accrued = fair_value(bond, settlement, snapshot).accrued_interest
        clean = dirty_from_curve(bond, settlement, c, spread) - accrued
        assert z_spread(bond, settlement, c, clean) == pytest.approx(spread, abs=1e-9)

    @settings(deadline=None)
    @given(st.floats(-0.02, 0.25), st.integers(0, 1700))
    def test_price_falls_as_spread_widens(self, spread, offset):
        bond, c = make_bond(), curve()
        settlement = AS_OF + timedelta(days=offset)
        assert dirty_from_curve(bond, settlement, c, spread) > dirty_from_curve(
            bond, settlement, c, spread + 0.0005
        )