from datetime import date, timedelta

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.batch import batch_price_from_yield, batch_yield_from_price, pack
from bondengine.bond import Bond, Frequency
from bondengine.daycount import DayCount
from bondengine.pricing import price_from_yield, yield_from_price
from bondengine.schedule import add_months

SETTLE = date(2025, 3, 10)


def make_bond(isin: str, months: int, **overrides) -> Bond:
    fields = {
        "isin": isin,
        "issue_date": date(2024, 1, 15),
        "maturity_date": add_months(date(2024, 1, 15), months),
        "coupon_rate": 0.07,
    }
    fields.update(overrides)
    return Bond(**fields)


MIXED_BOOK = [
    make_bond("SEMI_5Y", 60),
    make_bond("ANNUAL_30Y", 360, frequency=Frequency.ANNUAL, coupon_rate=0.081),
    make_bond("MONTHLY_3Y", 36, frequency=Frequency.MONTHLY, day_count=DayCount.ACT_365F),
    make_bond("QTR_ZERO", 120, frequency=Frequency.QUARTERLY, coupon_rate=0.0),
    make_bond("STUB_360", 84, issue_date=date(2024, 3, 1), day_count=DayCount.THIRTY_360),
    make_bond("EX_CPN", 48, ex_coupon_days=10),
]


class TestParityWithScalarEngine:
    def test_mixed_book_price_from_yield(self):
        yields = np.array([0.065, 0.082, 0.07, 0.074, 0.09, 0.068])
        result = batch_price_from_yield(pack(MIXED_BOOK, SETTLE), yields)
        assert not result.errors
        for i, (bond, y) in enumerate(zip(MIXED_BOOK, yields, strict=True)):
            scalar = price_from_yield(bond, SETTLE, float(y))
            assert result.dirty_price[i] == pytest.approx(scalar.dirty_price, rel=1e-12)
            assert result.accrued_interest[i] == scalar.accrued_interest
            assert result.modified_duration[i] == pytest.approx(scalar.modified_duration, rel=1e-12)
            assert result.convexity[i] == pytest.approx(scalar.convexity, rel=1e-12)
            assert result.dv01[i] == pytest.approx(scalar.dv01, rel=1e-12)

    def test_mixed_book_yield_from_price(self):
        prices = np.array([98.5, 104.0, 100.2, 55.0, 95.0, 101.0])
        result = batch_yield_from_price(pack(MIXED_BOOK, SETTLE), prices)
        assert not result.errors
        for i, (bond, p) in enumerate(zip(MIXED_BOOK, prices, strict=True)):
            scalar = yield_from_price(bond, SETTLE, float(p))
            assert result.yield_to_maturity[i] == pytest.approx(
                scalar.yield_to_maturity, abs=1e-12
            )
            assert result.clean_price[i] == pytest.approx(p, rel=1e-11)


class TestErrorIsolation:
    def test_bad_rows_do_not_affect_good_rows(self):
        bonds = [
            make_bond("GOOD_A", 60),
            make_bond("MATURED", 12),
            make_bond("GOOD_B", 120),
            make_bond("BAD_PRICE", 60),
            make_bond("IMPOSSIBLE", 60),
        ]
        prices = [99.0, 100.0, 97.0, -5.0, 1e6]
        result = batch_yield_from_price(pack(bonds, SETTLE), prices)

        assert set(result.errors) == {1, 3, 4}
        assert "maturity" in result.errors[1]
        assert "positive" in result.errors[3]
        assert "outside" in result.errors[4]
        assert result.ok.tolist() == [True, False, True, False, False]
        assert np.isnan(result.yield_to_maturity[[1, 3, 4]]).all()
        for i in (0, 2):
            scalar = yield_from_price(bonds[i], SETTLE, prices[i])
            assert result.yield_to_maturity[i] == pytest.approx(
                scalar.yield_to_maturity, abs=1e-12
            )

    @pytest.mark.parametrize("bad_yield", [float("nan"), float("inf"), -3.0])
    def test_invalid_yield_is_flagged(self, bad_yield):
        result = batch_price_from_yield(pack(MIXED_BOOK[:2], SETTLE), [0.07, bad_yield])
        assert set(result.errors) == {1}
        assert np.isfinite(result.dirty_price[0])
        assert np.isnan(result.dirty_price[1])


class TestShapes:
    def test_scalar_yield_broadcasts(self):
        result = batch_price_from_yield(pack(MIXED_BOOK, SETTLE), 0.07)
        assert result.dirty_price.shape == (len(MIXED_BOOK),)
        assert result.isins == tuple(b.isin for b in MIXED_BOOK)

    def test_per_bond_settlement_dates(self):
        dates = [SETTLE + timedelta(days=i) for i in range(len(MIXED_BOOK))]
        result = batch_price_from_yield(pack(MIXED_BOOK, dates), 0.07)
        for i, (bond, d) in enumerate(zip(MIXED_BOOK, dates, strict=True)):
            assert result.dirty_price[i] == pytest.approx(
                price_from_yield(bond, d, 0.07).dirty_price, rel=1e-12
            )

    def test_settlement_count_mismatch(self):
        with pytest.raises(ValueError, match="settlement"):
            pack(MIXED_BOOK, [SETTLE])

    def test_empty_book(self):
        result = batch_yield_from_price(pack([], SETTLE), [])
        assert result.yield_to_maturity.shape == (0,)
        assert not result.errors

    def test_packed_arrays_are_read_only(self):
        book = pack(MIXED_BOOK, SETTLE)
        with pytest.raises(ValueError):
            book.blocks[0].amounts[0, 0] = 0.0
        with pytest.raises(ValueError):
            book.accrued[0] = 0.0

    def test_blocks_partition_rows_and_stay_at_least_half_full(self):
        book = pack([*MIXED_BOOK, make_bond("MATURED", 12)], SETTLE)
        rows = np.sort(np.concatenate([b.rows for b in book.blocks]))
        assert rows.tolist() == list(range(len(MIXED_BOOK)))
        for block in book.blocks:
            width = block.amounts.shape[1]
            lengths = np.count_nonzero(block.periods, axis=1)
            assert (lengths <= width).all()
            if width > 4:
                assert (lengths > width // 2).all()

    def test_deterministic(self):
        book = pack(MIXED_BOOK, SETTLE)
        a = batch_yield_from_price(book, 97.0).yield_to_maturity
        b = batch_yield_from_price(book, 97.0).yield_to_maturity
        assert np.array_equal(a, b)


@st.composite
def books(draw):
    n = draw(st.integers(1, 15))
    bonds, yields = [], []
    for i in range(n):
        issue = draw(st.dates(date(2015, 1, 1), date(2025, 3, 1)))
        maturity = max(
            add_months(issue, draw(st.integers(1, 360))) + timedelta(days=draw(st.integers(0, 40))),
            SETTLE + timedelta(days=1),
        )
        bonds.append(
            Bond(
                isin=f"R{i}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=draw(st.floats(0.0, 0.15)),
                frequency=draw(st.sampled_from(list(Frequency))),
                day_count=draw(st.sampled_from(list(DayCount))),
                end_of_month=draw(st.booleans()),
            )
        )
        yields.append(draw(st.floats(-0.02, 0.3)))
    return bonds, np.array(yields)


class TestInvariants:
    @settings(deadline=None, max_examples=60)
    @given(books())
    def test_random_books_match_scalar_engine(self, case):
        bonds, yields = case
        book = pack(bonds, SETTLE)
        priced = batch_price_from_yield(book, yields)
        solved = batch_yield_from_price(book, priced.clean_price)
        assert not solved.errors
        for i, bond in enumerate(bonds):
            scalar = price_from_yield(bond, SETTLE, float(yields[i]))
            assert priced.dirty_price[i] == pytest.approx(scalar.dirty_price, rel=1e-12)
            assert solved.dirty_price[i] == pytest.approx(priced.dirty_price[i], rel=1e-10)