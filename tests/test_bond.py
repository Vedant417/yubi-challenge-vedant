from datetime import date

import pytest
from hypothesis import given
from hypothesis import strategies as st

from bondengine.bond import Bond, Frequency, TermSheetError
from bondengine.calendar import BusinessDayConvention, HolidayCalendar
from bondengine.daycount import DayCount

TERM_SHEET = {
    "isin": "INE001A07TS3",
    "issue_date": "2024-01-15",
    "maturity_date": "2029-01-15",
    "coupon_rate": "0.0725",
    "frequency": "semi-annual",
    "day_count": "30/360",
    "business_day_convention": "modified_following",
    "settlement_days": 1,
    "rating": "AAA",
}


def make_bond(**overrides) -> Bond:
    fields = {
        "isin": "INE001A07TS3",
        "issue_date": date(2024, 1, 15),
        "maturity_date": date(2029, 1, 15),
        "coupon_rate": 0.0725,
    }
    fields.update(overrides)
    return Bond(**fields)


class TestFromMapping:
    def test_parses_strings_into_typed_fields(self):
        bond = Bond.from_mapping(TERM_SHEET)
        assert bond.issue_date == date(2024, 1, 15)
        assert bond.coupon_rate == 0.0725
        assert bond.frequency is Frequency.SEMI_ANNUAL
        assert bond.day_count is DayCount.THIRTY_360
        assert bond.business_day_convention is BusinessDayConvention.MODIFIED_FOLLOWING
        assert bond.rating == "AAA"

    def test_resolves_named_calendar(self):
        nse = HolidayCalendar.from_dates("NSE", [date(2024, 8, 15)])
        bond = Bond.from_mapping({**TERM_SHEET, "calendar": "NSE"}, calendars={"NSE": nse})
        assert bond.calendar is nse

    @pytest.mark.parametrize(("raw", "expected"), [("yes", True), ("false", False), (1, True)])
    def test_end_of_month_flag(self, raw, expected):
        assert Bond.from_mapping({**TERM_SHEET, "end_of_month": raw}).end_of_month is expected

    def test_missing_field_names_the_field(self):
        sheet = {k: v for k, v in TERM_SHEET.items() if k != "maturity_date"}
        with pytest.raises(TermSheetError, match="missing field 'maturity_date'"):
            Bond.from_mapping(sheet)

    @pytest.mark.parametrize(
        ("field", "value"),
        [
            ("issue_date", "15/01/2024"),
            ("day_count", "ACT/999"),
            ("frequency", "weekly"),
            ("business_day_convention", "sometimes"),
            ("calendar", "MARS"),
            ("coupon_rate", "seven"),
        ],
    )
    def test_bad_values_become_term_sheet_errors(self, field, value):
        with pytest.raises(TermSheetError) as excinfo:
            Bond.from_mapping({**TERM_SHEET, field: value})
        assert excinfo.value.isin == "INE001A07TS3"


class TestValidation:
    def test_maturity_must_follow_issue(self):
        with pytest.raises(TermSheetError, match="maturity_date"):
            make_bond(maturity_date=date(2023, 1, 1))

    def test_coupon_given_as_percent_is_rejected(self):
        with pytest.raises(TermSheetError, match="coupon_rate"):
            make_bond(coupon_rate=7.25)

    @pytest.mark.parametrize("value", [0.0, -100.0, float("nan"), float("inf")])
    def test_face_value_must_be_positive_and_finite(self, value):
        with pytest.raises(TermSheetError, match="face_value"):
            make_bond(face_value=value)

    def test_first_coupon_outside_life_is_rejected(self):
        with pytest.raises(TermSheetError, match="first_coupon_date"):
            make_bond(first_coupon_date=date(2023, 6, 1))

    def test_ex_coupon_window_bounded_by_period(self):
        with pytest.raises(TermSheetError, match="ex_coupon_days"):
            make_bond(ex_coupon_days=200)

    def test_raw_int_frequency_is_rejected(self):
        with pytest.raises(TermSheetError, match="frequency"):
            make_bond(frequency=2)

    def test_all_problems_reported_together(self):
        with pytest.raises(TermSheetError) as excinfo:
            make_bond(coupon_rate=7.25, face_value=-1.0, settlement_days=-2)
        assert len(excinfo.value.problems) == 3


class TestBehaviour:
    def test_regular_coupon_per_hundred(self):
        assert make_bond().regular_coupon == pytest.approx(3.625)

    def test_zero_coupon(self):
        bond = make_bond(coupon_rate=0.0)
        assert bond.is_zero_coupon
        assert bond.regular_coupon == 0.0

    def test_settlement_rolls_over_weekend(self):
        assert make_bond().settlement_date(date(2024, 8, 30)) == date(2024, 9, 2)

    def test_bond_is_immutable(self):
        with pytest.raises(AttributeError):
            make_bond().coupon_rate = 0.08

    @given(st.floats(0.0, 0.99), st.sampled_from(list(Frequency)))
    def test_coupons_sum_to_annual_rate(self, rate, frequency):
        bond = make_bond(coupon_rate=rate, frequency=frequency)
        assert bond.regular_coupon * frequency == pytest.approx(100.0 * rate, rel=1e-12, abs=1e-12)

    @given(st.floats(1.0, 1e6))
    def test_any_rate_of_one_or_more_is_rejected(self, rate):
        with pytest.raises(TermSheetError):
            make_bond(coupon_rate=rate)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("semi-annual", Frequency.SEMI_ANNUAL),
        ("Semiannual", Frequency.SEMI_ANNUAL),
        ("quarterly", Frequency.QUARTERLY),
        ("annually", Frequency.ANNUAL),
        (12, Frequency.MONTHLY),
    ],
)
def test_frequency_parse(raw, expected):
    assert Frequency.parse(raw) is expected
    assert expected.months * expected == 12


@pytest.mark.parametrize("raw", ["weekly", 3])
def test_frequency_parse_rejects_unknown(raw):
    with pytest.raises(ValueError):
        Frequency.parse(raw)