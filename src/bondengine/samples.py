from __future__ import annotations

import csv
import json
import math
from calendar import monthrange
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from bondengine.bond import Bond, Frequency
from bondengine.calendar import WEEKENDS_ONLY, BusinessDayConvention, HolidayCalendar
from bondengine.curve_pricing import dirty_from_curve, fair_value
from bondengine.daycount import DayCount
from bondengine.market import MarketSnapshot
from bondengine.schedule import add_months, build_schedule

DEFAULT_AS_OF = date(2025, 3, 10)
DEFAULT_SEED = 20250310

RATINGS = ("AAA", "AA+", "AA", "A", "BBB")
RATING_WEIGHTS = (0.30, 0.20, 0.20, 0.20, 0.10)
SPREAD_MULTIPLIER = {"AAA": 1.0, "AA+": 1.35, "AA": 1.7, "A": 2.6, "BBB": 4.2}
BASE_SPREAD_TENORS = (1.0, 3.0, 5.0, 10.0, 30.0)
BASE_SPREADS = (0.0060, 0.0075, 0.0085, 0.0095, 0.0110)
CURVE_TENORS = (0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0)
FIXED_HOLIDAYS = ((1, 26), (5, 1), (8, 15), (10, 2), (12, 25))

FREQUENCIES = (Frequency.SEMI_ANNUAL, Frequency.ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY)
FREQUENCY_WEIGHTS = (0.50, 0.30, 0.15, 0.05)
DAY_COUNTS = (DayCount.ACT_ACT_ICMA, DayCount.ACT_365F, DayCount.THIRTY_360, DayCount.ACT_360)
DAY_COUNT_WEIGHTS = (0.45, 0.25, 0.20, 0.10)
TENOR_MONTHS = (12, 24, 36, 60, 84, 120, 180, 240, 360)

BOND_COLUMNS = (
    "isin",
    "issue_date",
    "maturity_date",
    "coupon_rate",
    "frequency",
    "day_count",
    "business_day_convention",
    "calendar",
    "settlement_days",
    "face_value",
    "redemption",
    "first_coupon_date",
    "end_of_month",
    "ex_coupon_days",
    "currency",
    "rating",
)


@dataclass(frozen=True, slots=True)
class SampleSummary:
    directory: Path
    bonds: int
    invalid_bonds: int
    quotes: int
    trades: int


def generate_sample(
    directory: Path,
    *,
    bonds: int = 500,
    traded_bonds: int = 25,
    trades_per_bond: int = 80,
    seed: int = DEFAULT_SEED,
    as_of: date = DEFAULT_AS_OF,
) -> SampleSummary:
    rng = np.random.default_rng(seed)
    directory.mkdir(parents=True, exist_ok=True)

    nse = HolidayCalendar.from_dates("NSE", _holidays(as_of.year - 12, as_of.year + 35))
    market = _market(rng, as_of)
    book = [_random_bond(rng, i, as_of, nse) for i in range(bonds)]

    _write_csv(
        directory / "holidays.csv",
        ("calendar", "date"),
        [{"calendar": "NSE", "date": d.isoformat()} for d in sorted(nse.holidays)],
    )
    (directory / "market.json").write_text(
        json.dumps(_market_payload(market), indent=2) + "\n", encoding="utf-8", newline="\n"
    )

    bond_rows = [_bond_row(b) for b in book]
    invalid = _invalid_bond_rows(book[0])
    _write_csv(directory / "bonds.csv", BOND_COLUMNS, bond_rows + invalid)

    quotes = _quotes(rng, book, market, as_of)
    quote_rows = [{"isin": isin, "clean_price": f"{price:.4f}"} for isin, price in quotes]
    quote_rows += [
        {"isin": "INE99999Z07X", "clean_price": "101.2500"},
        {"isin": book[1].isin, "clean_price": "abc"},
        {"isin": book[2].isin, "clean_price": "-4.0000"},
    ]
    _write_csv(directory / "quotes.csv", ("isin", "clean_price"), quote_rows)

    trades, truth = _trades(rng, dict(quotes), traded_bonds, trades_per_bond)
    _write_csv(directory / "trades.csv", ("isin", "price", "quantity"), trades)
    _write_csv(directory / "elasticity_truth.csv", ("isin", "elasticity"), truth)

    return SampleSummary(directory, len(book), len(invalid), len(quotes), len(trades))


def _holidays(first_year: int, last_year: int) -> list[date]:
    return [
        date(year, month, day)
        for year in range(first_year, last_year + 1)
        for month, day in FIXED_HOLIDAYS
    ]


def _market(rng: np.random.Generator, as_of: date) -> MarketSnapshot:
    level = 0.072 + rng.normal(0.0, 0.002)
    slope = -0.008 + rng.normal(0.0, 0.002)
    curvature = 0.004 + rng.normal(0.0, 0.002)
    tau = 2.0
    rates = []
    for t in CURVE_TENORS:
        x = t / tau
        loading = (1.0 - math.exp(-x)) / x
        rates.append(round(level + slope * loading + curvature * (loading - math.exp(-x)), 6))
    return MarketSnapshot.from_mapping(
        {
            "as_of": as_of.isoformat(),
            "zero_curve": {"tenors": list(CURVE_TENORS), "rates": rates},
            "spreads": {
                rating: {
                    "tenors": list(BASE_SPREAD_TENORS),
                    "spreads": [round(s * SPREAD_MULTIPLIER[rating], 6) for s in BASE_SPREADS],
                }
                for rating in RATINGS
            },
        }
    )


def _market_payload(market: MarketSnapshot) -> dict:
    return {
        "as_of": market.as_of.isoformat(),
        "zero_curve": {
            "tenors": market.curve.tenors.tolist(),
            "rates": market.curve.rates.tolist(),
        },
        "spreads": {
            rating: {"tenors": curve.tenors.tolist(), "spreads": curve.spreads.tolist()}
            for rating, curve in market.spreads.items()
        },
    }


def _pick[T](rng: np.random.Generator, options: Sequence[T], weights: Sequence[float]) -> T:
    return options[int(rng.choice(len(options), p=weights))]


def _random_bond(rng: np.random.Generator, i: int, as_of: date, nse: HolidayCalendar) -> Bond:
    while True:
        issue = as_of - timedelta(days=int(rng.integers(15, 3650)))
        maturity = add_months(issue, int(rng.choice(TENOR_MONTHS)))
        if maturity > as_of + timedelta(days=30):
            break

    month_end = maturity.day == monthrange(maturity.year, maturity.month)[1]
    bond = Bond(
        isin=f"INE{i:05d}A07{'ABCDEFGHJK'[i % 10]}",
        issue_date=issue,
        maturity_date=maturity,
        coupon_rate=round(float(rng.uniform(0.06, 0.11)) * 400) / 400,
        frequency=_pick(rng, FREQUENCIES, FREQUENCY_WEIGHTS),
        day_count=_pick(rng, DAY_COUNTS, DAY_COUNT_WEIGHTS),
        business_day_convention=_pick(
            rng,
            (BusinessDayConvention.FOLLOWING, BusinessDayConvention.MODIFIED_FOLLOWING),
            (0.5, 0.5),
        ),
        calendar=nse if rng.random() < 0.7 else WEEKENDS_ONLY,
        face_value=100000.0,
        end_of_month=bool(month_end and rng.random() < 0.5),
        ex_coupon_days=int(rng.integers(7, 16)) if rng.random() < 0.15 else 0,
        rating=_pick(rng, RATINGS, RATING_WEIGHTS),
    )
    if rng.random() < 0.10:
        periods = build_schedule(bond).periods
        if len(periods) >= 3:
            bond = replace(bond, first_coupon_date=periods[1].accrual_end)
    return bond


def _bond_row(b: Bond) -> dict[str, str]:
    return {
        "isin": b.isin,
        "issue_date": b.issue_date.isoformat(),
        "maturity_date": b.maturity_date.isoformat(),
        "coupon_rate": f"{b.coupon_rate:.6f}",
        "frequency": b.frequency.name,
        "day_count": b.day_count.value,
        "business_day_convention": b.business_day_convention.value,
        "calendar": "" if b.calendar is WEEKENDS_ONLY else b.calendar.name,
        "settlement_days": str(b.settlement_days),
        "face_value": f"{b.face_value:.2f}",
        "redemption": f"{b.redemption:.4f}",
        "first_coupon_date": b.first_coupon_date.isoformat() if b.first_coupon_date else "",
        "end_of_month": "true" if b.end_of_month else "false",
        "ex_coupon_days": str(b.ex_coupon_days),
        "currency": b.currency,
        "rating": b.rating or "",
    }


def _invalid_bond_rows(template: Bond) -> list[dict[str, str]]:
    base = _bond_row(template)
    return [
        {**base, "isin": "INE90001X07A", "coupon_rate": "7.25"},
        {
            **base,
            "isin": "INE90002X07B",
            "maturity_date": (template.issue_date - timedelta(days=1)).isoformat(),
        },
        {**base, "isin": "INE90003X07C", "day_count": "ACT/366"},
        dict(base),
    ]


def _quotes(
    rng: np.random.Generator, book: list[Bond], market: MarketSnapshot, as_of: date
) -> list[tuple[str, float]]:
    quotes = []
    for bond in book:
        settlement = bond.settlement_date(as_of)
        valuation = fair_value(bond, settlement, market)
        spread = valuation.z_spread + float(rng.normal(0.0, 0.0025))
        dirty = dirty_from_curve(bond, settlement, market.curve, spread)
        quotes.append((bond.isin, round(dirty - valuation.accrued_interest, 4)))
    return quotes


def _trades(
    rng: np.random.Generator,
    quotes: dict[str, float],
    traded_bonds: int,
    trades_per_bond: int,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    isins = sorted(quotes)
    size = min(traded_bonds, len(isins))
    chosen = [isins[int(i)] for i in rng.choice(len(isins), size=size, replace=False)]
    rows, truth = [], []
    for isin in sorted(chosen):
        reference = quotes[isin]
        elasticity = -float(rng.uniform(15.0, 60.0))
        prices = reference * np.exp(rng.normal(0.0, 0.004, trades_per_bond))
        quantities = 50.0 * (prices / reference) ** elasticity * np.exp(
            rng.normal(0.0, 0.1, trades_per_bond)
        )
        for j in np.argsort(prices)[-3:]:
            quantities[j] *= 30.0
        rows += [
            {"isin": isin, "price": f"{p:.4f}", "quantity": f"{q:.2f}"}
            for p, q in zip(prices, quantities, strict=True)
        ]
        truth.append({"isin": isin, "elasticity": f"{elasticity:.6f}"})
    return rows, truth


def _write_csv(path: Path, columns: Sequence[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)