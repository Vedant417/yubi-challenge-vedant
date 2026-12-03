from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import numpy as np

from bondengine.batch import batch_yield_from_price, pack
from bondengine.curve_pricing import CurveValuation, fair_value, z_spread
from bondengine.elasticity import ElasticityError, estimate_elasticity
from bondengine.io import (
    Loaded,
    Quote,
    Rejection,
    Trade,
    load_bonds,
    load_calendars,
    load_market,
    load_quotes,
    load_trades,
)
from bondengine.market import MarketDataError
from bondengine.pricing import PricingError

SIGNAL_THRESHOLD_BPS = 10.0
MIN_TRADES = 10

VALUATION_COLUMNS = (
    "isin",
    "rating",
    "settlement",
    "maturity",
    "coupon_rate",
    "quote_clean",
    "ytm",
    "accrued",
    "dirty",
    "modified_duration",
    "convexity",
    "dv01_per_100",
    "dv01_per_lot",
    "model_clean",
    "model_z_spread_bps",
    "market_z_spread_bps",
    "rich_cheap_bps",
    "signal",
    "cs01_per_100",
)
ELASTICITY_COLUMNS = (
    "isin",
    "trades",
    "elasticity",
    "std_error",
    "ci95_low",
    "ci95_high",
    "r_squared",
    "downweighted",
    "demand_change_per_bp",
)


@dataclass(frozen=True, slots=True)
class RunReport:
    as_of: date
    bonds_loaded: int
    quotes_priced: int
    fair_valued: int
    elasticities: int
    rejected: int
    signals: dict[str, int]
    stage_seconds: dict[str, float]
    output_dir: Path


def run(input_dir: Path, output_dir: Path) -> RunReport:
    clock = [time.perf_counter()]
    started = clock[0]
    timings: dict[str, float] = {}

    def lap(stage: str) -> None:
        now = time.perf_counter()
        timings[stage] = round(now - clock[0], 4)
        clock[0] = now

    holidays_file = input_dir / "holidays.csv"
    calendars = load_calendars(holidays_file) if holidays_file.exists() else {}
    bonds = load_bonds(input_dir / "bonds.csv", calendars)
    market = load_market(input_dir / "market.json")
    quotes = load_quotes(input_dir / "quotes.csv")
    trades_file = input_dir / "trades.csv"
    trades: Loaded[Trade] = load_trades(trades_file) if trades_file.exists() else Loaded((), ())
    rejected: list[Rejection] = [*bonds.rejected, *quotes.rejected, *trades.rejected]
    lap("load")

    by_isin = {b.isin: b for b in bonds.items}
    settlement = {b.isin: b.settlement_date(market.as_of) for b in bonds.items}

    quoted: list[Quote] = []
    seen: set[str] = set()
    for quote in quotes.items:
        if quote.isin not in by_isin:
            rejected.append(Rejection("quotes.csv", 0, f"{quote.isin}: no term sheet for quote"))
        elif quote.isin in seen:
            rejected.append(Rejection("quotes.csv", 0, f"{quote.isin}: duplicate quote"))
        else:
            seen.add(quote.isin)
            quoted.append(quote)

    quoted_bonds = [by_isin[q.isin] for q in quoted]
    book = pack(quoted_bonds, [settlement[b.isin] for b in quoted_bonds])
    priced = batch_yield_from_price(book, np.array([q.clean_price for q in quoted]))
    priced_ok = priced.ok
    for i, message in sorted(priced.errors.items()):
        rejected.append(Rejection("pricing", 0, f"{quoted_bonds[i].isin}: {message}"))
    lap("batch_yield")

    model: dict[str, CurveValuation] = {}
    for bond in bonds.items:
        try:
            model[bond.isin] = fair_value(bond, settlement[bond.isin], market)
        except (PricingError, MarketDataError) as exc:
            rejected.append(Rejection("fair_value", 0, f"{bond.isin}: {exc}"))
    market_z: dict[str, float] = {}
    for i, quote in enumerate(quoted):
        if not priced_ok[i]:
            continue
        try:
            market_z[quote.isin] = z_spread(
                by_isin[quote.isin], settlement[quote.isin], market.curve, quote.clean_price
            )
        except PricingError as exc:
            rejected.append(Rejection("z_spread", 0, str(exc)))
    lap("curve_valuation")

    durations = {
        quoted[i].isin: float(priced.modified_duration[i])
        for i in range(len(quoted))
        if priced_ok[i]
    }
    elasticity_rows = _elasticity_rows(trades.items, by_isin.keys(), durations, rejected)
    lap("elasticity")

    quote_index = {q.isin: i for i, q in enumerate(quoted)}
    valuation_rows = []
    signals: Counter[str] = Counter()
    for bond in bonds.items:
        m = model.get(bond.isin)
        row = {
            "isin": bond.isin,
            "rating": bond.rating or "",
            "settlement": settlement[bond.isin].isoformat(),
            "maturity": bond.maturity_date.isoformat(),
            "coupon_rate": _fmt(bond.coupon_rate, 6),
            "model_clean": _fmt(m.clean_price if m else None, 6),
            "model_z_spread_bps": _fmt(m.z_spread * 1e4 if m else None, 2),
            "cs01_per_100": _fmt(m.cs01 if m else None, 6),
        }
        i = quote_index.get(bond.isin)
        if i is not None and priced_ok[i]:
            row |= {
                "quote_clean": _fmt(quoted[i].clean_price, 4),
                "ytm": _fmt(priced.yield_to_maturity[i], 8),
                "accrued": _fmt(priced.accrued_interest[i], 6),
                "dirty": _fmt(priced.dirty_price[i], 6),
                "modified_duration": _fmt(priced.modified_duration[i], 6),
                "convexity": _fmt(priced.convexity[i], 6),
                "dv01_per_100": _fmt(priced.dv01[i], 8),
                "dv01_per_lot": _fmt(priced.dv01[i] * bond.face_value / 100.0, 4),
            }
            if m is not None and bond.isin in market_z:
                gap = (market_z[bond.isin] - m.z_spread) * 1e4
                signal = _signal(gap)
                signals[signal] += 1
                row |= {
                    "market_z_spread_bps": _fmt(market_z[bond.isin] * 1e4, 2),
                    "rich_cheap_bps": _fmt(gap, 2),
                    "signal": signal,
                }
        valuation_rows.append(row)

    output_dir.mkdir(parents=True, exist_ok=True)
    _write_csv(output_dir / "valuations.csv", VALUATION_COLUMNS, valuation_rows)
    _write_csv(output_dir / "elasticity.csv", ELASTICITY_COLUMNS, elasticity_rows)
    _write_csv(
        output_dir / "rejections.csv",
        ("source", "line", "reason"),
        [
            {"source": r.source, "line": str(r.line) if r.line else "", "reason": r.reason}
            for r in rejected
        ],
    )
    lap("write")
    timings["total"] = round(time.perf_counter() - started, 4)

    report = RunReport(
        as_of=market.as_of,
        bonds_loaded=len(bonds.items),
        quotes_priced=int(priced_ok.sum()),
        fair_valued=len(model),
        elasticities=len(elasticity_rows),
        rejected=len(rejected),
        signals=dict(sorted(signals.items())),
        stage_seconds=timings,
        output_dir=output_dir,
    )
    summary = {
        "as_of": report.as_of.isoformat(),
        "bonds_loaded": report.bonds_loaded,
        "quotes_priced": report.quotes_priced,
        "fair_valued": report.fair_valued,
        "elasticities": report.elasticities,
        "rejected": report.rejected,
        "signals": report.signals,
        "stage_seconds": report.stage_seconds,
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return report


def _elasticity_rows(
    trades: Sequence[Trade],
    known_isins,
    durations: dict[str, float],
    rejected: list[Rejection],
) -> list[dict[str, str]]:
    grouped: dict[str, list[Trade]] = defaultdict(list)
    for trade in trades:
        grouped[trade.isin].append(trade)

    rows = []
    for isin in sorted(grouped):
        history = grouped[isin]
        if isin not in known_isins:
            rejected.append(Rejection("trades.csv", 0, f"{isin}: no term sheet for trades"))
            continue
        if len(history) < MIN_TRADES:
            rejected.append(
                Rejection("trades.csv", 0, f"{isin}: {len(history)} trades, need {MIN_TRADES}")
            )
            continue
        try:
            est = estimate_elasticity([t.price for t in history], [t.quantity for t in history])
        except ElasticityError as exc:
            rejected.append(Rejection("elasticity", 0, f"{isin}: {exc}"))
            continue
        low, high = est.ci95
        duration = durations.get(isin)
        rows.append(
            {
                "isin": isin,
                "trades": str(est.observations),
                "elasticity": _fmt(est.elasticity, 4),
                "std_error": _fmt(est.std_error, 4),
                "ci95_low": _fmt(low, 4),
                "ci95_high": _fmt(high, 4),
                "r_squared": _fmt(est.r_squared, 4),
                "downweighted": str(est.downweighted),
                "demand_change_per_bp": _fmt(
                    est.demand_change_per_bp(duration) if duration is not None else None, 6
                ),
            }
        )
    return rows


def _signal(gap_bps: float) -> str:
    if gap_bps > SIGNAL_THRESHOLD_BPS:
        return "CHEAP"
    if gap_bps < -SIGNAL_THRESHOLD_BPS:
        return "RICH"
    return "FAIR"


def _fmt(value: float | None, digits: int) -> str:
    if value is None or not math.isfinite(value):
        return ""
    return f"{value:.{digits}f}"


def _write_csv(path: Path, columns: Sequence[str], rows: list[dict[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(columns), lineterminator="\n", restval="")
        writer.writeheader()
        writer.writerows(rows)