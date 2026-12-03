from __future__ import annotations

import csv
import json
import tempfile
from dataclasses import asdict
from datetime import date
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, model_validator

from bondengine import __version__
from bondengine.bond import Bond, TermSheetError
from bondengine.curve_pricing import fair_value
from bondengine.io import load_calendars, load_market
from bondengine.market import MarketDataError
from bondengine.pipeline import run
from bondengine.pricing import PricingError, price_from_yield, yield_from_price
from bondengine.schedule import build_schedule


class PriceRequest(BaseModel):
    isin: str = "CUSTOM"
    issue_date: date
    maturity_date: date
    coupon_rate: float
    frequency: str = "SEMI_ANNUAL"
    day_count: str = "ACT/ACT ICMA"
    business_day_convention: str = "FOLLOWING"
    calendar: str | None = None
    first_coupon_date: date | None = None
    end_of_month: bool = False
    ex_coupon_days: int = 0
    rating: str | None = None
    settlement: date | None = None
    ytm: float | None = None
    clean_price: float | None = None

    @model_validator(mode="after")
    def exactly_one_input(self) -> PriceRequest:
        if (self.ytm is None) == (self.clean_price is None):
            raise ValueError("provide exactly one of ytm or clean_price")
        return self


def create_app(data_dir: Path, output_dir: Path | None = None) -> FastAPI:
    holidays = data_dir / "holidays.csv"
    calendars = load_calendars(holidays) if holidays.exists() else {}
    market = load_market(data_dir / "market.json")
    out = output_dir or Path(tempfile.mkdtemp(prefix="bondengine-"))
    run(data_dir, out)
    with (out / "valuations.csv").open(encoding="utf-8", newline="") as fh:
        valuations = [row for row in csv.DictReader(fh) if row["signal"]]
    valuations.sort(key=lambda row: -abs(float(row["rich_cheap_bps"])))
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    page = files("bondengine").joinpath("static/index.html").read_text(encoding="utf-8")

    app = FastAPI(title="bondengine", version=__version__)

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        return page

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok", "version": __version__, "market_as_of": market.as_of}

    @app.get("/summary")
    def get_summary() -> dict:
        return summary

    @app.get("/valuations")
    def get_valuations(
        signal: str | None = None, limit: int = Query(50, ge=1, le=1000)
    ) -> list[dict[str, str]]:
        rows = valuations
        if signal:
            rows = [row for row in rows if row["signal"] == signal.strip().upper()]
        return rows[:limit]

    @app.post("/price")
    def price(request: PriceRequest) -> dict:
        terms = request.model_dump(
            exclude={"settlement", "ytm", "clean_price"}, exclude_none=True
        )
        if "calendar" in terms:
            terms["calendar"] = terms["calendar"].upper()
        try:
            bond = Bond.from_mapping(terms, calendars)
            settlement = request.settlement or bond.settlement_date(market.as_of)
            if request.ytm is not None:
                result = price_from_yield(bond, settlement, request.ytm)
            else:
                result = yield_from_price(bond, settlement, request.clean_price)
        except (TermSheetError, PricingError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from None

        model, model_error = None, None
        if bond.rating:
            try:
                model = asdict(fair_value(bond, settlement, market))
            except (PricingError, MarketDataError) as exc:
                model_error = str(exc)

        periods = build_schedule(bond).periods
        return {
            "pricing": asdict(result),
            "fair_value": model,
            "fair_value_error": model_error,
            "cashflows": [
                {
                    "accrual_start": p.accrual_start,
                    "accrual_end": p.accrual_end,
                    "payment_date": p.payment_date,
                    "coupon": p.coupon,
                    "principal": bond.redemption if p is periods[-1] else 0.0,
                    "is_stub": p.is_stub,
                }
                for p in periods
                if p.accrual_end > settlement
            ],
        }

    return app