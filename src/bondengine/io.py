from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path

from bondengine.bond import Bond, TermSheetError
from bondengine.calendar import HolidayCalendar
from bondengine.market import MarketDataError, MarketSnapshot


class InputError(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class Rejection:
    source: str
    line: int
    reason: str


@dataclass(frozen=True, slots=True)
class Loaded[T]:
    items: tuple[T, ...]
    rejected: tuple[Rejection, ...]


@dataclass(frozen=True, slots=True)
class Quote:
    isin: str
    clean_price: float


@dataclass(frozen=True, slots=True)
class Trade:
    isin: str
    price: float
    quantity: float


def load_calendars(path: Path) -> dict[str, HolidayCalendar]:
    holidays: dict[str, set[date]] = defaultdict(set)
    for line, row in _rows(path, required={"calendar", "date"}):
        try:
            holidays[row["calendar"].strip().upper()].add(date.fromisoformat(row["date"].strip()))
        except ValueError as exc:
            raise InputError(f"{path.name}:{line}: {exc}") from None
    return {name: HolidayCalendar.from_dates(name, days) for name, days in holidays.items()}


def load_bonds(path: Path, calendars: Mapping[str, HolidayCalendar]) -> Loaded[Bond]:
    bonds: list[Bond] = []
    rejected: list[Rejection] = []
    seen: set[str] = set()
    for line, row in _rows(path, required={"isin", "issue_date", "maturity_date", "coupon_rate"}):
        fields = {k: v.strip() for k, v in row.items() if v is not None and v.strip() != ""}
        if "calendar" in fields:
            fields["calendar"] = fields["calendar"].upper()
        try:
            bond = Bond.from_mapping(fields, calendars)
        except TermSheetError as exc:
            rejected.append(Rejection(path.name, line, str(exc)))
            continue
        if bond.isin in seen:
            rejected.append(Rejection(path.name, line, f"{bond.isin}: duplicate isin"))
            continue
        seen.add(bond.isin)
        bonds.append(bond)
    return Loaded(tuple(bonds), tuple(rejected))


def load_market(path: Path) -> MarketSnapshot:
    try:
        with path.open(encoding="utf-8") as fh:
            return MarketSnapshot.from_mapping(json.load(fh))
    except FileNotFoundError:
        raise InputError(f"missing input file {path}") from None
    except json.JSONDecodeError as exc:
        raise InputError(f"{path.name}: invalid JSON ({exc})") from None
    except MarketDataError as exc:
        raise InputError(f"{path.name}: {exc}") from None


def load_quotes(path: Path) -> Loaded[Quote]:
    quotes: list[Quote] = []
    rejected: list[Rejection] = []
    for line, row in _rows(path, required={"isin", "clean_price"}):
        try:
            quotes.append(Quote(_isin(row), _positive(row, "clean_price")))
        except ValueError as exc:
            rejected.append(Rejection(path.name, line, str(exc)))
    return Loaded(tuple(quotes), tuple(rejected))


def load_trades(path: Path) -> Loaded[Trade]:
    trades: list[Trade] = []
    rejected: list[Rejection] = []
    for line, row in _rows(path, required={"isin", "price", "quantity"}):
        try:
            trades.append(Trade(_isin(row), _positive(row, "price"), _positive(row, "quantity")))
        except ValueError as exc:
            rejected.append(Rejection(path.name, line, str(exc)))
    return Loaded(tuple(trades), tuple(rejected))


def _rows(path: Path, required: set[str]) -> Iterator[tuple[int, dict[str, str]]]:
    try:
        fh = path.open(encoding="utf-8-sig", newline="")
    except FileNotFoundError:
        raise InputError(f"missing input file {path}") from None
    with fh:
        reader = csv.DictReader(fh)
        header = {name.strip() for name in reader.fieldnames or []}
        missing = required - header
        if missing:
            raise InputError(f"{path.name}: missing columns {sorted(missing)}")
        for row in reader:
            yield reader.line_num, {
                (k or "").strip(): v for k, v in row.items() if k is not None
            }


def _isin(row: Mapping[str, str]) -> str:
    isin = (row.get("isin") or "").strip()
    if not isin:
        raise ValueError("isin is empty")
    return isin


def _positive(row: Mapping[str, str], field: str) -> float:
    raw = (row.get(field) or "").strip()
    try:
        value = float(raw)
    except ValueError:
        raise ValueError(f"{field} is not a number: {raw!r}") from None
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{field} must be positive, got {raw}")
    return value