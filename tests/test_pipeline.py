import csv
import tempfile
from datetime import date
from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from bondengine.io import (
    InputError,
    load_bonds,
    load_calendars,
    load_market,
    load_quotes,
    load_trades,
)
from bondengine.pipeline import SIGNAL_THRESHOLD_BPS, run
from bondengine.pricing import price_from_yield
from bondengine.samples import generate_sample

BOND_HEADER = "isin,issue_date,maturity_date,coupon_rate,frequency,calendar\n"
FILES = ("bonds.csv", "quotes.csv", "trades.csv", "market.json", "holidays.csv")


def write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def read_rows(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


@pytest.fixture(scope="module")
def sample(tmp_path_factory):
    root = tmp_path_factory.mktemp("sample")
    generate_sample(root / "in", bonds=60, seed=11)
    return root, run(root / "in", root / "out")


class TestBondLoader:
    def test_excel_bom_and_blank_cells_use_defaults(self, tmp_path):
        path = tmp_path / "bonds.csv"
        path.write_text("\ufeff" + BOND_HEADER + "INE1,2024-01-15,2029-01-15,0.07,,\n", "utf-8")
        loaded = load_bonds(path, {})
        assert [b.isin for b in loaded.items] == ["INE1"]
        assert loaded.items[0].frequency.name == "SEMI_ANNUAL"

    def test_bad_rows_rejected_with_line_numbers(self, tmp_path):
        path = write(
            tmp_path / "bonds.csv",
            BOND_HEADER
            + "INE1,2024-01-15,2029-01-15,0.07,,\n"
            + "INE2,2024-01-15,2029-01-15,7.25,,\n"
            + "INE1,2024-01-15,2030-01-15,0.07,,\n"
            + "INE3,15/01/2024,2029-01-15,0.07,,\n",
        )
        loaded = load_bonds(path, {})
        assert [b.isin for b in loaded.items] == ["INE1"]
        assert [(r.line, r.reason.split(":")[0]) for r in loaded.rejected] == [
            (3, "INE2"),
            (4, "INE1"),
            (5, "INE3"),
        ]
        assert "duplicate" in loaded.rejected[1].reason

    def test_calendar_names_are_case_insensitive(self, tmp_path):
        calendars = load_calendars(write(tmp_path / "h.csv", "calendar,date\nnse,2024-08-15\n"))
        bonds = load_bonds(
            write(tmp_path / "b.csv", BOND_HEADER + "INE1,2024-01-15,2029-01-15,0.07,,Nse\n"),
            calendars,
        )
        assert bonds.items[0].calendar is calendars["NSE"]

    def test_unknown_calendar_rejects_only_that_row(self, tmp_path):
        loaded = load_bonds(
            write(
                tmp_path / "b.csv",
                BOND_HEADER
                + "INE1,2024-01-15,2029-01-15,0.07,,MARS\n"
                + "INE2,2024-01-15,2029-01-15,0.07,,\n",
            ),
            {},
        )
        assert [b.isin for b in loaded.items] == ["INE2"]
        assert "MARS" in loaded.rejected[0].reason


class TestStructuralFailures:
    def test_missing_columns(self, tmp_path):
        with pytest.raises(InputError, match="missing columns"):
            load_bonds(write(tmp_path / "b.csv", "isin,coupon_rate\nX,0.07\n"), {})

    def test_missing_file(self, tmp_path):
        with pytest.raises(InputError, match="missing input file"):
            load_quotes(tmp_path / "nope.csv")

    def test_bad_holiday_date_stops_the_run(self, tmp_path):
        with pytest.raises(InputError, match="h.csv:2"):
            load_calendars(write(tmp_path / "h.csv", "calendar,date\nNSE,15-08-2024\n"))

    @pytest.mark.parametrize(
        ("content", "message"),
        [("{not json", "invalid JSON"), ('{"as_of": "2025-03-10"}', "zero_curve")],
    )
    def test_bad_market_file(self, tmp_path, content, message):
        with pytest.raises(InputError, match=message):
            load_market(write(tmp_path / "m.json", content))


class TestQuoteAndTradeLoaders:
    def test_quotes(self, tmp_path):
        loaded = load_quotes(
            write(tmp_path / "q.csv", "isin,clean_price\nA,99.5\nB,abc\nC,-1\n,100\nD,nan\n")
        )
        assert [(q.isin, q.clean_price) for q in loaded.items] == [("A", 99.5)]
        assert [r.line for r in loaded.rejected] == [3, 4, 5, 6]

    def test_trades(self, tmp_path):
        loaded = load_trades(
            write(tmp_path / "t.csv", "isin,price,quantity\nA,99.5,10\nA,99.6,0\n")
        )
        assert len(loaded.items) == 1
        assert "quantity" in loaded.rejected[0].reason


class TestPipeline:
    def test_counts(self, sample):
        _, report = sample
        assert report.bonds_loaded == 60
        assert report.quotes_priced == 60
        assert report.fair_valued == 60
        assert report.elasticities == 25
        assert report.rejected == 7
        assert sum(report.signals.values()) == 60

    def test_every_planted_error_is_reported(self, sample):
        root, _ = sample
        reasons = " ".join(r["reason"] for r in read_rows(root / "out" / "rejections.csv"))
        for fragment in ("coupon_rate", "maturity_date", "ACT/366", "duplicate isin"):
            assert fragment in reasons
        for fragment in ("INE99999Z07X", "not a number", "must be positive"):
            assert fragment in reasons

    def test_reported_yields_reproduce_quotes(self, sample):
        root, _ = sample
        calendars = load_calendars(root / "in" / "holidays.csv")
        bonds = {b.isin: b for b in load_bonds(root / "in" / "bonds.csv", calendars).items}
        for row in read_rows(root / "out" / "valuations.csv"):
            bond = bonds[row["isin"]]
            repriced = price_from_yield(
                bond, date.fromisoformat(row["settlement"]), float(row["ytm"])
            )
            assert repriced.clean_price == pytest.approx(float(row["quote_clean"]), abs=1e-4)

    def test_signal_matches_spread_gap(self, sample):
        root, _ = sample
        for row in read_rows(root / "out" / "valuations.csv"):
            gap = float(row["rich_cheap_bps"])
            expected = (
                "CHEAP"
                if gap > SIGNAL_THRESHOLD_BPS
                else "RICH"
                if gap < -SIGNAL_THRESHOLD_BPS
                else "FAIR"
            )
            assert row["signal"] == expected

    def test_outputs_are_deterministic(self, sample, tmp_path):
        root, _ = sample
        run(root / "in", tmp_path)
        for name in ("valuations.csv", "elasticity.csv", "rejections.csv"):
            assert (tmp_path / name).read_bytes() == (root / "out" / name).read_bytes()

    def test_runs_without_optional_trades_file(self, tmp_path):
        generate_sample(tmp_path / "in", bonds=20, seed=5)
        (tmp_path / "in" / "trades.csv").unlink()
        report = run(tmp_path / "in", tmp_path / "out")
        assert report.elasticities == 0
        assert report.quotes_priced == 20


class TestGenerator:
    def test_same_seed_same_bytes_different_seed_different_bytes(self, tmp_path):
        for name, seed in (("a", 1), ("b", 1), ("c", 2)):
            generate_sample(tmp_path / name, bonds=30, seed=seed)
        for file in FILES:
            assert (tmp_path / "a" / file).read_bytes() == (tmp_path / "b" / file).read_bytes()
        assert (tmp_path / "a" / "bonds.csv").read_bytes() != (
            tmp_path / "c" / "bonds.csv"
        ).read_bytes()

    def test_tiny_book(self, tmp_path):
        summary = generate_sample(tmp_path, bonds=3, seed=9)
        assert summary.bonds == 3

    @settings(deadline=None, max_examples=15)
    @given(st.integers(0, 2**31 - 1))
    def test_planted_bad_rows_are_rejected_for_any_seed(self, seed):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            generate_sample(folder, bonds=12, traded_bonds=3, trades_per_bond=12, seed=seed)
            loaded = load_bonds(folder / "bonds.csv", load_calendars(folder / "holidays.csv"))
            assert len(loaded.items) == 12
            assert len(loaded.rejected) == 4