from __future__ import annotations

import csv
import os
import platform
import statistics
import tempfile
import time
from collections import defaultdict
from collections.abc import Callable, Sequence
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from bondengine.batch import batch_price_from_yield, batch_yield_from_price, pack
from bondengine.bond import Bond, Frequency
from bondengine.daycount import DayCount
from bondengine.elasticity import estimate_elasticity
from bondengine.io import load_trades
from bondengine.pipeline import run
from bondengine.pricing import cashflow_profile, price_from_yield, yield_from_price
from bondengine.samples import generate_sample
from bondengine.schedule import add_months, build_schedule

AS_OF = date(2025, 3, 10)
FREQUENCIES = (Frequency.SEMI_ANNUAL, Frequency.ANNUAL, Frequency.QUARTERLY, Frequency.MONTHLY)
FREQUENCY_WEIGHTS = (0.50, 0.30, 0.15, 0.05)
DAY_COUNTS = tuple(DayCount)
TENOR_MONTHS = (24, 36, 60, 84, 120, 180, 240, 360)
SCALAR_SAMPLE = 2_000


def run_benchmarks(
    sizes: Sequence[int] = (1_000, 10_000), repeat: int = 5, seed: int = 7
) -> dict:
    return {
        "environment": _environment(),
        "single_bond": _single_bond(seed),
        "batch": [_batch(n, repeat, seed) for n in sizes],
        "elasticity": _elasticity(seed),
        "pipeline": _pipeline(),
    }


def render(results: dict) -> str:
    env = results["environment"]
    lines = [
        f"environment: {env['platform']} | Python {env['python']} | numpy {env['numpy']} "
        f"| {env['cpus']} cpus",
        "",
        "single bond latency (us)          p50       p95       p99",
    ]
    for label, key in (
        ("price_from_yield (warm)", "price_from_yield_us"),
        ("yield_from_price (warm)", "yield_from_price_us"),
        ("cash-flow profile (cold)", "cold_cashflow_profile_us"),
    ):
        p = results["single_bond"][key]
        lines.append(f"  {label:<28}{p['p50']:>9.1f}{p['p95']:>10.1f}{p['p99']:>10.1f}")

    lines += [
        "",
        "batch yield solve",
        "   bonds  width   fill    MB  cold pack s  warm pack s  solve s   bonds/s  speedup"
        "  max diff",
    ]
    for b in results["batch"]:
        lines.append(
            f"  {b['bonds']:>6}  {b['matrix_width']:>5}  {b['fill_ratio']:>5.0%}  "
            f"{b['packed_mb']:>4.0f}  {b['cold_pack_s']:>11.3f}  {b['warm_pack_s']:>11.3f}  "
            f"{b['batch_solve_median_s']:>7.4f}  {b['throughput_bonds_per_s']:>8.0f}  "
            f"{b['speedup_vs_scalar']:>6.1f}x  {b['max_abs_yield_diff_vs_scalar']:.1e}"
        )

    e = results["elasticity"]
    p = results["pipeline"]
    lines += [
        "",
        f"elasticity ({e['bonds']} bonds x {e['trades_per_bond']} trades, 3 fat-finger each): "
        f"robust MAE {e['robust_mae']:.2f} | OLS MAE {e['ols_mae']:.2f} | "
        f"95% CI coverage {e['robust_ci95_coverage']:.0%}",
        f"pipeline ({p['bonds']} bonds end to end): {p['total_s']:.3f} s",
    ]
    return "\n".join(lines)


def random_book(n: int, seed: int) -> tuple[list[Bond], np.ndarray]:
    rng = np.random.default_rng(seed)
    bonds = []
    for i in range(n):
        issue = AS_OF - timedelta(days=int(rng.integers(30, 3000)))
        maturity = add_months(issue, int(rng.choice(TENOR_MONTHS)))
        while maturity <= AS_OF + timedelta(days=30):
            maturity = add_months(maturity, 12)
        bonds.append(
            Bond(
                isin=f"BM{i:07d}",
                issue_date=issue,
                maturity_date=maturity,
                coupon_rate=round(float(rng.uniform(0.05, 0.11)) * 400) / 400,
                frequency=FREQUENCIES[int(rng.choice(len(FREQUENCIES), p=FREQUENCY_WEIGHTS))],
                day_count=DAY_COUNTS[int(rng.integers(len(DAY_COUNTS)))],
            )
        )
    return bonds, rng.uniform(0.05, 0.12, n)


def _single_bond(seed: int) -> dict:
    bonds, yields = random_book(SCALAR_SAMPLE, seed)
    prices = [
        price_from_yield(b, AS_OF, float(y)).clean_price
        for b, y in zip(bonds, yields, strict=True)
    ]
    price_ns = _per_call(lambda i: price_from_yield(bonds[i], AS_OF, float(yields[i])), len(bonds))
    yield_ns = _per_call(lambda i: yield_from_price(bonds[i], AS_OF, prices[i]), len(bonds))
    _clear_caches()
    cold_ns = _per_call(lambda i: cashflow_profile(bonds[i], AS_OF), len(bonds))
    return {
        "calls": len(bonds),
        "price_from_yield_us": _percentiles(price_ns),
        "yield_from_price_us": _percentiles(yield_ns),
        "cold_cashflow_profile_us": _percentiles(cold_ns),
    }


def _batch(n: int, repeat: int, seed: int) -> dict:
    bonds, yields = random_book(n, seed + n)
    _clear_caches()
    started = time.perf_counter()
    book = pack(bonds, AS_OF)
    cold_pack = time.perf_counter() - started
    warm_pack = statistics.median(_timed(lambda: pack(bonds, AS_OF), repeat))

    prices = batch_price_from_yield(book, yields).clean_price
    solve = _timed(lambda: batch_yield_from_price(book, prices), repeat)
    result = batch_yield_from_price(book, prices)

    k = min(n, SCALAR_SAMPLE)
    started = time.perf_counter()
    scalar = np.array(
        [yield_from_price(bonds[i], AS_OF, float(prices[i])).yield_to_maturity for i in range(k)]
    )
    scalar_per_bond = (time.perf_counter() - started) / k
    batch_per_bond = statistics.median(solve) / n

    return {
        "bonds": n,
        "matrix_width": int(book.amounts.shape[1]),
        "fill_ratio": float(np.count_nonzero(book.periods)) / book.periods.size,
        "packed_mb": (book.amounts.nbytes + book.periods.nbytes) / 1e6,
        "cold_pack_s": cold_pack,
        "warm_pack_s": warm_pack,
        "batch_solve_median_s": statistics.median(solve),
        "batch_solve_min_s": min(solve),
        "throughput_bonds_per_s": 1.0 / batch_per_bond,
        "scalar_per_bond_us": scalar_per_bond * 1e6,
        "batch_per_bond_us": batch_per_bond * 1e6,
        "speedup_vs_scalar": scalar_per_bond / batch_per_bond,
        "max_abs_yield_diff_vs_scalar": float(
            np.max(np.abs(result.yield_to_maturity[:k] - scalar))
        ),
        "max_abs_yield_error_vs_truth": float(np.max(np.abs(result.yield_to_maturity - yields))),
        "errors": len(result.errors),
    }


def _elasticity(seed: int, bonds: int = 200, trades_per_bond: int = 80) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        generate_sample(
            folder,
            bonds=bonds + 50,
            traded_bonds=bonds,
            trades_per_bond=trades_per_bond,
            seed=seed,
        )
        trades = load_trades(folder / "trades.csv").items
        with (folder / "elasticity_truth.csv").open(encoding="utf-8", newline="") as fh:
            truth = {row["isin"]: float(row["elasticity"]) for row in csv.DictReader(fh)}

    grouped: dict[str, list] = defaultdict(list)
    for trade in trades:
        grouped[trade.isin].append(trade)

    robust_errors, ols_errors, covered = [], [], 0
    for isin, true_value in truth.items():
        prices = [t.price for t in grouped[isin]]
        quantities = [t.quantity for t in grouped[isin]]
        robust = estimate_elasticity(prices, quantities)
        ols = estimate_elasticity(prices, quantities, robust=False)
        robust_errors.append(abs(robust.elasticity - true_value))
        ols_errors.append(abs(ols.elasticity - true_value))
        low, high = robust.ci95
        covered += low <= true_value <= high

    return {
        "bonds": len(truth),
        "trades_per_bond": trades_per_bond,
        "robust_mae": statistics.fmean(robust_errors),
        "ols_mae": statistics.fmean(ols_errors),
        "robust_ci95_coverage": covered / len(truth),
    }


def _pipeline() -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        generate_sample(folder / "in")
        _clear_caches()
        started = time.perf_counter()
        report = run(folder / "in", folder / "out")
        total = time.perf_counter() - started
    return {"bonds": report.bonds_loaded, "total_s": total, "stage_seconds": report.stage_seconds}


def _environment() -> dict:
    return {
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "cpus": os.cpu_count(),
    }


def _clear_caches() -> None:
    build_schedule.cache_clear()
    cashflow_profile.cache_clear()


def _per_call(fn: Callable[[int], object], n: int) -> np.ndarray:
    samples = np.empty(n)
    for i in range(n):
        started = time.perf_counter_ns()
        fn(i)
        samples[i] = time.perf_counter_ns() - started
    return samples


def _timed(fn: Callable[[], object], repeat: int) -> list[float]:
    samples = []
    for _ in range(repeat):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return samples


def _percentiles(nanoseconds: np.ndarray) -> dict[str, float]:
    us = nanoseconds / 1000.0
    p50, p95, p99 = np.percentile(us, [50, 95, 99])
    return {"p50": float(p50), "p95": float(p95), "p99": float(p99), "mean": float(us.mean())}