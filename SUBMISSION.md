# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Vedant Vyas
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11349
**GitHub Repository Link:** https://github.com/Vedant417/yubi-challenge-vedant
**Target Commit Hash:** `1ac3911` (code freeze; the following commit only records this hash)

## 1. Problem Definition

Convert term sheets and market data into cash flows, prices, yields and risk, deterministically
and at volume, under real conventions: day counts, holiday calendars, stubs, month-end rolls and
ex-coupon windows. Most marketplace bonds rarely trade, so the engine must also value bonds off
curves and model how investor demand responds to price.

## 2. Solution Approach

1. Put term sheets, a market snapshot, quotes and optional trades in a folder; run `bondengine run`.
2. Every row is validated; bad rows are rejected with file, line and reason, never fatal.
3. Quotes become YTM, duration, convexity and DV01 in one vectorized batch.
4. Bonds are valued off the zero curve plus their rating's spread curve; market minus model
   Z-spread signals RICH, CHEAP or FAIR.
5. Trade history yields a robust elasticity per bond, converted to demand change per basis
   point through duration.

Trade-offs: CSV/JSON over a database (auditable, no infrastructure); float64 over Decimal with
tested tolerances; street-convention YTM for quoting, actual payment dates for curve discounting.

## 3. User Interface Design

`make serve` starts a FastAPI service and an offline page: a yield/price calculator showing
analytics, fair value and cash flows, and a mispricing table filterable by signal.

## 4. System Architecture & Technical Approach

- **Schedules** run backward from maturity, each date derived from the anchor, so no day drift;
  stubs use ICMA notional periods.
- **Pricing:** Dirty = Σ CFᵢ(1 + y/f)^−τᵢ with closed-form duration, convexity and DV01.
- **Solver:** Newton with analytic slope inside a shrinking bracket, bisecting otherwise; always
  terminates; shared by yield and Z-spread.
- **Curve:** log-linear discount factors (flat forwards) with flat-forward extrapolation;
  implied forwards ≥ 100% are rejected.
- **Elasticity:** log-log Huber IRLS with MAD scale and centred ln P.
- **Batch:** cash flows in power-of-two width blocks (every row ≥ 50% full), tiled to ~1 MB,
  vectorized Newton over a shrinking active set, one `cumprod` per row instead of per-cell powers.
- Immutable inputs and read-only arrays make caches safe to share.

## 5. Invariants, Concurrency & Edge Conditions

245 tests, many property-based (Hypothesis), prove:

- price↔yield and price↔Z-spread round trips; batch equals scalar within 1e-13; every output
  YTM reprices to its input quote.
- schedules tile issue to maturity without gaps; only the first period may be a stub; payments
  fall on business days.
- price strictly falls with yield; analytic duration, convexity, DV01 and CS01 match
  bump-and-reprice.
- bit-identical results and byte-identical output files.

Edge cases: leap years, month ends, long stubs, ex-coupon, negative yields, impossible prices,
matured bonds, duplicate ISINs, Excel BOM, fat-finger trades, malformed curves.

## 6. Empirical Benchmarks & Performance Metrics

Windows 11, Python 3.13.7, NumPy 2.2.0, 16 logical CPUs; synthetic book with four frequencies,
six day counts and 2–30 year tenors; batch figures are medians of five runs.

- `price_from_yield` p50/p99: 8.5/22 µs; `yield_from_price`: 37/113 µs.
- Batch yield solve: 10k bonds in 0.020 s (497k/s, 19× scalar); 50k in 0.191 s (262k/s);
  maximum gap to scalar ≤ 1e-13.
- Elasticity MAE with fat-finger trades: robust 4.9, OLS 69.6; 95% CI coverage 94%.
- End-to-end pipeline, 500 bonds: 0.5 s.

Optimisation log: `cumprod` 0.053→0.040 s; width bucketing raised fill 6%→71% and cut the 10k
solve 0.431→0.020 s; tiling cut the 50k solve 0.583→0.191 s.

## 7. Trade-Off Analysis & Scalability Limits

- Bucketing caps padding at 50% while keeping vector code branch-free.
- Caching trades memory for latency: warm pricing ~9 µs, cold ~180 µs.
- At 10× (500k bonds) cold packing dominates: Python schedule generation at ~380 µs/bond, about
  three minutes. Remediation: parallel packing over immutable inputs, persisted profiles keyed
  by ISIN and settlement, vectorized schedule generation.

## 8. AI Assistance Audit Log

Tool: Claude (Anthropic) for design discussion and code drafts; I ran, tested and benchmarked
every change.

1. It asserted accrual is additive for every day count. Hypothesis found 30/360 US splits on
   the 31st that gain or lose a day. Fixed: |error| ≤ 1/360 for 30/360 US, regression tests both ways.
2. It blamed `pow` for batch slowness; replacing it gained 25%. Measuring 6% fill exposed
   padding waste; bucketing gave 21×.
3. Sample data hardcoded 2020-01-01 as "before issue", true only for some seeds; a smoke test
   on another seed caught it.