# Problem 1 – High-Precision Bond Pricing Engine

**Candidate Name:** Vedant Vyas
**Institution & Roll Identifier:** VIT Bhopal University | 23BAI11349
**GitHub Repository Link:** https://github.com/Vedant417/yubi-challenge-vedant
**Target Commit Hash:** `COMMIT_SHA`

## 1. Problem Definition

Turn term sheets and market data into cash flows, prices, yields and risk, deterministically
and at volume, under real conventions: day counts, holiday calendars, stubs, month-end rolls,
ex-coupon windows. Most bonds on a debt marketplace do not trade daily, so the engine must also
produce a curve-based fair value when no trade exists, and model how investor demand responds
to price.

## 2. Solution Approach

1. Place term sheets, a market snapshot, quotes and optional trades in a folder.
2. `bondengine run` validates every row; a bad row is rejected with file, line and reason and
   never stops the run.
3. Quotes become YTM, duration, convexity and DV01 in one vectorized batch.
4. Each bond is valued off the zero curve plus its rating's spread curve; market versus model
   Z-spread gives a RICH / CHEAP / FAIR signal.
5. Trade history gives a robust demand elasticity per bond, translated into demand change per
   basis point of yield via duration.

Trade-offs: CSV/JSON over a database (auditable, zero infrastructure); float64 over Decimal,
with parity tolerances stated and tested; street-convention YTM for quoting but discounting on
actual payment dates for curve valuation.

## 3. User Interface Design

`make serve` starts a FastAPI service and an offline page: a yield/price calculator returning
analytics, fair value and the cash-flow schedule, plus a mispricing table filterable by signal.
`/docs` lists the API.

## 4. System Architecture & Technical Approach

- **Schedules** run backward from maturity; every date derives from the anchor, so no day drift.
  Stubs use ICMA notional periods.
- **Pricing:** Dirty = Σ CFᵢ(1 + y/f)^−τᵢ, with closed-form duration, convexity and DV01.
- **Solver:** Newton with analytic slope inside a shrinking bracket, bisecting when a step
  leaves it; always terminates. Shared by yield and Z-spread.
- **Curve:** linear in log discount factors (piecewise-flat forwards), flat-forward
  extrapolation; curves implying forwards ≥ 100% are rejected.
- **Elasticity:** log-log Huber IRLS with MAD scale; ln P centred to avoid cancellation.
- **Batch:** cash flows packed into power-of-two width blocks (each row ≥ 50% full), tiled to
  ~1 MB, solved by vectorized Newton over a shrinking active set; one `cumprod` per row replaces
  per-cell powers.
- Frozen dataclasses and read-only arrays make the schedule and profile caches safe to share.

## 5. Invariants, Concurrency & Edge Conditions

245 tests, many property-based (Hypothesis) over random bonds, curves and books, prove:

- price↔yield and price↔Z-spread round trips; batch equals scalar within 1e-13; every output
  YTM reprices to its input quote.
- schedules tile issue to maturity without gaps; only the first period may be a stub; payments
  fall on business days; regular ICMA coupons equal rate/frequency exactly.
- price strictly decreases with yield; analytic duration, convexity, DV01 and CS01 match
  bump-and-reprice.
- par on coupon dates; zero-coupon Macaulay duration equals maturity; ex price equals cum price
  minus the coupon's PV.
- bit-identical results and byte-identical output files across runs.

Edge cases: leap years, 31st and February month ends, long stubs, ex-coupon windows, negative
yields, impossible prices, matured bonds, duplicate ISINs, Excel BOM, fat-finger trades,
malformed curves.

## 6. Empirical Benchmarks & Performance Metrics

Windows 11, Python 3.13.7, NumPy 2.2.0, 16 logical CPUs. Synthetic book: four frequencies, six
day counts, 2–30 year tenors. Batch figures are medians of five runs (`make bench`).

| Metric | Result |
|---|---|
| `price_from_yield` p50 / p99 | 8.5 / 22 µs |
| `yield_from_price` p50 / p99 | 37 / 113 µs |
| Batch yield solve, 10k bonds | 0.020 s, 497k bonds/s, 19× scalar |
| Batch yield solve, 50k bonds | 0.191 s, 262k bonds/s |
| Batch vs scalar max yield gap | ≤ 1e-13 |
| Elasticity MAE, 200 bonds with fat-finger trades | robust 4.9 vs OLS 69.6 |
| 95% CI coverage of true elasticity | 94% |
| End-to-end pipeline, 500 bonds | 0.5 s |

Optimisation log: `cumprod` discounting 0.053→0.040 s; width bucketing raised fill 6%→71% and
cut 10k solves 0.431→0.020 s; cache tiling cut 50k solves 0.583→0.191 s.

## 7. Trade-Off Analysis & Scalability Limits

- Bucketing caps padding at 50% while keeping vector code branch-free.
- Caching trades memory for latency: warm pricing ~9 µs against ~180 µs cold.
- At 10× (500k bonds) the bottleneck is cold packing: Python schedule generation at
  ~380 µs/bond, about three minutes. Remediation: parallel packing across cores (pure functions
  over immutable inputs), persisted profiles keyed by ISIN and settlement date, and vectorized
  schedule generation. Solving stays sub-second; block-level parallelism comes next.

## 8. AI Assistance Audit Log

Tool: Claude (Anthropic), for design discussion and code drafts. I ran, tested and benchmarked
every change locally.

1. **Wrong invariant.** It asserted accrual is additive for every day count. Hypothesis found
   30/360 US splits on the 31st that gain or lose a day, because the end-date rule depends on
   the start date. Fixed: exact additivity elsewhere, |error| ≤ 1/360 for 30/360 US, regression
   tests for both directions.
2. **Wrong bottleneck.** It blamed `pow` in the batch solver; replacing it gained only 25%.
   Measuring fill ratio (6%) exposed padding waste; bucketing gave 21×.
3. **Hidden assumption.** Sample data hardcoded 2020-01-01 as "before issue", true only for
   some seeds. A smoke test on another seed caught it; the date now derives from the issue date.