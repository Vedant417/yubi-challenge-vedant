# bondengine

A deterministic, high-throughput fixed-income pricing engine, built for the Yubi Engineering
Campus Challenge, **Problem 1 – High-Precision Bond Pricing Engine**.

It prices bonds from term sheets and market data, generates cash-flow schedules under real
market conventions, solves yields and Z-spreads, flags rich and cheap bonds against a rating
curve, and estimates the price elasticity of investor demand from trade history.

## Run it

```bash
make run
```

This builds the container and runs the full pipeline end to end on the bundled sample set
(500 bonds, market curve, quotes, 2,000 trades). The run itself takes under a second.

Without `make`:

```bash
docker build -t bondengine:latest . && docker run --rm bondengine:latest
```

| Command      | What it does                                                    |
|--------------|-----------------------------------------------------------------|
| `make run`   | build and run the end-to-end pipeline on `data/sample`          |
| `make test`  | run the full test suite inside the production image             |
| `make serve` | start the web UI and JSON API at http://localhost:8000          |
| `make bench` | latency percentiles, batch throughput, estimator calibration    |

Expected output of `make run`:

```
bondengine 0.1.0 | market as of 2025-03-10
  bonds loaded           500
  quotes priced          500
  fair valued            500
  elasticity fits         25
  rejected rows            7   (details in out/rejections.csv)
  signals             CHEAP 176 | FAIR 172 | RICH 152
  stage timings (ms)  load 13.3 | batch_yield 166.6 | curve_valuation 86.8 | ...
```

The 7 rejected rows are deliberate: the sample set plants malformed term sheets, quotes for
unknown ISINs and unparseable prices to show that bad rows are isolated and reported, never
fatal.

### Your own data

```bash
docker run --rm --user "$(id -u)" -v "$PWD/mydata:/data" -v "$PWD/results:/results" \
  bondengine:latest bondengine run /data --out /results
```

### Without Docker

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock && pip install --no-deps -e .
bondengine demo          # or: python -m pytest
```

## Execution flow

```
holidays.csv ─┐
bonds.csv ────┼─► load + validate ─► batch YTM from quotes ─► curve fair value ─► elasticity ─► outputs
market.json ──┤      (row-level         (vectorized,            + Z-spreads        per bond
quotes.csv ───┤       rejection)         blocked Newton)          rich/cheap
trades.csv ───┘
                     every rejected row ──► rejections.csv  (source, line, reason)
```

## Inputs

| File           | Required | Columns / shape                                                                 |
|----------------|----------|---------------------------------------------------------------------------------|
| `bonds.csv`    | yes      | `isin, issue_date, maturity_date, coupon_rate` + optional conventions (below)   |
| `market.json`  | yes      | `as_of`, `zero_curve {tenors, rates}`, `spreads {rating: {tenors, spreads}}`    |
| `quotes.csv`   | yes      | `isin, clean_price`                                                             |
| `holidays.csv` | no       | `calendar, date`                                                                |
| `trades.csv`   | no       | `isin, price, quantity`                                                         |

Optional bond columns: `frequency`, `day_count`, `business_day_convention`, `calendar`,
`settlement_days`, `face_value`, `redemption`, `first_coupon_date`, `end_of_month`,
`ex_coupon_days`, `currency`, `rating`. Rates are decimals (`0.0725`); dates are ISO
(`2029-01-15`). Blank cells take the documented default.

## Outputs

| File              | Contents                                                                              |
|-------------------|---------------------------------------------------------------------------------------|
| `valuations.csv`  | per bond: YTM, accrued, dirty, duration, convexity, DV01, model value, Z-spreads, signal |
| `elasticity.csv`  | per traded bond: elasticity, 95% CI, R², outliers down-weighted, demand change per bp |
| `rejections.csv`  | every rejected row with its source file, line number and reason                       |
| `summary.json`    | counts, signals and per-stage timings                                                 |

## Conventions supported

| Area             | Supported                                                                     |
|------------------|-------------------------------------------------------------------------------|
| Day count        | ACT/360, ACT/365F, 30/360 (US), 30E/360, ACT/ACT ISDA, ACT/ACT ICMA           |
| Business days    | Unadjusted, Following, Modified Following, Preceding, Modified Preceding      |
| Calendars        | Any holiday set from data, custom weekends, joint calendars                   |
| Schedules        | Backward from maturity, short and long front stubs, end-of-month roll         |
| Coupons          | Annual, semi-annual, quarterly, monthly, zero-coupon, premium redemption      |
| Settlement       | T+n business days, ex-coupon (record date) windows with negative accrued      |

## Code map

| Module              | Responsibility                                                         |
|---------------------|------------------------------------------------------------------------|
| `daycount.py`       | year fractions for six day-count conventions                           |
| `calendar.py`       | holiday calendars, roll conventions, business-day arithmetic           |
| `bond.py`           | validated term-sheet model                                             |
| `schedule.py`       | cash-flow schedules, stubs, ICMA notional periods                      |
| `pricing.py`        | street-convention pricing, yield solver, duration, convexity, DV01      |
| `numerics.py`       | safeguarded Newton solver shared by yield and spread solving           |
| `market.py`         | zero curve (log-linear discount factors), rating spread curves         |
| `curve_pricing.py`  | curve fair value, Z-spread, CS01                                       |
| `elasticity.py`     | robust (Huber) constant-elasticity demand estimation                   |
| `batch.py`          | vectorized, width-bucketed, cache-tiled batch engine                   |
| `io.py`             | CSV/JSON loaders with row-level rejection                              |
| `pipeline.py`       | end-to-end run and output files                                        |
| `api.py`, `static/` | FastAPI service and offline web UI                                     |
| `bench.py`          | benchmark suite                                                        |
| `samples.py`        | deterministic sample-data generator                                    |

## Tests

```bash
python -m pytest
```

245 tests: unit tests against hand-computed values, property-based invariant tests
(Hypothesis) over randomly generated bonds, curves and books, parity tests between the scalar
and batch engines, and end-to-end tests of the CLI, pipeline and API. See `SUBMISSION.md`
section 5 for the invariants they prove.

## Design write-up

Problem framing, architecture, invariants, benchmarks, trade-offs, scaling limits and the AI
assistance audit log are in [`SUBMISSION.md`](SUBMISSION.md).