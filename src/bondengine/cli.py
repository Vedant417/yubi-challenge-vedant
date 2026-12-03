import argparse
import json
import sys
from pathlib import Path

import uvicorn

from bondengine import __version__
from bondengine.api import create_app
from bondengine.bench import render as render_bench
from bondengine.bench import run_benchmarks
from bondengine.io import InputError
from bondengine.pipeline import RunReport, run
from bondengine.samples import DEFAULT_SEED, generate_sample

DEFAULT_SAMPLE = Path("data/sample")
DEFAULT_OUTPUT = Path("out")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="bondengine", description="Deterministic fixed-income pricing engine"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    run_cmd = sub.add_parser("run", help="price a folder of term sheets, market data and quotes")
    run_cmd.add_argument("input", type=Path)
    run_cmd.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)

    demo_cmd = sub.add_parser("demo", help="run end to end on the bundled sample set")
    demo_cmd.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    demo_cmd.add_argument("--out", type=Path, default=DEFAULT_OUTPUT)

    gen_cmd = sub.add_parser("generate", help="write a deterministic synthetic input set")
    gen_cmd.add_argument("--out", type=Path, default=DEFAULT_SAMPLE)
    gen_cmd.add_argument("--bonds", type=int, default=500)
    gen_cmd.add_argument("--seed", type=int, default=DEFAULT_SEED)

    bench_cmd = sub.add_parser("bench", help="measure latency, throughput and calibration")
    bench_cmd.add_argument("--sizes", type=int, nargs="+", default=[1_000, 10_000, 50_000])
    bench_cmd.add_argument("--repeat", type=int, default=5)
    bench_cmd.add_argument("--json", type=Path, default=None)

    serve_cmd = sub.add_parser("serve", help="start the web UI and JSON API")
    serve_cmd.add_argument("--data", type=Path, default=DEFAULT_SAMPLE)
    serve_cmd.add_argument("--host", default="127.0.0.1")
    serve_cmd.add_argument("--port", type=int, default=8000)

    args = parser.parse_args(argv)
    if args.command == "serve":
        try:
            if not (args.data / "bonds.csv").exists():
                generate_sample(args.data)
            app = create_app(args.data)
        except InputError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        uvicorn.run(app, host=args.host, port=args.port)
        return 0
    if args.command == "bench":
        results = run_benchmarks(sizes=args.sizes, repeat=args.repeat)
        print(render_bench(results))
        if args.json is not None:
            args.json.parent.mkdir(parents=True, exist_ok=True)
            args.json.write_text(json.dumps(results, indent=2, default=str) + "\n")
        return 0

    try:
        if args.command == "generate":
            summary = generate_sample(args.out, bonds=args.bonds, seed=args.seed)
            print(
                f"wrote {summary.bonds} bonds (+{summary.invalid_bonds} invalid rows), "
                f"{summary.quotes} quotes and {summary.trades} trades to {summary.directory}"
            )
            return 0
        if args.command == "demo":
            if not (args.data / "bonds.csv").exists():
                generate_sample(args.data)
            report = run(args.data, args.out)
        else:
            report = run(args.input, args.out)
    except InputError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    print(render(report))
    return 0


def render(report: RunReport) -> str:
    signals = " | ".join(f"{name} {count}" for name, count in report.signals.items()) or "none"
    timings = " | ".join(
        f"{stage} {seconds * 1000:.1f}" for stage, seconds in report.stage_seconds.items()
    )
    out = report.output_dir
    return "\n".join(
        [
            f"bondengine {__version__} | market as of {report.as_of.isoformat()}",
            f"  bonds loaded        {report.bonds_loaded:>6}",
            f"  quotes priced       {report.quotes_priced:>6}",
            f"  fair valued         {report.fair_valued:>6}",
            f"  elasticity fits     {report.elasticities:>6}",
            f"  rejected rows       {report.rejected:>6}   (details in {out / 'rejections.csv'})",
            f"  signals             {signals}",
            f"  stage timings (ms)  {timings}",
            f"outputs written to {out}: valuations.csv, elasticity.csv, rejections.csv, "
            "summary.json",
        ]
    )


if __name__ == "__main__":
    sys.exit(main())