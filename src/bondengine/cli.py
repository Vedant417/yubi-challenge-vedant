import argparse
import sys

from bondengine import __version__


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="bondengine")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("demo", help="price the sample book end to end")

    args = parser.parse_args(argv)
    if args.command == "demo":
        print(f"bondengine {__version__}: ready")
    return 0


if __name__ == "__main__":
    sys.exit(main())