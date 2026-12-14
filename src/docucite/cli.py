"""Tiny CLI for local use: ingest a path and run the eval harness."""

import argparse
import asyncio


def app(argv: list[str] | None = None) -> None:  # pragma: no cover - CLI glue
    parser = argparse.ArgumentParser(prog="docucite")
    sub = parser.add_subparsers(dest="command", required=True)
    ingest = sub.add_parser("ingest", help="ingest files into the index")
    ingest.add_argument("paths", nargs="+")
    evaluate = sub.add_parser("eval", help="run the golden-set evaluation")
    evaluate.add_argument("dataset", nargs="?", default="data/golden_qa.json")
    args = parser.parse_args(argv)

    if args.command == "ingest":
        from scripts.ingest_corpus import main as ingest_main

        asyncio.run(ingest_main(args.paths))
    elif args.command == "eval":
        from scripts.run_eval import main as eval_main

        asyncio.run(eval_main(args.dataset))


if __name__ == "__main__":  # pragma: no cover
    app()
