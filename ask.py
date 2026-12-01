#!/usr/bin/env python
"""CLI for the BBC news RAG system.

    python ask.py "why did oil prices rise?"
    python ask.py "what happened to Cadbury profits?" --top-k 5 --show-sources
"""

from __future__ import annotations

import argparse
import logging
import sys

from rag import RagPipeline


def main() -> int:
    parser = argparse.ArgumentParser(description="Ask the BBC news archive.")
    parser.add_argument("question", help="the question to answer")
    parser.add_argument("--top-k", type=int, default=None,
                        help="number of articles to retrieve (default 8)")
    parser.add_argument("--max-distance", type=float, default=None,
                        help="cosine distance cutoff, lower is stricter (default 0.40)")
    parser.add_argument("--show-sources", action="store_true",
                        help="print the retrieved articles and their distances")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING,
        format="%(levelname)s %(name)s: %(message)s",
    )

    try:
        result = RagPipeline().ask(
            args.question, top_k=args.top_k, max_distance=args.max_distance
        )
    except Exception as exc:  # surface the cause, not a traceback
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"\nQ: {result.question}\n")
    print(result.answer)

    if args.show_sources and result.sources:
        print("\n--- sources ---")
        for s in result.sources:
            print(f"[{s.rank}] {s.title}  (distance {s.distance})")
            print(f"    {s.snippet}")

    if args.verbose:
        print(f"\nbytes billed: {result.bytes_billed:,}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
