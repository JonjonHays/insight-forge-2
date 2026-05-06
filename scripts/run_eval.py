"""scripts/run_eval.py - run the QAEvalChain suite and print a report.

Usage
-----
    python scripts/run_eval.py
    python scripts/run_eval.py --category numeric
    python scripts/run_eval.py --no-pdfs    # skip PDF retriever (no Chroma)
    python scripts/run_eval.py --output report.txt

Why a script and not a pytest?
------------------------------
The eval *uses* an LLM, so it costs money and takes seconds-to-minutes per
question. That's the wrong shape for a unit test. A CLI you run on demand
is the right home.

You can still hook it into CI later by emitting a JSON report and asserting
on the accuracy threshold.

Further reading
---------------
- argparse: https://docs.python.org/3/library/argparse.html
- "Evaluation in production":
  https://docs.smith.langchain.com/old/evaluation
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Optional

from insight_forge.agents.bi_agent import build_default_agent
from insight_forge.config import resolved_openai_api_key
from insight_forge.eval.qa_dataset import QA_DATASET, by_category
from insight_forge.eval.qa_eval import run_qa_eval
from insight_forge.logging_setup import configure_logging


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Grade the BI agent with QAEvalChain.")
    p.add_argument(
        "--category",
        choices=("numeric", "conceptual", "mixed", "all"),
        default="all",
    )
    p.add_argument(
        "--no-pdfs",
        action="store_true",
        help="Run in stats-only mode (no Chroma store needed).",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional path to write the report. Always also prints to stdout.",
    )
    return p.parse_args()


def main() -> None:
    configure_logging()
    args = parse_args()

    if not resolved_openai_api_key():
        print("ERROR: OPENAI_API_KEY is not set. Add it to .env first.", file=sys.stderr)
        raise SystemExit(2)

    dataset = QA_DATASET if args.category == "all" else by_category(args.category)
    if not dataset:
        print(f"No examples in category {args.category!r}.", file=sys.stderr)
        raise SystemExit(1)

    agent = build_default_agent(allow_missing_pdfs=args.no_pdfs)
    report = run_qa_eval(agent, dataset)

    text = report.to_text()
    print(text)
    if args.output:
        args.output.write_text(text + "\n")


if __name__ == "__main__":
    main()
