"""CLI: python -m syllabus_rag ask "..." | eval | serve"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from .answer import answer_question
from .corpus import SUBJECTS, load_index
from .evaluate import ablation, format_report, load_golden, run_eval
from .server import serve


def _top_k(value: str) -> int:
    n = int(value)
    if not 1 <= n <= 10:
        raise argparse.ArgumentTypeError("--top-k must be between 1 and 10")
    return n


def _subject(value: str) -> str:
    for subject in SUBJECTS:
        if subject.lower() == value.lower():
            return subject
    raise argparse.ArgumentTypeError(
        f"unknown subject {value!r}; valid: {', '.join(SUBJECTS)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="syllabus-rag",
        description="Citation-grounded Q&A over Semester 1 syllabus topics. "
                    "Answers are extractive and refuse when the corpus does not cover the question.")
    sub = parser.add_subparsers(dest="command", required=True)

    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    ask.add_argument("--subject", type=_subject, help="filter: " + ", ".join(SUBJECTS))
    ask.add_argument("--module", type=int, choices=range(1, 7))
    ask.add_argument("--top-k", type=_top_k, default=3)
    ask.add_argument("--json", action="store_true", help="print JSON instead of text")

    ev = sub.add_parser("eval", help="run the golden eval set")
    ev.add_argument("--golden", help="path to golden JSON (default: packaged golden set)")
    ev.add_argument("--min-recall", type=float, default=0.0,
                    help="exit 1 if Recall@3 is below this (CI gate)")
    ev.add_argument("--min-refusal", type=float, default=0.0,
                    help="exit 1 if refusal accuracy is below this (CI gate)")
    ev.add_argument("--ablation", action="store_true",
                    help="also report BM25-only / TF-IDF-only / hybrid recall")
    ev.add_argument("--out", default="evals/results.json",
                    help="where to write results JSON (default evals/results.json)")

    sv = sub.add_parser("serve", help="run the HTTP JSON API")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    index = load_index()
    if args.command == "ask":
        start = time.perf_counter()
        ans = answer_question(index, args.question, top_k=args.top_k,
                              subject=args.subject, module=args.module)
        ans.latency_ms = round((time.perf_counter() - start) * 1000, 3)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2))
        else:
            print(ans.answer)
            if ans.citations:
                print("\nSources:")
                for c in ans.citations:
                    print(f"  {c['citation']}  id={c['id']}  cosine={c['cosine_score']}")
            print(f"\n[refused={ans.refused} top_cosine={ans.top_score} "
                  f"coverage={ans.top_coverage} latency_ms={ans.latency_ms}]")
        return 0
    if args.command == "eval":
        golden = load_golden(args.golden)
        metrics = run_eval(index, golden)
        print(format_report(metrics))
        if args.ablation:
            print("\nAblation (in-corpus):")
            for name, vals in ablation(index, golden).items():
                print(f"  {name:<12} Recall@1={vals['recall_at_1']:.3f} "
                      f"Recall@3={vals['recall_at_3']:.3f}")
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(metrics, indent=2) + "\n")
        print(f"\nWrote {out}")
        if metrics["recall_at_3"] < args.min_recall:
            print(f"FAIL: Recall@3 {metrics['recall_at_3']:.3f} < {args.min_recall}")
            return 1
        if metrics["refusal_accuracy"] < args.min_refusal:
            print(f"FAIL: refusal accuracy {metrics['refusal_accuracy']:.3f} "
                  f"< {args.min_refusal}")
            return 1
        return 0
    if args.command == "serve":
        serve(index, host=args.host, port=args.port)
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
