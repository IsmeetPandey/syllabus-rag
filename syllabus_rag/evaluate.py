"""Golden-set evaluation: Recall@1/3, MRR, refusal accuracy, latency."""
from __future__ import annotations

import json
import time
from importlib import resources
from pathlib import Path

from .answer import answer_question
from .retrieval import HybridIndex

def load_golden(path: str | Path | None = None) -> list[dict]:
    """Golden set ships as package data so installed `eval`/`/evals` work."""
    if path is not None:
        return json.loads(Path(path).read_text("utf-8"))
    raw = resources.files("syllabus_rag.data").joinpath("golden.json").read_text("utf-8")
    return json.loads(raw)


def ablation(index: HybridIndex, golden: list[dict]) -> dict:
    """Recall@1/@3 for BM25-only, TF-IDF-only and hybrid (reproducible)."""
    cases = [g for g in golden if g.get("expected_id")]
    out = {}
    for name, key in [("bm25_only", "bm25_rank"), ("tfidf_only", "cosine_rank"),
                      ("hybrid_rrf", None)]:
        hits1 = hits3 = 0
        for case in cases:
            hits = index.search(case["question"], top_k=10)
            if key:
                ids = [h.chunk.id for h in sorted(
                    (h for h in hits if getattr(h, key) is not None),
                    key=lambda h: getattr(h, key))]
            else:
                ids = [h.chunk.id for h in hits]
            hits1 += ids[:1] == [case["expected_id"]]
            hits3 += case["expected_id"] in ids[:3]
        out[name] = {"recall_at_1": round(hits1 / len(cases), 4),
                     "recall_at_3": round(hits3 / len(cases), 4)}
    return out


def run_eval(index: HybridIndex, golden: list[dict]) -> dict:
    in_corpus = [g for g in golden if g.get("expected_id")]
    out_corpus = [g for g in golden if not g.get("expected_id")]
    hits1 = hits3 = 0
    reciprocal_rank = 0.0
    false_refusals = 0
    latencies: list[float] = []
    failures: list[dict] = []

    for case in in_corpus:
        start = time.perf_counter()
        results = index.search(case["question"], top_k=5,
                               subject=case.get("subject"),
                               module=case.get("module"))
        latencies.append((time.perf_counter() - start) * 1000)
        ans = answer_question(index, case["question"],
                              subject=case.get("subject"), module=case.get("module"))
        ids = [r.chunk.id for r in results]
        if ids[:1] == [case["expected_id"]]:
            hits1 += 1
        if case["expected_id"] in ids[:3]:
            hits3 += 1
        if case["expected_id"] in ids:
            reciprocal_rank += 1.0 / (ids.index(case["expected_id"]) + 1)
        if ans.refused:
            false_refusals += 1
        if ids[:1] != [case["expected_id"]] or ans.refused:
            failures.append({"question": case["question"],
                             "expected_id": case["expected_id"],
                             "got_ids": ids[:3], "refused": ans.refused,
                             "top_cosine": ans.top_score,
                             "top_coverage": ans.top_coverage})

    refused_correctly = 0
    for case in out_corpus:
        start = time.perf_counter()
        ans = answer_question(index, case["question"])
        latencies.append((time.perf_counter() - start) * 1000)
        if ans.refused:
            refused_correctly += 1
        else:
            failures.append({"question": case["question"], "expected_id": None,
                             "got_ids": [c["id"] for c in ans.citations],
                             "refused": False, "top_cosine": ans.top_score,
                             "top_coverage": ans.top_coverage})

    n_in, n_out = len(in_corpus), len(out_corpus)
    return {
        "corpus_chunks": len(index.chunks),
        "golden_total": len(golden),
        "in_corpus": n_in,
        "out_of_corpus": n_out,
        "recall_at_1": round(hits1 / n_in, 4) if n_in else 0.0,
        "recall_at_3": round(hits3 / n_in, 4) if n_in else 0.0,
        "mrr": round(reciprocal_rank / n_in, 4) if n_in else 0.0,
        "refusal_accuracy": round(refused_correctly / n_out, 4) if n_out else 0.0,
        "false_refusal_rate": round(false_refusals / n_in, 4) if n_in else 0.0,
        "mean_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else 0.0,
        "failures": failures,
    }


def format_report(m: dict) -> str:
    rows = [
        ("Corpus chunks", m["corpus_chunks"]),
        ("Golden questions", f"{m['golden_total']} ({m['in_corpus']} in-corpus, {m['out_of_corpus']} out-of-corpus)"),
        ("Recall@1", f"{m['recall_at_1']:.3f}"),
        ("Recall@3", f"{m['recall_at_3']:.3f}"),
        ("MRR@5", f"{m['mrr']:.3f}"),
        ("Refusal accuracy (out-of-corpus)", f"{m['refusal_accuracy']:.3f}"),
        ("False-refusal rate (in-corpus)", f"{m['false_refusal_rate']:.3f}"),
        ("Mean retrieval latency (ms/query)", f"{m['mean_latency_ms']:.3f}"),
    ]
    width = max(len(k) for k, _ in rows)
    lines = ["syllabus-rag evaluation", "=" * (width + 22)]
    lines += [f"{k:<{width}}  {v}" for k, v in rows]
    if m["failures"]:
        lines.append("\nFailures:")
        for f in m["failures"]:
            lines.append(f"  - {f['question']!r} expected={f['expected_id']} "
                         f"got={f['got_ids']} refused={f['refused']} "
                         f"cosine={f['top_cosine']} coverage={f['top_coverage']}")
    else:
        lines.append("\nFailures: none")
    return "\n".join(lines)
