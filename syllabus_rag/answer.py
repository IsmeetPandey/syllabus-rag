"""Extractive, citation-grounded answering with a calibrated refusal gate.

No generative model is involved: every sentence in an answer is copied from a
retrieved corpus chunk and carries that chunk's citation. If the best chunk is
too weak a match, the system refuses instead of guessing.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass

from .retrieval import HybridIndex, tokenize

# Calibrated on the golden set in syllabus_rag/data/golden.json (see README
# "Refusal calibration" for the measured distributions; recomputed whenever
# the golden set changes). Out-of-corpus near-misses ("solar system",
# "operating system kernel", "Laplace transform") reach cosine ~0.31 but
# coverage <= 0.33, and one-word coincidences ("photosynthesis equation"
# matching only "equation") match a single term of a multi-term query. The
# gate therefore requires cosine + coverage + matched terms together.
# Exception: a single-term query that exactly names a topic ("Zener",
# "SQ5R", "biodiesel", cosine 0.34-0.45, term in the chunk topic) is the
# most natural student query and must answer; ambiguous single terms
# ("current", cosine 0.17, not a topic term) still refuse.
MIN_COSINE = 0.22
MIN_COVERAGE = 0.34
MIN_MATCHED_TERMS = 2
SINGLE_TERM_MIN_COSINE = 0.30
# Scope guard: commerce/career intent is never syllabus content, even when the
# topic words match ("green chemistry jobs salary" -> refuse, don't summarise
# green chemistry). Deliberately excludes "sales"/"course" (sales letter is a
# PCE topic; "BEEE course topics" is a legitimate query).
OUT_OF_SCOPE_TERMS = frozenset(
    "price salary job jobs fee fees cost buy purchase admission hostel "
    "placement discount coupon rent".split())

REFUSAL = ("I can't answer that from the Semester 1 syllabus corpus I have. "
           "Try asking about a Sem-1 topic (Maths-I, Physics-I, Chemistry-I, "
           "Mechanics, BEEE or PCE), or check the official syllabus.")


@dataclass
class Answer:
    question: str
    refused: bool
    answer: str
    citations: list[dict]
    top_score: float          # TF-IDF cosine of the best chunk
    top_coverage: float       # fraction of query terms in the best chunk
    latency_ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def _best_sentences(text: str, query: str, limit: int = 2) -> list[str]:
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
    qterms = set(tokenize(query))
    overlap = [len(qterms & set(tokenize(s))) for s in sentences]
    best = max(overlap, default=0)
    if best == 0:
        return sentences[:1]
    # Keep only sentences at least half as relevant as the best one (stops a
    # stray BLDC sentence riding along on a single-phase-motor answer), in
    # original corpus order.
    chosen = [s for s, o in zip(sentences, overlap) if o >= max(1, (best + 1) // 2)]
    return chosen[:limit]


def answer_question(index: HybridIndex, question: str, *, top_k: int = 3,
                    subject: str | None = None, module: int | None = None) -> Answer:
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ValueError("top_k must be a positive integer")
    results = index.search(question, top_k=top_k,
                           subject=subject, module=module)
    if not results:
        return Answer(question, True, REFUSAL, [], 0.0, 0.0)
    top = results[0]
    coverage = index.query_coverage(question, top.chunk.id)
    qterms = set(tokenize(question))
    if qterms & OUT_OF_SCOPE_TERMS:
        return Answer(question, True, REFUSAL, [],
                      round(top.cosine_score, 4), round(coverage, 4))
    matched = len(index.matched_terms(question, top.chunk.id))
    single_term_topic = (
        len(qterms) == 1 and matched == 1
        and top.cosine_score >= SINGLE_TERM_MIN_COSINE
        and qterms <= set(tokenize(top.chunk.topic)))
    if not single_term_topic and (top.cosine_score < MIN_COSINE
            or coverage < MIN_COVERAGE or matched < MIN_MATCHED_TERMS):
        return Answer(question, True, REFUSAL, [],
                      round(top.cosine_score, 4), round(coverage, 4))
    lines, citations = [], []
    for rank, hit in enumerate(results[:top_k]):
        # Secondary citations must clear a relevance floor relative to the
        # top hit AND match >=2 query terms: this drops tangential-
        # acceleration (only "normal" matched) from a matrix answer and the
        # Zener regulator from a transformer answer, while keeping LED in
        # "compare zener diode and LED diode" (cosine ratio 0.70).
        if rank > 0 and (hit.cosine_score < max(MIN_COSINE, 0.65 * top.cosine_score)
                         or len(index.matched_terms(question, hit.chunk.id)) < 2):
            continue
        for sentence in _best_sentences(hit.chunk.text, question):
            lines.append(f"- {sentence} {hit.chunk.citation}")
        citations.append({
            "id": hit.chunk.id, "subject": hit.chunk.subject,
            "module": hit.chunk.module, "topic": hit.chunk.topic,
            "citation": hit.chunk.citation,
            "source_label": hit.chunk.source_label,
            "fused_score": round(hit.fused_score, 5),
            "bm25_score": round(hit.bm25_score, 4),
            "cosine_score": round(hit.cosine_score, 4),
        })
    return Answer(question, False, "\n".join(lines), citations,
                  round(top.cosine_score, 4), round(coverage, 4))
