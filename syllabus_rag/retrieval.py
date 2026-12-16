"""Hybrid BM25 + TF-IDF retrieval with reciprocal-rank fusion (stdlib only)."""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")
STOPWORDS = frozenset(
    "a an the and or of to in on for with is are was were be been being what which who whom "
    "how why when where do does did can could should would i you he she it we they me my your "
    "this that these those as at by from into about between explain define describe give tell "
    "please syllabus sem semester subject module topic question answer example examples "
    # Hinglish function words: without these, natural Hinglish sentences blow up
    # the coverage denominator and get refused despite naming the topic.
    "kya hai hain hota hoti hote hone ho kaise kyun kyu kab kahan kaun mein me mai "
    "ka ki ke ko se par pe aur ya jo to bhi nahi nahin batao bataiye samjhao samjha "
    "jaisa jaisi jaise wala wali wale karke apna apni dusre dusra kehlata kehlati "
    "aaye aata aati gaya gayi raha rahi kar karo hoga hogi tha thi jata jati jate ""nikale nikalo nikalna likhna likho padhna seekhna solved solution derive derivation".split()
)


def _stem(word: str) -> str:
    """Very light suffix stripping; enough to match plurals/verb forms."""
    if len(word) > 5 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 6 and word.endswith("ing"):
        return word[:-3]
    if len(word) > 5 and word.endswith("ed"):
        return word[:-2]
    if len(word) > 4 and word.endswith("es"):
        return word[:-2]
    if len(word) > 3 and word.endswith("s") and not word.endswith("ss"):
        return word[:-1]
    return word


def tokenize(text: str) -> list[str]:
    tokens = []
    for raw in _TOKEN.findall(text.lower()):
        for part in raw.replace("-", " ").replace("'", "").split():
            if part not in STOPWORDS and len(part) > 1:
                tokens.append(_stem(part))
    return tokens


@dataclass(frozen=True)
class Chunk:
    id: str
    subject: str
    module: int
    topic: str
    text: str
    source_label: str

    @property
    def citation(self) -> str:
        return f"[{self.subject} M{self.module} {self.topic}]"


@dataclass(frozen=True)
class ScoredChunk:
    chunk: Chunk
    fused_score: float
    bm25_score: float
    cosine_score: float
    bm25_rank: int | None
    cosine_rank: int | None


class HybridIndex:
    """BM25 and TF-IDF-cosine over the same tokenization, fused with RRF."""

    def __init__(self, chunks: list[Chunk], *, rrf_k: int = 60,
                 bm25_k1: float = 1.5, bm25_b: float = 0.75) -> None:
        if not chunks:
            raise ValueError("corpus must not be empty")
        ids = [c.id for c in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("duplicate chunk ids in corpus")
        self.chunks = list(chunks)
        self.by_id = {c.id: c for c in chunks}
        self.rrf_k, self.k1, self.b = rrf_k, bm25_k1, bm25_b
        # Topic terms are repeated once: a query naming the topic should win.
        self._docs = [tokenize(f"{c.topic} {c.topic} {c.subject} {c.text}")
                      for c in self.chunks]
        self._tf = [Counter(d) for d in self._docs]
        self._len = [len(d) for d in self._docs]
        self._avg_len = sum(self._len) / len(self._len)
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(set(doc))
        n = len(self.chunks)
        self._bm25_idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5))
                          for t, d in df.items()}
        self._tfidf_idf = {t: math.log((1 + n) / (1 + d)) + 1.0
                           for t, d in df.items()}
        self._vectors = [self._vector(tf) for tf in self._tf]
        self._norms = [math.sqrt(sum(v * v for v in vec.values())) or 1.0
                       for vec in self._vectors]

    def _vector(self, tf: Counter[str]) -> dict[str, float]:
        return {t: (1 + math.log(c)) * self._tfidf_idf.get(t, 0.0)
                for t, c in tf.items() if t in self._tfidf_idf}

    def _candidates(self, subject: str | None, module: int | None) -> list[int]:
        return [i for i, c in enumerate(self.chunks)
                if (subject is None or c.subject.lower() == subject.lower())
                and (module is None or c.module == module)]

    def _bm25(self, query_terms: list[str], cand: list[int]) -> dict[int, float]:
        scores: dict[int, float] = {}
        for i in cand:
            total = 0.0
            for term in set(query_terms):
                f = self._tf[i].get(term, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self._len[i] / self._avg_len)
                    total += self._bm25_idf.get(term, 0.0) * f * (self.k1 + 1) / denom
            if total > 0:
                scores[i] = total
        return scores

    def _cosine(self, query_terms: list[str], cand: list[int]) -> dict[int, float]:
        qvec = self._vector(Counter(query_terms))
        qnorm = math.sqrt(sum(v * v for v in qvec.values()))
        if qnorm == 0:
            return {}
        scores: dict[int, float] = {}
        for i in cand:
            dot = sum(w * self._vectors[i].get(t, 0.0) for t, w in qvec.items())
            if dot > 0:
                scores[i] = dot / (qnorm * self._norms[i])
        return scores

    @staticmethod
    def _ranks(scores: dict[int, float]) -> dict[int, int]:
        ordered = sorted(scores, key=lambda i: (-scores[i], i))
        return {i: rank + 1 for rank, i in enumerate(ordered)}

    def search(self, query: str, *, top_k: int = 5, subject: str | None = None,
               module: int | None = None) -> list[ScoredChunk]:
        terms = tokenize(query)
        if not terms or top_k < 1:
            return []
        cand = self._candidates(subject, module)
        bm25, cosine = self._bm25(terms, cand), self._cosine(terms, cand)
        bm25_rank, cosine_rank = self._ranks(bm25), self._ranks(cosine)
        fused: dict[int, float] = {}
        for ranks in (bm25_rank, cosine_rank):
            for i, rank in ranks.items():
                fused[i] = fused.get(i, 0.0) + 1.0 / (self.rrf_k + rank)
        ordered = sorted(fused, key=lambda i: (-fused[i], -cosine.get(i, 0.0), i))
        return [ScoredChunk(self.chunks[i], fused[i], bm25.get(i, 0.0),
                            cosine.get(i, 0.0), bm25_rank.get(i), cosine_rank.get(i))
                for i in ordered[:top_k]]

    def query_coverage(self, query: str, chunk_id: str) -> float:
        """Fraction of distinct query terms present in the chunk (0..1)."""
        terms = set(tokenize(query))
        if not terms:
            return 0.0
        if chunk_id not in self.by_id:
            raise KeyError(f"unknown chunk id: {chunk_id}")
        i = next(idx for idx, c in enumerate(self.chunks) if c.id == chunk_id)
        return len(terms & set(self._docs[i])) / len(terms)

    def matched_terms(self, query: str, chunk_id: str) -> set[str]:
        if chunk_id not in self.by_id:
            raise KeyError(f"unknown chunk id: {chunk_id}")
        i = next(idx for idx, c in enumerate(self.chunks) if c.id == chunk_id)
        return set(tokenize(query)) & set(self._docs[i])
