# syllabus-rag — Citation-Grounded RAG with Refusal + Evals

[![CI](https://github.com/IsmeetPandey/syllabus-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/IsmeetPandey/syllabus-rag/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/)
[![Dependencies: none](https://img.shields.io/badge/dependencies-none%20(stdlib%20only)-brightgreen.svg)](#run-locally)

**Retrieval-augmented generation (RAG) question answering over an
engineering syllabus** — hybrid BM25 + TF-IDF search, answers with
citations to subject + module, and a calibrated refusal gate that says
"I don't know" instead of hallucinating. Retrieval quality is measured
with a public eval harness (Recall@k, MRR, refusal accuracy), not claimed.

Built by Ismeet Pandey (AIML, 1st year). Python 3.12, **standard library
only**: no pip installs, no API keys, nothing to download.

**Demo:** `python3 -m syllabus_rag ask "How does Newton-Raphson find a root?"`
— see [Demo](#demo) and [Evaluation](#evaluation-results-recallk-mrr-refusal-accuracy) below.
**Topics:** RAG · BM25 · TF-IDF · hybrid search · citations · LLM evaluation

## Problem

A student asking "how does Newton-Raphson work?" the night before an exam
needs the exact syllabus topic, cited to subject + module — not a confident
paragraph that might be about a different syllabus, or invented. Generic
chatbots hallucinate module numbers and answer out-of-syllabus questions with
equal confidence. syllabus-rag takes the opposite trade: answers are *extractive*
(sentences copied from the corpus, each with a citation), and when retrieval
is weak it says so instead of guessing.

## Demo

```bash
python3 -m syllabus_rag ask "How does Newton-Raphson find a root?"
```

```
- Newton-Raphson finds a root iteratively using x next equals x minus f of x divided by f dash of x, starting from an initial guess near the root. [Maths-I M6 Newton-Raphson method]

Sources:
  [Maths-I M6 Newton-Raphson method]  id=maths-i-m6-newton-raphson-method  cosine=0.5586

[refused=False top_cosine=0.5586 coverage=1.0 latency_ms=0.579]
```

Out-of-corpus questions are refused, even near-misses that share a word with
the corpus:

```bash
python3 -m syllabus_rag ask "explain the solar system planets"
```

```
I can't answer that from the Semester 1 syllabus corpus I have. Try asking about a Sem-1 topic (Maths-I, Physics-I, Chemistry-I, Mechanics, BEEE or PCE), or check the official syllabus.

[refused=True top_cosine=0.3107 coverage=0.3333 latency_ms=0.29]
```

Filters and JSON output:

```bash
python3 -m syllabus_rag ask "voltage current power" --subject BEEE --module 2
python3 -m syllabus_rag ask "rank of a matrix" --json
make demo        # the two examples above
```

HTTP API (stdlib `http.server`):

```bash
python3 -m syllabus_rag serve --port 8000
curl localhost:8000/health
curl -X POST localhost:8000/ask -H 'Content-Type: application/json' \
     -d '{"question": "What is numerical aperture of an optical fibre?"}'
curl localhost:8000/evals
```

## How it works (architecture)

```mermaid
flowchart LR
    Q[Question] --> T[Tokenize<br/>stopwords + light stemming]
    T --> B[BM25 ranking]
    T --> C[TF-IDF cosine ranking]
    B --> F[Reciprocal-rank fusion<br/>k=60]
    C --> F
    F --> G{Refusal gate<br/>cosine + coverage<br/>+ matched terms}
    G -- weak --> R[Refuse with explanation]
    G -- strong --> A[Extractive answer<br/>sentences + citations]
    CORPUS[(corpus.json<br/>72 chunks, 6 subjects<br/>x 6 modules x 2 topics)] --> B
    CORPUS --> C
    GOLDEN[(syllabus_rag/data/golden.json<br/>54 questions, packaged)] --> E[Eval: Recall@1/3, MRR@5,<br/>refusal accuracy, latency]
    E --> F
```

- **Corpus** (`syllabus_rag/data/corpus.json`): 72 chunks = 6 subjects
  (Maths-I, Physics-I, Chemistry-I, Mechanics, BEEE, PCE) × modules 1–6 ×
  2 topics. Each chunk is `{id, subject, module, topic, text, source_label}`.
  The text is my own one/two-line summary of each syllabus topic — no copied
  notes or textbook text. It is a topic map, not study material.
- **Retrieval** (`syllabus_rag/retrieval.py`): BM25 (k1=1.5, b=0.75) and TF-IDF
  cosine over the same tokenization, fused with reciprocal-rank fusion.
  Topic terms are indexed twice so a query naming the topic wins. Optional
  `subject`/`module` metadata filters restrict candidates before ranking.
- **Answering** (`syllabus_rag/answer.py`): sentences are selected from the top
  chunks by query-term overlap and printed with `[Subject M# Topic]`
  citations. Nothing is generated, so every claim can be traced to a chunk id
  (a test enforces this).
- **API** (`syllabus_rag/server.py`): `GET /health`, `POST /ask`
  (`{question, subject?, module?, top_k?}`), `GET /evals`, with input
  validation and JSON errors.

## Design decisions

- **Extractive, not generative.** A wrong-but-fluent answer is worse than a
  refusal for exam prep. Extraction makes citation integrity testable.
- **Hybrid retrieval.** BM25 rewards exact term matches (formula names,
  "Zener", "SQ5R"); TF-IDF cosine normalises for chunk length and query
  length. RRF fuses ranks without needing score calibration between the two.
  Honest note: on the current golden set each ranker alone also scores
  Recall@1 = 1.000 (see below), so fusion is insurance for a bigger corpus,
  not a measured win yet.
- **Stdlib only.** The whole system — retrieval, CLI, HTTP API, tests, eval —
  runs on a bare Python 3.12. That keeps CI dependency-free and makes every
  line explainable. Embeddings/a vector DB would be the next step only if the
  corpus grows past keyword retrieval (see Limitations).
- **Refusal is a feature with a calibrated gate**, not a prompt instruction.

### Refusal calibration

The gate refuses unless **all three** hold for the top chunk:
TF-IDF cosine ≥ 0.22, query-term coverage ≥ 0.34, and ≥ 2 distinct matched
query terms. Measured on the current 54-question golden set: in-corpus
questions score cosine ≥ 0.343 (min: the single-term query "biodiesel") and
coverage ≥ 0.40 (min: a natural-Hinglish glass-transition question);
out-of-corpus near-misses ("solar system", "operating system kernel",
"Laplace transform") reach cosine 0.311 but coverage ≤ 0.333; one-word
coincidences ("photosynthesis equation" matching only "equation") match a
single term of a multi-term query. The cosine band between groups is narrow
(0.311 vs 0.343) — coverage is what separates them. Cosine alone would have
answered "solar system" from a lead–silver *system* chunk — that failure is
why coverage and matched-terms exist, and it is locked in as a test.
Two deliberate exceptions: a single-term query that exactly names a topic
("Zener" cosine 0.445, "SQ5R" 0.365, "biodiesel" 0.343) answers, while
ambiguous single terms ("current", cosine 0.169) refuse; and commerce/career
intent ("green chemistry jobs salary", "voltage stabilizer price") is
refused by a scope guard even when topic words match.

## Evaluation results (Recall@k, MRR, refusal accuracy)

```bash
python3 -m syllabus_rag eval     # prints the table, writes evals/results.json
```

Measured locally (Python 3.12, this repo, `evals/results.json`):

| Metric | Value |
|---|---|
| Corpus chunks | 72 |
| Golden questions | 54 (42 in-corpus, 12 out-of-corpus) |
| Recall@1 | 1.000 |
| Recall@3 | 1.000 |
| MRR@5 | 1.000 |
| Refusal accuracy (out-of-corpus) | 1.000 |
| False-refusal rate (in-corpus) | 0.000 |
| Mean retrieval latency | ~0.19 ms/query |

**Read these numbers sceptically.** The golden set was written by the same
person who wrote the corpus summaries, the corpus is small (72 chunks with
distinct topics), and several questions share vocabulary with their target
chunk — including deliberately harder cases: natural Hinglish sentences
("glass jaisa sakht polymer garam hone par rubber jaisa kyun ho jata hai",
handled via Hinglish stopwords), single-term topic names ("Zener"), and
synonyms. Off-golden probing by an independent QA pass still found real
failures: typos ("zener diod voltag regulatr"), pure paraphrases with no
shared vocabulary ("dusre ka kaam copy karke apna naam likhna" for
plagiarism), and topic-adjacent questions ("team building retreat
activities" answers with the team-building summary). Those are documented
limitations below, not hidden. A perfect score here means
"no regression on known questions", not "solves retrieval". The meaningful
next step is blind questions written by classmates who haven't seen the
corpus, which I expect to drop Recall@1 below 1.0 — that drop is the point
of having the harness. Ablation on this set (reproduce with
`python3 -m syllabus_rag eval --ablation`): BM25-only, TF-IDF-only and hybrid
all score Recall@1 = 1.000, so the set is currently too easy to separate
rankers. CI gates on the eval: `eval --min-recall 0.9 --min-refusal 0.9`
exits non-zero if Recall@3 or refusal accuracy drops below 0.9.

## What broke / limitations

- **First refusal gate (cosine only) answered out-of-corpus questions.**
  "explain the solar system planets" matched a Chemistry chunk containing
  "system" at cosine 0.31. Fixed with coverage + matched-term requirements;
  the near-miss cases are now in the golden set and tests.
- **Weak filler citations.** Early answers cited a third chunk at cosine
  0.15 just because top-k=3; a QA pass then found tangential-acceleration
  cited for a matrix query (only "normal" matched) and the Zener regulator
  for a transformer query. Now secondary citations must clear cosine ≥
  max(0.22, 0.65 × top score) *and* match ≥ 2 query terms, and cited
  sentences must be at least half as query-relevant as the best sentence in
  their chunk (original order preserved).
- **Keyword retrieval ceiling.** Pure paraphrases with no shared vocabulary
  can fail: "why sky looks colourful on soap bubbles thin layer" is refused
  (top chunk is thin-film interference, coverage 0.14). Embeddings would fix
  this class; they would also add a model dependency and make refusal
  calibration harder. Not yet worth it at 72 chunks.
- **Corpus is summaries, not notes.** Answers tell you *what* the topic is
  and *where* it sits (subject/module); they don't teach derivations or
  numericals. Module mapping follows the Semester 1 syllabus structure; if
  the syllabus changes, `corpus.json` must be updated by hand.
- **No spelling correction.** A badly misspelled keyword ("newtn raphsn")
  matches nothing and is refused rather than guessed.
- **Single-process in-memory index.** Fine at this scale; the API has no
  auth or rate limiting and is meant for local/demo use.

## Optional LLM adapter (not included)

There is deliberately no LLM code in this repo — no dead stub pretending to
be a feature. If a generative layer is added later, the safe shape is:
retrieved chunks + citations go in as context, the model may only rephrase
those sentences, every output sentence must keep its `[Subject M# Topic]`
citation, and the refusal gate above still runs *before* the model is
called. The eval harness would then also need a faithfulness check
(citation ids in the output ⊆ retrieved ids) before any such change ships.

## Run locally

```bash
git clone <this-repo> && cd syllabus-rag
python3 -m syllabus_rag ask "How do I find the rank of a matrix using normal form?"
python3 -m syllabus_rag eval
python3 -m syllabus_rag serve --port 8000
```

Requires Python ≥ 3.12. No dependencies. Optionally `pip install .` provides
an `syllabus-rag` console command; the corpus and golden set ship as package
data, so `syllabus-rag eval` and `GET /evals` work from an installed copy, not
just a repo checkout (verified in a clean venv).

## Tests

```bash
python3 -m unittest discover -s tests -v
```

35 tests covering tokenization/stemming, corpus shape (6 subjects × 6
modules, unique ids), BM25/cosine ranking sanity, RRF fusion, subject/module
filters, citation integrity (every cited id exists and cited sentences are
verbatim from the corpus), refusal on out-of-corpus and near-miss questions,
no false refusals on the golden set, eval metric sanity, the HTTP API
(`/health`, `/ask` validation incl. bool/invalid-subject rejection, `/evals`,
404, query-string handling), single-term topic queries, natural Hinglish,
out-of-scope intent refusal, and secondary-citation relevance. CI
(`.github/workflows/ci.yml`) runs tests + gated eval
(`--min-recall 0.9 --min-refusal 0.9`) on Python 3.12 for every push and
pull request.

## License

MIT — see [LICENSE](LICENSE).
