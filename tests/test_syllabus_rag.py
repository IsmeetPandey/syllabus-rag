"""Unit tests (stdlib unittest, no dependencies). Run: python -m unittest discover -s tests -v"""
import json
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

from syllabus_rag import answer_question, load_chunks, load_index, tokenize
from syllabus_rag.evaluate import load_golden, run_eval
from syllabus_rag.retrieval import Chunk, HybridIndex
from syllabus_rag.server import make_handler


def chunk(cid, topic, text, subject="Maths-I", module=5):
    return Chunk(cid, subject, module, topic, text, "test fixture")


class TokenizeTests(unittest.TestCase):
    def test_lowercase_punctuation_stopwords(self):
        self.assertEqual(tokenize("What is the Rank of a Matrix?"), ["rank", "matrix"])

    def test_hyphen_and_plural_stemming(self):
        self.assertIn("newton", tokenize("Newton-Raphson"))
        self.assertEqual(tokenize("equations"), tokenize("equation"))

    def test_empty_and_stopword_only(self):
        self.assertEqual(tokenize(""), [])
        self.assertEqual(tokenize("what is the"), [])


class CorpusTests(unittest.TestCase):
    def test_corpus_shape(self):
        chunks = load_chunks()
        self.assertTrue(60 <= len(chunks) <= 90)
        self.assertEqual({c.subject for c in chunks},
                         {"Maths-I", "Physics-I", "Chemistry-I", "Mechanics", "BEEE", "PCE"})
        for subject in {c.subject for c in chunks}:
            self.assertEqual({c.module for c in chunks if c.subject == subject},
                             {1, 2, 3, 4, 5, 6}, subject)
        self.assertEqual(len({c.id for c in chunks}), len(chunks))

    def test_golden_expected_ids_exist(self):
        ids = {c.id for c in load_chunks()}
        for case in load_golden():
            if case["expected_id"]:
                self.assertIn(case["expected_id"], ids, case["question"])


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        self.index = HybridIndex([
            chunk("a", "Rank of matrix", "rank normal form elementary operations identity"),
            chunk("b", "Cooking rice", "boil water rice salt pan steam"),
            chunk("c", "Matrix inverse", "inverse matrix adjoint determinant division"),
        ])

    def test_bm25_and_cosine_rank_relevant_first(self):
        hits = self.index.search("rank normal form matrix")
        self.assertEqual(hits[0].chunk.id, "a")
        self.assertEqual(hits[0].bm25_rank, 1)
        self.assertEqual(hits[0].cosine_rank, 1)
        self.assertGreater(hits[0].bm25_score, 0)
        self.assertTrue(0 < hits[0].cosine_score <= 1)

    def test_fusion_rewards_agreement(self):
        hits = self.index.search("matrix")
        fused = {h.chunk.id: h.fused_score for h in hits}
        # Both rankers see both matrix chunks; fused score beats single-ranker max.
        self.assertGreater(fused["a"], 1 / 61)
        self.assertNotIn("b", fused)

    def test_no_overlap_returns_empty(self):
        self.assertEqual(self.index.search("quantum chromodynamics"), [])

    def test_duplicate_ids_rejected(self):
        with self.assertRaises(ValueError):
            HybridIndex([chunk("x", "T", "one"), chunk("x", "U", "two")])


class FilterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index()

    def test_subject_filter(self):
        hits = self.index.search("voltage current power", subject="BEEE", top_k=10)
        self.assertTrue(hits)
        self.assertTrue(all(h.chunk.subject == "BEEE" for h in hits))

    def test_module_filter(self):
        hits = self.index.search("matrix rank", module=5, top_k=10)
        self.assertTrue(all(h.chunk.module == 5 for h in hits))

    def test_filter_can_exclude_everything(self):
        ans = answer_question(self.index, "rank of a matrix normal form",
                              subject="PCE")
        self.assertTrue(ans.refused)


class AnswerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = load_index()
        cls.ids = {c.id for c in cls.index.chunks}

    def test_citation_integrity_and_grounding(self):
        ans = answer_question(self.index, "How does Newton-Raphson find a root?")
        self.assertFalse(ans.refused)
        self.assertTrue(ans.citations)
        for cit in ans.citations:
            self.assertIn(cit["id"], self.ids)
            self.assertIn(cit["citation"], ans.answer)
            # Extractive: cited sentences come verbatim from the corpus chunk.
            chunk_text = self.index.by_id[cit["id"]].text
            self.assertTrue(any(s.strip("- ").split(" [")[0] in chunk_text
                                for s in ans.answer.splitlines()))

    def test_refusal_out_of_corpus(self):
        for q in ["How do I cook biryani at home?",
                  "explain the solar system planets",
                  "laplace transform inverse properties",
                  "photosynthesis equation in plants"]:
            ans = answer_question(self.index, q)
            self.assertTrue(ans.refused, q)
            self.assertEqual(ans.citations, [])

    def test_no_false_refusal_on_golden_in_corpus(self):
        for case in load_golden():
            if case["expected_id"]:
                self.assertFalse(answer_question(self.index, case["question"]).refused,
                                 case["question"])


class EvalTests(unittest.TestCase):
    def test_eval_metrics_are_sane(self):
        m = run_eval(load_index(), load_golden())
        self.assertEqual(m["golden_total"], m["in_corpus"] + m["out_of_corpus"])
        for key in ["recall_at_1", "recall_at_3", "mrr", "refusal_accuracy"]:
            self.assertTrue(0 <= m[key] <= 1, key)
        self.assertGreaterEqual(m["recall_at_3"], m["recall_at_1"])
        self.assertGreater(m["mean_latency_ms"], 0)


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(load_index()))
        cls.port = cls.server.server_address[1]
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()

    def _get(self, path):
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}") as r:
            return r.status, json.loads(r.read())

    def _post(self, path, payload):
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    def test_health(self):
        status, body = self._get("/health")
        self.assertEqual(status, 200)
        self.assertEqual(body["status"], "ok")
        self.assertGreater(body["corpus_chunks"], 0)

    def test_ask_and_refusal(self):
        status, body = self._post("/ask", {"question": "What is numerical aperture of optical fibre?"})
        self.assertEqual(status, 200)
        self.assertFalse(body["refused"])
        self.assertTrue(body["citations"])
        _, body = self._post("/ask", {"question": "best pizza topping recipe"})
        self.assertTrue(body["refused"])

    def test_ask_validation(self):
        self.assertEqual(self._post("/ask", {})[0], 400)
        self.assertEqual(self._post("/ask", {"question": "rank matrix", "module": 9})[0], 400)

    def test_evals_and_404(self):
        status, body = self._get("/evals")
        self.assertEqual(status, 200)
        self.assertIn("recall_at_3", body)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._get("/nope")
        self.assertEqual(ctx.exception.code, 404)


if __name__ == "__main__":
    unittest.main()


class QAFixTests(unittest.TestCase):
    """Regression tests for the adversarial QA round (QA-syllabus-rag.md)."""

    @classmethod
    def setUpClass(cls):
        cls.index = load_index()

    def test_single_term_exact_topic_answers(self):
        for q in ["Zener", "SQ5R", "biodiesel", "friction"]:
            self.assertFalse(answer_question(self.index, q).refused, q)

    def test_single_term_ambiguous_refuses(self):
        for q in ["current", "cell"]:
            self.assertTrue(answer_question(self.index, q).refused, q)

    def test_natural_hinglish_answers(self):
        cases = {
            "glass jaisa sakht polymer garam hone par rubber jaisa kyun ho jata hai":
                "chemistry-i-m4-glass-transition-and-polymer-properties",
            "bijli wala current transformer me voltage kaise badalta hai":
                "beee-m3-transformer-principle-and-turns-ratio",
            "beam par load aaye to support kitna force dega equilibrium se":
                "mechanics-m3-beam-support-reactions",
        }
        for q, expected in cases.items():
            ans = answer_question(self.index, q)
            self.assertFalse(ans.refused, q)
            self.assertEqual(ans.citations[0]["id"], expected, q)

    def test_hinglish_stopwords(self):
        self.assertEqual(tokenize("transformer me voltage kaise badalta hai"),
                         ["transformer", "voltage", "badalta"])

    def test_out_of_scope_intent_refuses(self):
        for q in ["green chemistry jobs salary", "voltage stabilizer price",
                  "robotics course fees"]:
            self.assertTrue(answer_question(self.index, q).refused, q)
        self.assertFalse(answer_question(self.index, "sales letter format").refused)

    def test_secondary_citation_relevance(self):
        ans = answer_question(self.index, "matrx ka rnk normal form")
        self.assertEqual([c["id"] for c in ans.citations],
                         ["maths-i-m5-rank-of-a-matrix-and-normal-form"])
        ans = answer_question(self.index, "compare zener diode and LED diode")
        self.assertEqual(len(ans.citations), 2)

    def test_top_k_validation(self):
        with self.assertRaises(ValueError):
            answer_question(self.index, "rank matrix", top_k=0)
        with self.assertRaises(ValueError):
            answer_question(self.index, "rank matrix", top_k=-5)

    def test_golden_is_packaged(self):
        golden = load_golden()
        self.assertGreaterEqual(len(golden), 48)


class ApiValidationTests(ApiTests):
    def test_bool_module_and_top_k_rejected(self):
        self.assertEqual(self._post("/ask", {"question": "rank matrix",
                                             "module": True})[0], 400)
        self.assertEqual(self._post("/ask", {"question": "rank matrix",
                                             "top_k": True})[0], 400)
        self.assertEqual(self._post("/ask", {"question": "rank matrix",
                                             "top_k": 0})[0], 400)

    def test_invalid_subject_400_valid_subject_case_insensitive(self):
        self.assertEqual(self._post("/ask", {"question": "rank matrix",
                                             "subject": "maths"})[0], 400)
        status, _ = self._post("/ask", {"question": "rank matrix",
                                        "subject": "maths-i"})
        self.assertEqual(status, 200)

    def test_health_with_query_string_and_trailing_slash(self):
        self.assertEqual(self._get("/health?x=1")[0], 200)
        self.assertEqual(self._get("/health/")[0], 200)
