"""Stdlib HTTP JSON API: GET /health, POST /ask, GET /evals."""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

from .corpus import SUBJECTS

from .answer import answer_question
from .evaluate import load_golden, run_eval
from .retrieval import HybridIndex

MAX_BODY = 16 * 1024


def make_handler(index: HybridIndex):
    class Handler(BaseHTTPRequestHandler):
        server_version = "syllabus-rag/0.1"

        def log_message(self, *args):  # keep stdout clean
            pass

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        @property
        def _route(self) -> str:
            return urlparse(self.path).path.rstrip("/") or "/"

        def do_GET(self):
            if self._route == "/health":
                self._send(200, {"status": "ok", "corpus_chunks": len(index.chunks)})
            elif self._route == "/evals":
                self._send(200, run_eval(index, load_golden()))
            else:
                self._send(404, {"error": "not found", "routes": ["/health", "/ask", "/evals"]})

        def do_POST(self):
            if self._route != "/ask":
                self._send(404, {"error": "not found", "routes": ["/health", "/ask", "/evals"]})
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
            except ValueError:
                length = 0
            if length <= 0 or length > MAX_BODY:
                self._send(400, {"error": "request body must be 1..16384 bytes of JSON"})
                return
            try:
                data = json.loads(self.rfile.read(length))
            except (json.JSONDecodeError, UnicodeDecodeError):
                self._send(400, {"error": "invalid JSON body"})
                return
            question = data.get("question") if isinstance(data, dict) else None
            if not isinstance(question, str) or not question.strip():
                self._send(400, {"error": "'question' must be a non-empty string"})
                return
            module = data.get("module")
            if module is not None and not (isinstance(module, int)
                                           and not isinstance(module, bool)
                                           and 1 <= module <= 6):
                self._send(400, {"error": "'module' must be an integer 1-6"})
                return
            top_k = data.get("top_k", 3)
            if not (isinstance(top_k, int) and not isinstance(top_k, bool)
                    and 1 <= top_k <= 10):
                self._send(400, {"error": "'top_k' must be an integer 1-10"})
                return
            subject = data.get("subject")
            if subject is not None:
                canonical = next((x for x in SUBJECTS
                                  if isinstance(subject, str)
                                  and x.lower() == subject.lower()), None)
                if canonical is None:
                    self._send(400, {"error": f"'subject' must be one of {SUBJECTS}"})
                    return
                subject = canonical
            ans = answer_question(index, question.strip(), top_k=top_k,
                                  subject=subject, module=module)
            self._send(200, ans.to_dict())

    return Handler


def serve(index: HybridIndex, host: str = "127.0.0.1", port: int = 8000) -> None:
    server = ThreadingHTTPServer((host, port), make_handler(index))
    print(f"syllabus-rag API on http://{host}:{port}  (GET /health, POST /ask, GET /evals)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()
