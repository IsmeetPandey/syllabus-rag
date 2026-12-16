"""Corpus loading and validation."""
from __future__ import annotations

import json
from importlib import resources
from pathlib import Path

from .retrieval import Chunk, HybridIndex

REQUIRED = {"id", "subject", "module", "topic", "text", "source_label"}
SUBJECTS = ["Maths-I", "Physics-I", "Chemistry-I", "Mechanics", "BEEE", "PCE"]


def load_chunks(path: str | Path | None = None) -> list[Chunk]:
    if path is None:
        raw = resources.files("syllabus_rag.data").joinpath("corpus.json").read_text("utf-8")
        records = json.loads(raw)
    else:
        records = json.loads(Path(path).read_text("utf-8"))
    chunks = []
    for rec in records:
        missing = REQUIRED - rec.keys()
        if missing:
            raise ValueError(f"corpus record {rec.get('id', '?')} missing {sorted(missing)}")
        if not (1 <= int(rec["module"]) <= 6):
            raise ValueError(f"corpus record {rec['id']} has module outside 1-6")
        chunks.append(Chunk(id=rec["id"], subject=rec["subject"],
                            module=int(rec["module"]), topic=rec["topic"],
                            text=rec["text"], source_label=rec["source_label"]))
    return chunks


def load_index(path: str | Path | None = None) -> HybridIndex:
    return HybridIndex(load_chunks(path))
