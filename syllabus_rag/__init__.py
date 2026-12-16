"""syllabus-rag: citation-grounded, refusal-aware Q&A over Semester 1 syllabus topics."""
from .answer import Answer, answer_question
from .corpus import load_chunks, load_index
from .retrieval import Chunk, HybridIndex, ScoredChunk, tokenize

__version__ = "0.1.0"
__all__ = ["Answer", "answer_question", "load_chunks", "load_index",
           "Chunk", "HybridIndex", "ScoredChunk", "tokenize", "__version__"]
