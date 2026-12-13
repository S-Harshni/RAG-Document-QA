"""One session's documents: chunks, a BM25 index (always) and embeddings (when sentence-transformers is installed).

Retrieval reuses the measured pipeline: the same chunker, the same BM25, reciprocal rank fusion when both
retrievers are available. On top of it sits an evidence gate, so the service can refuse instead of
answering from chunks that do not mention what the question is about.
"""
import re
import threading
from dataclasses import dataclass, field

import numpy as np

from ragqa import retrieval
from ragqa.chunking import Chunk, chunk_document
from ragqa.corpus import Document, tokenize
from ragqa.safety import looks_like_injection

CANDIDATES = 50
MIN_COVERAGE = 0.5        # share of the question's content words that must appear together in one retrieved chunk
MIN_DENSE = 0.45          # ...or the cosine similarity of the closest chunk, when embeddings are available
FILLER = frozenset("tell me explain describe about please give list say says document documents text file "
                   "according does can could would should you your i we our us".split())

_embedder = None
_embedder_lock = threading.Lock()
_dense_state: dict = {"checked": False, "available": False}


def dense_available(mode: str) -> bool:
    """`auto` uses embeddings when sentence-transformers imports; `off` never; `on` always (fails loudly if missing)."""
    if mode == "off":
        return False
    if mode == "on":
        return True
    if not _dense_state["checked"]:
        try:
            import sentence_transformers  # noqa: F401
            _dense_state["available"] = True
        except ImportError:
            _dense_state["available"] = False
        _dense_state["checked"] = True
    return _dense_state["available"]


def embed(texts: list[str]) -> np.ndarray:
    global _embedder
    with _embedder_lock:
        if _embedder is None:
            _embedder = retrieval.Embedder()
    return _embedder(texts)


def stem(word: str) -> str:
    for suffix in ("ing", "ed", "es", "s"):
        if len(word) > 4 and word.endswith(suffix):
            return word[: -len(suffix)]
    return word


def content_terms(text: str) -> set[str]:
    return {stem(t) for t in tokenize(text) if t not in FILLER}


def coverage(terms: set[str], text: str) -> float:
    if not terms:
        return 0.0
    return len(terms & content_terms(text)) / len(terms)


@dataclass
class StoredDocument:
    id: int
    title: str
    text: str
    source: str               # "upload", "paste" or "sample"
    chunks: list[Chunk] = field(default_factory=list)
    vectors: np.ndarray | None = None
    flagged_chunks: int = 0

    def summary(self) -> dict:
        return {"id": self.id, "title": self.title, "source": self.source, "words": len(self.text.split()),
                "chunks": len(self.chunks), "flagged_chunks": self.flagged_chunks}


@dataclass
class Hit:
    n: int                    # passage number shown to the user and the model (1-based)
    chunk: Chunk
    bm25: float
    dense: float | None
    flagged: bool
    coverage: float = 0.0     # share of the question's content words found in this chunk

    def public(self) -> dict:
        return {"n": self.n, "doc_id": self.chunk.doc_id, "title": self.chunk.title, "text": self.chunk.text,
                "bm25": round(self.bm25, 3), "dense": None if self.dense is None else round(self.dense, 3),
                "flagged": self.flagged, "coverage": round(self.coverage, 3)}


@dataclass
class Retrieval:
    hits: list[Hit]
    coverage: float
    best_dense: float | None
    sufficient: bool


class SessionIndex:
    def __init__(self, chunk_words: int = 120, use_dense: bool = False):
        self.chunk_words = chunk_words
        self.use_dense = use_dense
        self.documents: dict[int, StoredDocument] = {}
        self.next_id = 0
        self.chunks: list[Chunk] = []
        self.flags: list[bool] = []
        self.bm25: retrieval.BM25 | None = None
        self.vectors: np.ndarray | None = None
        self.lock = threading.Lock()

    @property
    def total_chunks(self) -> int:
        return len(self.chunks)

    def add(self, title: str, text: str, source: str) -> StoredDocument:
        doc = StoredDocument(self.next_id, title, text, source)
        doc.chunks = chunk_document(Document(doc.id, title, text), self.chunk_words, int(self.chunk_words * 0.2))
        doc.flagged_chunks = sum(looks_like_injection(c.text) for c in doc.chunks)
        if self.use_dense and doc.chunks:
            doc.vectors = embed([f"{c.title}. {c.text}" for c in doc.chunks])
        with self.lock:
            self.next_id += 1
            self.documents[doc.id] = doc
            self._rebuild()
        return doc

    def remove(self, doc_id: int) -> bool:
        with self.lock:
            if self.documents.pop(doc_id, None) is None:
                return False
            self._rebuild()
            return True

    def _rebuild(self) -> None:
        docs = list(self.documents.values())
        # Re-number chunks so ids are positions in the flat list; BM25 is cheap to rebuild at this size.
        self.chunks = [Chunk(i, c.doc_id, c.title, c.text, c.start, c.end)
                       for i, c in enumerate(c for d in docs for c in d.chunks)]
        self.flags = [looks_like_injection(c.text) for c in self.chunks]
        self.bm25 = retrieval.BM25(self.chunks) if self.chunks else None
        if self.use_dense and self.chunks:
            self.vectors = np.vstack([d.vectors for d in docs if d.vectors is not None])
        else:
            self.vectors = None

    def search(self, question: str, k: int) -> Retrieval:
        with self.lock:
            chunks, flags, bm25, vectors = self.chunks, self.flags, self.bm25, self.vectors
        if not chunks or bm25 is None:
            return Retrieval([], 0.0, None, False)
        scores = bm25.scores(question)
        positive = np.flatnonzero(scores > 0)
        keyword = positive[np.argsort(-scores[positive], kind="stable")][:CANDIDATES]
        cosine = None
        if vectors is not None:
            cosine = vectors @ embed([question])[0]
            dense_rank = np.argsort(-cosine, kind="stable")[:CANDIDATES]
            order = retrieval.reciprocal_rank_fusion([keyword, dense_rank], top=k)
        else:
            order = keyword[:k]
        hits = [Hit(n, chunks[int(i)], float(scores[int(i)]), None if cosine is None else float(cosine[int(i)]),
                    flags[int(i)]) for n, i in enumerate(order, start=1)]
        terms = content_terms(question)
        for hit in hits:
            hit.coverage = coverage(terms, f"{hit.chunk.title} {hit.chunk.text}")
        best_cov = max((h.coverage for h in hits), default=0.0)
        best_dense = max((h.dense for h in hits if h.dense is not None), default=None)
        return Retrieval(hits, best_cov, best_dense, enough_evidence(hits))


def enough_evidence(hits: list[Hit]) -> bool:
    """At least one passage shares enough of the question's key words, or is close in embedding space."""
    return any(h.coverage >= MIN_COVERAGE or (h.dense is not None and h.dense >= MIN_DENSE) for h in hits)


SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])|\n+")


def extractive_answer(question: str, hits: list[Hit], max_sentences: int = 2) -> dict | None:
    """The best-matching sentences from the retrieved chunks, each with its passage number. None if nothing fits."""
    terms = content_terms(question)
    if not terms:
        return None
    scored = []
    for rank, hit in enumerate(hits):
        for sentence in SENTENCE.split(hit.chunk.text):
            sentence = sentence.strip()
            words = content_terms(sentence)
            if len(sentence.split()) < 3 or not words:
                continue
            cov = len(terms & words) / len(terms)
            score = cov / (1 + 0.05 * len(words) ** 0.5) - 0.02 * rank
            scored.append((score, cov, hit.n, sentence))
    scored.sort(key=lambda x: -x[0])
    if not scored or scored[0][1] < MIN_COVERAGE:
        return None
    picked = [scored[0]] + [s for s in scored[1:] if s[1] >= MIN_COVERAGE and s[3] != scored[0][3]][: max_sentences - 1]
    text = " ".join(f"{sentence} [{n}]" for _, _, n, sentence in picked)
    return {"text": text, "citations": list(dict.fromkeys(n for _, _, n, _ in picked)),
            "sentences": [{"n": n, "text": sentence} for _, _, n, sentence in picked]}
