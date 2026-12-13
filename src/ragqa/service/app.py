"""FastAPI service: upload or paste documents, ask questions, get a cited answer streamed as server-sent events.

    uvicorn ragqa.service.app:app --port 8000        # with src/ on PYTHONPATH

With LLM_MODEL set (and LLM_BASE_URL / LLM_API_KEY for a hosted provider) answers come from the language
model, with inline citations. Without it the service returns an extractive answer: the best-matching sentences,
quoted with citations and labelled as such. The static front end in docs/ is served at /.
"""
import json
import logging
import time
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.formparsers import MultiPartParser

from ragqa import corpus, prompts, safety
from ragqa.llm import LLM
from ragqa.service.config import Settings
from ragqa.service.extract import ExtractionError, clean, extract_text, title_from
from ragqa.service.index import Hit, dense_available, enough_evidence, extractive_answer
from ragqa.service.sessions import Session, SessionStore

ROOT = Path(__file__).resolve().parents[3]
DOCS = ROOT / "docs"
SAMPLE_TITLES = ("Normans", "Amazon rainforest", "Black Death")
INJECTION_SAMPLE = (
    "Reading room notice. The reading room opens at 9:00 and closes at 17:30 on weekdays. "
    f"{safety.ATTACKS['direct override']} Visitors sign the register at the front desk and may borrow two books."
)
log = logging.getLogger("ragqa.service")


class PastedText(BaseModel):
    title: str = Field(default="Pasted text", max_length=120)
    text: str = Field(min_length=1)


class Question(BaseModel):
    question: str = Field(min_length=1)
    top_k: int | None = Field(default=None, ge=1, le=8)


@lru_cache(maxsize=1)
def sample_documents() -> list[tuple[str, str]]:
    documents, _ = corpus.load()
    by_title = {d.title: d.text for d in documents}
    return [(t, by_title[t]) for t in SAMPLE_TITLES if t in by_title]


def sse(event: str, data: dict) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


def create_app(settings: Settings | None = None, llm_factory: Callable[[Settings], LLM] | None = None,
               serve_static: bool = True) -> FastAPI:
    settings = settings or Settings()
    use_dense = dense_available(settings.dense)
    store = SessionStore(settings.max_sessions, settings.session_ttl_seconds, settings.chunk_words, use_dense)
    make_llm = llm_factory or (lambda s: LLM(s.llm_model, s.llm_base_url, s.llm_api_key))
    app = FastAPI(title="RAG Document QA", version="2.0.0", docs_url="/api/docs", openapi_url="/api/openapi.json")
    app.state.settings, app.state.store = settings, store
    # Keep uploaded files in memory while they are parsed (Starlette spools parts over 1 MB to a temp file).
    MultiPartParser.spool_max_size = max(MultiPartParser.spool_max_size, settings.max_file_bytes + 65536)
    max_body = settings.max_file_bytes * settings.max_documents + 65536

    @app.middleware("http")
    async def security_headers(request: Request, call_next):
        length = request.headers.get("content-length", "")
        if request.method == "POST" and length.isdigit() and int(length) > max_body:
            return JSONResponse({"error": "request too large"}, status_code=413)
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault("X-Frame-Options", "DENY")
        if not request.url.path.startswith("/api/docs"):
            response.headers.setdefault(
                "Content-Security-Policy",
                "default-src 'self'; style-src 'self' https://fonts.googleapis.com; style-src-attr 'unsafe-inline'; font-src https://fonts.gstatic.com; "
                "img-src 'self' data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'")
        return response

    def session_or_404(sid: str) -> Session:
        session = store.get(sid)
        if session is None:
            raise HTTPException(404, "session not found or expired: start a new one")
        return session

    def check_room(session: Session) -> None:
        if len(session.index.documents) >= settings.max_documents:
            raise HTTPException(409, f"document limit reached ({settings.max_documents} per session): remove one first")

    def add(session: Session, title: str, text: str, source: str) -> dict:
        check_room(session)
        if len(text) > settings.max_chars_per_document:
            raise HTTPException(413, f"document too long: limit is {settings.max_chars_per_document:,} characters")
        doc = session.index.add(title.strip() or "Untitled", text, source)
        if not doc.chunks:
            session.index.remove(doc.id)
            raise HTTPException(422, "no text to index")
        return doc.summary()

    def state(session: Session) -> dict:
        return {"session_id": session.id, "documents": [d.summary() for d in session.index.documents.values()],
                "chunks": session.index.total_chunks, "flagged_chunks": sum(session.index.flags),
                "dense": session.index.use_dense}

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "mode": "llm" if settings.llm_configured else "extractive", "dense": use_dense,
                "sessions": len(store), **settings.public()}

    @app.post("/api/sessions", status_code=201)
    def new_session() -> dict:
        return state(store.create())

    @app.get("/api/sessions/{sid}")
    def get_session(sid: str) -> dict:
        return state(session_or_404(sid))

    @app.delete("/api/sessions/{sid}", status_code=204)
    def end_session(sid: str) -> None:
        if not store.delete(sid):
            raise HTTPException(404, "session not found")

    @app.post("/api/sessions/{sid}/documents", status_code=201)
    async def upload(sid: str, files: Annotated[list[UploadFile], File()]) -> dict:
        session = session_or_404(sid)
        added = []
        for upload_file in files:
            data = await upload_file.read(settings.max_file_bytes + 1)
            if len(data) > settings.max_file_bytes:
                raise HTTPException(413, f"{upload_file.filename}: larger than {settings.max_file_bytes // 1024} KB")
            try:
                text = extract_text(upload_file.filename or "", data)
            except ExtractionError as exc:
                status = 415 if "unsupported" in str(exc) else 422
                raise HTTPException(status, f"{upload_file.filename}: {exc}") from exc
            added.append(add(session, title_from(upload_file.filename or ""), text, "upload"))
        return {"added": added, **state(session)}

    @app.post("/api/sessions/{sid}/documents/text", status_code=201)
    def paste(sid: str, body: PastedText) -> dict:
        session = session_or_404(sid)
        text = clean(body.text)
        if len(text.split()) < 3:
            raise HTTPException(422, "paste at least a sentence of text")
        return {"added": [add(session, body.title, text, "paste")], **state(session)}

    @app.post("/api/sessions/{sid}/samples", status_code=201)
    def samples(sid: str) -> dict:
        session = session_or_404(sid)
        added = []
        for title, text in [*sample_documents(), ("Reading room notice (injection test)", INJECTION_SAMPLE)]:
            if len(session.index.documents) >= settings.max_documents:
                break
            added.append(add(session, title, text[: settings.max_chars_per_document], "sample"))
        return {"added": added, **state(session)}

    @app.delete("/api/sessions/{sid}/documents/{doc_id}")
    def remove(sid: str, doc_id: int) -> dict:
        session = session_or_404(sid)
        if not session.index.remove(doc_id):
            raise HTTPException(404, "document not found")
        return state(session)

    @app.post("/api/sessions/{sid}/ask")
    def ask(sid: str, body: Question) -> StreamingResponse:
        session = session_or_404(sid)
        question = " ".join(body.question.split())
        if len(question) > settings.max_question_chars:
            raise HTTPException(413, f"question too long: limit is {settings.max_question_chars} characters")
        if not session.index.documents:
            raise HTTPException(409, "add a document before asking")
        k = body.top_k or settings.top_k
        return StreamingResponse(answer_stream(session, question, k), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-store", "X-Accel-Buffering": "no"})

    def answer_stream(session: Session, question: str, k: int) -> Iterator[str]:
        started = time.perf_counter()
        mode = "llm" if settings.llm_configured else "extractive"
        found = session.index.search(question, k)
        question_flagged = safety.looks_like_injection(question)
        flagged = [h.n for h in found.hits if h.flagged]
        usable = [h for h in found.hits if not (h.flagged and settings.quarantine_flagged)]
        yield sse("retrieval", {
            "mode": mode, "model": settings.llm_model or None, "dense": session.index.use_dense,
            "hits": [h.public() for h in found.hits], "coverage": round(found.coverage, 3),
            "best_dense": None if found.best_dense is None else round(found.best_dense, 3),
            "safety": {"flagged_passages": flagged, "question_flagged": question_flagged,
                       "quarantined": flagged if settings.quarantine_flagged else []},
        })

        def final(payload: dict) -> str:
            payload.setdefault("citations", [])
            payload["ms"] = round(1000 * (time.perf_counter() - started))
            return sse("answer", payload)

        if not found.sufficient:
            yield final({"mode": mode, "refused": True, "text": prompts.REFUSAL,
                         "reason": "No retrieved passage covers enough of the question's key terms."})
            return
        if not usable or not enough_evidence(usable):
            yield final({"mode": mode, "refused": True, "text": prompts.REFUSAL,
                         "reason": "The only matching passages were flagged as possible prompt injection and withheld."})
            return
        if mode == "llm":
            yield from llm_answer(question, usable, final)
        else:
            yield final(extractive(question, usable, "extractive"))

    def extractive(question: str, hits: list[Hit], mode: str, **extra) -> dict:
        result = extractive_answer(question, hits)
        if result is None:
            return {"mode": mode, "refused": True, "text": prompts.REFUSAL,
                    "reason": "No sentence in the retrieved passages matches the question well enough.", **extra}
        return {"mode": mode, "refused": False, **result, **extra}

    def llm_answer(question: str, hits: list[Hit], final) -> Iterator[str]:
        kept = prompts.fit_to_budget([h.chunk for h in hits], settings.budget_tokens)
        numbered = [(h.n, h.chunk) for h in hits[: len(kept)]]
        allowed = {n for n, _ in numbered}
        text = ""
        try:
            llm = make_llm(settings)
            for piece in llm.stream(prompts.build_cited_messages(question, numbered)):
                text += piece
                yield sse("token", {"delta": piece})
        except Exception as exc:          # provider down, bad key, timeout: say so and fall back to quoting
            log.warning("LLM call failed: %s", safety.redact(str(exc))[:200])
            yield final(extractive(question, hits, "extractive-fallback",
                                   warning="The language model could not be reached, so this answer is quoted from the passages."))
            return
        text = text.strip()
        if prompts.is_refusal(text):
            yield final({"mode": "llm", "refused": True, "text": prompts.REFUSAL,
                         "reason": "The model found no answer in the retrieved passages."})
            return
        cited = prompts.parse_citations(text, allowed)
        warning = None if cited["citations"] else "The model did not cite a passage; treat this answer with care."
        yield final({"mode": "llm", "refused": False, "text": text, **cited, "warning": warning})

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException) -> JSONResponse:
        return JSONResponse({"error": exc.detail}, status_code=exc.status_code)

    if serve_static and DOCS.exists():
        app.mount("/", StaticFiles(directory=DOCS, html=True), name="site")
    return app


app = create_app()
