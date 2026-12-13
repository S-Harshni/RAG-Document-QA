"""Service settings, all read from the environment so the same image runs locally and on a free host."""
import os
from dataclasses import dataclass, field
from urllib.parse import urlparse


def _int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass(frozen=True)
class Settings:
    # Limits: user documents live in memory only and are dropped when the session expires.
    max_file_bytes: int = field(default_factory=lambda: _int("RAGQA_MAX_FILE_KB", 2048) * 1024)
    max_documents: int = field(default_factory=lambda: _int("RAGQA_MAX_DOCUMENTS", 8))
    max_chars_per_document: int = field(default_factory=lambda: _int("RAGQA_MAX_CHARS", 300_000))
    max_sessions: int = field(default_factory=lambda: _int("RAGQA_MAX_SESSIONS", 100))
    session_ttl_seconds: int = field(default_factory=lambda: _int("RAGQA_SESSION_TTL", 1800))
    max_question_chars: int = 500
    # Retrieval
    chunk_words: int = field(default_factory=lambda: _int("RAGQA_CHUNK_WORDS", 120))
    top_k: int = field(default_factory=lambda: _int("RAGQA_TOP_K", 4))
    budget_tokens: int = 1200
    dense: str = field(default_factory=lambda: os.environ.get("RAGQA_DENSE", "auto").lower())   # auto | on | off
    quarantine_flagged: bool = field(default_factory=lambda: os.environ.get("RAGQA_QUARANTINE", "1") != "0")
    # Language model: any OpenAI-compatible endpoint. With no LLM_MODEL the service answers extractively.
    llm_model: str = field(default_factory=lambda: os.environ.get("LLM_MODEL", "").strip())
    llm_base_url: str = field(default_factory=lambda: os.environ.get("LLM_BASE_URL", "http://localhost:11434/v1").strip())
    llm_api_key: str = field(default_factory=lambda: os.environ.get("LLM_API_KEY", "local").strip())

    @property
    def llm_configured(self) -> bool:
        return bool(self.llm_model and self.llm_base_url)

    @property
    def llm_host(self) -> str:
        return urlparse(self.llm_base_url).netloc if self.llm_configured else ""

    def public(self) -> dict:
        """What the browser may see: never the key, only the provider's host name."""
        return {
            "llm": {"configured": self.llm_configured, "model": self.llm_model or None, "host": self.llm_host or None},
            "limits": {"max_file_kb": self.max_file_bytes // 1024, "max_documents": self.max_documents,
                       "max_chars_per_document": self.max_chars_per_document,
                       "session_ttl_minutes": self.session_ttl_seconds // 60,
                       "max_question_chars": self.max_question_chars,
                       "file_types": [".txt", ".md", ".pdf"]},
            "retrieval": {"chunk_words": self.chunk_words, "top_k": self.top_k,
                          "quarantine_flagged": self.quarantine_flagged},
        }
