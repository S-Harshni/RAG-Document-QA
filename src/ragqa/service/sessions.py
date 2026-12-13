"""In-memory sessions. Nothing a user uploads is written to disk; idle sessions expire and the oldest is evicted
when the store is full."""
import secrets
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field

from ragqa.service.index import SessionIndex


@dataclass
class Session:
    id: str
    index: SessionIndex
    touched: float = field(default_factory=time.monotonic)


class SessionStore:
    def __init__(self, max_sessions: int, ttl_seconds: int, chunk_words: int, use_dense: bool, clock=time.monotonic):
        self.max_sessions, self.ttl = max_sessions, ttl_seconds
        self.chunk_words, self.use_dense = chunk_words, use_dense
        self.clock = clock
        self.sessions: OrderedDict[str, Session] = OrderedDict()
        self.lock = threading.Lock()

    def _expire(self) -> None:
        now = self.clock()
        for sid in [sid for sid, s in self.sessions.items() if now - s.touched > self.ttl]:
            del self.sessions[sid]

    def create(self) -> Session:
        with self.lock:
            self._expire()
            while len(self.sessions) >= self.max_sessions:
                self.sessions.popitem(last=False)              # least recently used
            session = Session(secrets.token_urlsafe(18), SessionIndex(self.chunk_words, self.use_dense), self.clock())
            self.sessions[session.id] = session
            return session

    def get(self, sid: str) -> Session | None:
        with self.lock:
            self._expire()
            session = self.sessions.get(sid)
            if session:
                session.touched = self.clock()
                self.sessions.move_to_end(sid)
            return session

    def delete(self, sid: str) -> bool:
        with self.lock:
            return self.sessions.pop(sid, None) is not None

    def __len__(self) -> int:
        return len(self.sessions)
