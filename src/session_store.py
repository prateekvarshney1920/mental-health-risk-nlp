"""Privacy-preserving session storage for the trend view (Phase 7).

What is stored, per entry: its position, a timestamp, the risk score, the score band,
whether the band was withheld (abstained) and whether the crisis rule fired.
What is NEVER stored: the text, the category probabilities, any user identifier.

Sessions are identified by a random bearer token that only the client holds. The
database keeps a SHA-256 hash of it, so a copy of the database cannot be used to
read or extend anyone's session. Sessions expire after `ttl_hours` (default 24) and
are purged on every access; a client can delete its session at any time.

SQLite (standard library) is used: one file, no server, enough for a single-machine
prototype. A database decision for production is still open (docs/project-overview.md).
"""

from __future__ import annotations

import hashlib
import secrets
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

MAX_ENTRIES = 200

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    token_hash TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    expires_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS entries (
    token_hash TEXT NOT NULL REFERENCES sessions(token_hash) ON DELETE CASCADE,
    idx INTEGER NOT NULL,
    created_at REAL NOT NULL,
    risk_score REAL NOT NULL CHECK (risk_score >= 0 AND risk_score <= 1),
    score_band TEXT NOT NULL CHECK (score_band IN ('Low', 'Moderate', 'High')),
    abstained INTEGER NOT NULL,
    crisis_flag INTEGER NOT NULL,
    PRIMARY KEY (token_hash, idx)
);
"""


class SessionNotFound(KeyError):
    """Unknown, expired or deleted session token."""


class SessionFull(RuntimeError):
    """The session already holds MAX_ENTRIES entries."""


@dataclass(frozen=True)
class StoredEntry:
    index: int
    created_at: float
    risk_score: float
    score_band: str
    abstained: bool
    crisis_flag: bool


def _hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


class SessionStore:
    def __init__(self, path: str | Path, ttl_hours: float = 24.0, clock=time.time):
        self.path = str(path)
        self.ttl = ttl_hours * 3600
        self.clock = clock
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._memory = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._conn() as c:
            c.executescript(_SCHEMA)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = self._memory or sqlite3.connect(self.path)
        try:
            conn.execute("PRAGMA foreign_keys = ON")
            yield conn
            conn.commit()
        finally:
            if self._memory is None:
                conn.close()

    def purge_expired(self) -> int:
        with self._conn() as c:
            return c.execute("DELETE FROM sessions WHERE expires_at <= ?", (self.clock(),)).rowcount

    def create(self) -> tuple[str, float]:
        """New session: returns (token, expires_at). The token is shown once."""
        self.purge_expired()
        token = secrets.token_urlsafe(32)
        now = self.clock()
        with self._conn() as c:
            c.execute("INSERT INTO sessions VALUES (?, ?, ?)", (_hash(token), now, now + self.ttl))
        return token, now + self.ttl

    def _require(self, c: sqlite3.Connection, token: str) -> str:
        h = _hash(token)
        row = c.execute("SELECT expires_at FROM sessions WHERE token_hash = ?", (h,)).fetchone()
        if row is None or row[0] <= self.clock():
            raise SessionNotFound("Unknown or expired session.")
        return h

    def add(self, token: str, risk_score: float, score_band: str, abstained: bool, crisis_flag: bool) -> StoredEntry:
        self.purge_expired()
        with self._conn() as c:
            h = self._require(c, token)
            n = c.execute("SELECT COUNT(*) FROM entries WHERE token_hash = ?", (h,)).fetchone()[0]
            if n >= MAX_ENTRIES:
                raise SessionFull(f"A session holds at most {MAX_ENTRIES} entries.")
            entry = StoredEntry(n + 1, self.clock(), float(risk_score), score_band, bool(abstained), bool(crisis_flag))
            c.execute("INSERT INTO entries VALUES (?, ?, ?, ?, ?, ?, ?)",
                      (h, entry.index, entry.created_at, entry.risk_score, entry.score_band,
                       int(entry.abstained), int(entry.crisis_flag)))
        return entry

    def entries(self, token: str) -> list[StoredEntry]:
        self.purge_expired()
        with self._conn() as c:
            h = self._require(c, token)
            rows = c.execute("SELECT idx, created_at, risk_score, score_band, abstained, crisis_flag FROM entries "
                             "WHERE token_hash = ? ORDER BY idx", (h,)).fetchall()
        return [StoredEntry(r[0], r[1], r[2], r[3], bool(r[4]), bool(r[5])) for r in rows]

    def delete(self, token: str) -> None:
        with self._conn() as c:
            h = self._require(c, token)
            c.execute("DELETE FROM sessions WHERE token_hash = ?", (h,))
