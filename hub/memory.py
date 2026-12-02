"""Lightweight SQLite memory store for LocalJarvis.

Stores ONLY clean text history (never raw audio blobs) plus distilled long-term facts.
Supports interruption truncation so partial spoken replies keep context accurate.
"""

from __future__ import annotations

import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path


@dataclass
class ChatMessage:
    id: int
    role: str  # "user" | "model"
    content: str
    interrupted: bool
    created_at: float


@dataclass
class MemoryFact:
    id: int
    fact: str
    created_at: float


class MemoryStore:
    def __init__(self, db_path: Path, session_id: str = "default") -> None:
        self.db_path = db_path
        self.session_id = session_id
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                PRAGMA journal_mode=WAL;
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    interrupted INTEGER NOT NULL DEFAULT 0,
                    created_at REAL NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);

                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    fact TEXT NOT NULL UNIQUE,
                    created_at REAL NOT NULL
                );
                """
            )
            self._conn.commit()

    def add_message(self, role: str, content: str, interrupted: bool = False) -> int:
        content = content.strip()
        if not content:
            return -1
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO messages (session_id, role, content, interrupted, created_at) "
                "VALUES (?, ?, ?, ?, ?)",
                (self.session_id, role, content, 1 if interrupted else 0, time.time()),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def mark_message_interrupted(self, message_id: int, spoken_text: str) -> None:
        """Replace a model message with only the portion actually spoken before barge-in."""
        if message_id <= 0:
            return
        trimmed = spoken_text.strip()
        content = f"{trimmed}……（被用户打断）" if trimmed else "（刚开始回答即被用户打断）"
        with self._lock:
            self._conn.execute(
                "UPDATE messages SET content = ?, interrupted = 1 WHERE id = ?",
                (content, message_id),
            )
            self._conn.commit()

    def get_recent_messages(self, max_turns: int = 12) -> list[ChatMessage]:
        limit = max(2, max_turns * 2)
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, role, content, interrupted, created_at FROM messages "
                "WHERE session_id = ? ORDER BY id DESC LIMIT ?",
                (self.session_id, limit),
            ).fetchall()
        rows.reverse()
        return [
            ChatMessage(
                id=r["id"],
                role=r["role"],
                content=r["content"],
                interrupted=bool(r["interrupted"]),
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def count_messages(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS cnt FROM messages WHERE session_id = ?",
                (self.session_id,),
            ).fetchone()
            return int(row["cnt"]) if row else 0

    def add_memory(self, fact: str) -> bool:
        fact = fact.strip()
        if not fact:
            return False
        with self._lock:
            try:
                self._conn.execute(
                    "INSERT OR IGNORE INTO memories (fact, created_at) VALUES (?, ?)",
                    (fact, time.time()),
                )
                self._conn.commit()
                return True
            except sqlite3.Error:
                return False

    def get_memories(self, limit: int = 20) -> list[MemoryFact]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, fact, created_at FROM memories ORDER BY id DESC LIMIT ?",
                (limit,),
            ).fetchall()
        rows.reverse()
        return [MemoryFact(id=r["id"], fact=r["fact"], created_at=r["created_at"]) for r in rows]

    def clear_messages(self) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM messages WHERE session_id = ?", (self.session_id,))
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()
