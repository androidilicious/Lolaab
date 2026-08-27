"""Local dictation history (SQLite in %APPDATA%/Lolaab)."""
from __future__ import annotations

import sqlite3
import threading
import time

from .config import DATA_DIR

_DB = DATA_DIR / "history.db"


class History:
    def __init__(self):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(_DB, check_same_thread=False)
        self._conn.execute(
            """CREATE TABLE IF NOT EXISTS dictations (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                ts REAL NOT NULL,
                raw TEXT NOT NULL,
                clean TEXT NOT NULL,
                app TEXT, profile TEXT, mode TEXT,
                stt_ms INTEGER, polish_ms INTEGER, audio_s REAL
            )"""
        )
        self._conn.commit()

    def add(self, raw: str, clean: str, app: str, profile: str, mode: str,
            stt_ms: int, polish_ms: int, audio_s: float) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO dictations (ts, raw, clean, app, profile, mode, stt_ms, polish_ms, audio_s)"
                " VALUES (?,?,?,?,?,?,?,?,?)",
                (time.time(), raw, clean, app, profile, mode, stt_ms, polish_ms, audio_s),
            )
            self._conn.commit()

    def last(self, n: int = 1) -> list[tuple]:
        with self._lock:
            cur = self._conn.execute(
                "SELECT ts, raw, clean, app, profile FROM dictations ORDER BY id DESC LIMIT ?", (n,)
            )
            return cur.fetchall()
