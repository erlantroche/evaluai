"""SQLite persistence: verified-question cache, generation log (metrics) and reports."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from evaluai.schemas import Question, VerifiedQuestion

LogStatus = Literal["accepted", "discarded", "error"]

SCHEMA = """
CREATE TABLE IF NOT EXISTS questions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    difficulty INTEGER NOT NULL,
    payload TEXT NOT NULL,
    generator_model TEXT NOT NULL DEFAULT '',
    verifier_model TEXT NOT NULL DEFAULT '',
    math_check TEXT NOT NULL DEFAULT 'skipped',
    source TEXT NOT NULL DEFAULT 'generated',
    reports INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_questions_topic ON questions (topic, difficulty);

CREATE TABLE IF NOT EXISTS generation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    difficulty INTEGER NOT NULL,
    status TEXT NOT NULL,
    reason TEXT NOT NULL DEFAULT '',
    api_calls INTEGER NOT NULL DEFAULT 0,
    seconds REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS reports (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    question_id INTEGER NOT NULL REFERENCES questions (id),
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


@dataclass(frozen=True)
class Metrics:
    accepted: int = 0
    discarded: int = 0
    errors: int = 0
    api_calls: int = 0
    seconds: float = 0.0
    discard_reasons: dict[str, int] = field(default_factory=dict)

    @property
    def discard_rate(self) -> float:
        """Share of generated questions rejected (by the Verifier, sympy or validation)."""
        total = self.accepted + self.discarded
        return self.discarded / total if total else 0.0

    @property
    def calls_per_question(self) -> float:
        return self.api_calls / self.accepted if self.accepted else 0.0

    @property
    def seconds_per_question(self) -> float:
        return self.seconds / self.accepted if self.accepted else 0.0


class Database:
    """Thin wrapper over sqlite3. Safe to share across Streamlit threads."""

    def __init__(self, path: str | Path = ":memory:") -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock, self._conn:
            self._conn.executescript(SCHEMA)

    def close(self) -> None:
        self._conn.close()

    # --- questions -------------------------------------------------------
    def save_question(self, item: VerifiedQuestion) -> int:
        q = item.question
        with self._lock, self._conn:
            cur = self._conn.execute(
                "INSERT INTO questions (topic, difficulty, payload, generator_model,"
                " verifier_model, math_check, source) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (
                    q.topic,
                    q.difficulty,
                    q.model_dump_json(),
                    item.generator_model,
                    item.verifier_model,
                    item.math_check,
                    item.source,
                ),
            )
        return int(cur.lastrowid)

    def get_question(self, question_id: int) -> VerifiedQuestion | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM questions WHERE id = ?", (question_id,)
            ).fetchone()
        return _row_to_question(row) if row else None

    def cached_question(
        self, topic: str, difficulty: int, exclude_ids: Iterable[int] = ()
    ) -> VerifiedQuestion | None:
        """A random unreported verified question the student has not seen yet."""
        excluded = list(exclude_ids)
        not_in = f" AND id NOT IN ({','.join('?' * len(excluded))})" if excluded else ""
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM questions WHERE topic = ? AND difficulty = ? AND reports = 0"
                f"{not_in} ORDER BY RANDOM() LIMIT 1",
                (topic, difficulty, *excluded),
            ).fetchone()
        return _row_to_question(row) if row else None

    def count_questions(self) -> int:
        with self._lock:
            return int(self._conn.execute("SELECT COUNT(*) FROM questions").fetchone()[0])

    def report_question(self, question_id: int, reason: str = "") -> None:
        """Student flagged the question as wrong: hide it from the cache."""
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO reports (question_id, reason) VALUES (?, ?)",
                (question_id, reason[:500]),
            )
            self._conn.execute(
                "UPDATE questions SET reports = reports + 1 WHERE id = ?", (question_id,)
            )

    # --- metrics ---------------------------------------------------------
    def log_generation(
        self,
        *,
        topic: str,
        difficulty: int,
        status: LogStatus,
        reason: str = "",
        api_calls: int = 0,
        seconds: float = 0.0,
    ) -> None:
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO generation_log (topic, difficulty, status, reason, api_calls,"
                " seconds) VALUES (?, ?, ?, ?, ?, ?)",
                (topic, difficulty, status, reason, api_calls, seconds),
            )

    def metrics(self) -> Metrics:
        with self._lock:
            rows = self._conn.execute(
                "SELECT status, reason, COUNT(*) AS n, SUM(api_calls) AS calls,"
                " SUM(seconds) AS secs FROM generation_log GROUP BY status, reason"
            ).fetchall()
        counts = {"accepted": 0, "discarded": 0, "error": 0}
        reasons: dict[str, int] = {}
        calls, secs = 0, 0.0
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + row["n"]
            calls += row["calls"] or 0
            secs += row["secs"] or 0.0
            if row["status"] == "discarded":
                reasons[row["reason"]] = reasons.get(row["reason"], 0) + row["n"]
        return Metrics(
            accepted=counts["accepted"],
            discarded=counts["discarded"],
            errors=counts["error"],
            api_calls=calls,
            seconds=secs,
            discard_reasons=reasons,
        )


def _row_to_question(row: sqlite3.Row) -> VerifiedQuestion:
    return VerifiedQuestion(
        id=row["id"],
        question=Question.model_validate_json(row["payload"]),
        generator_model=row["generator_model"],
        verifier_model=row["verifier_model"],
        math_check=row["math_check"],
        source=row["source"],
    )
