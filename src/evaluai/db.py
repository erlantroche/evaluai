"""SQLite persistence: verified-question cache, students, answers, tutor cache and metrics."""

from __future__ import annotations

import secrets
import sqlite3
import threading
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

from evaluai.schemas import (
    Question,
    Student,
    TutorFeedback,
    Verification,
    VerifiedQuestion,
)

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

CREATE TABLE IF NOT EXISTS students (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    name TEXT NOT NULL,
    target TEXT NOT NULL DEFAULT '',
    exam_date TEXT NOT NULL,
    syllabus TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);

CREATE TABLE IF NOT EXISTS answers (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    student_id INTEGER NOT NULL REFERENCES students (id),
    question_id INTEGER NOT NULL REFERENCES questions (id),
    topic TEXT NOT NULL,
    difficulty INTEGER NOT NULL,
    chosen_option TEXT NOT NULL,
    correct INTEGER NOT NULL,
    error_type TEXT,
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_answers_student ON answers (student_id);

CREATE TABLE IF NOT EXISTS tutor_feedback (
    question_id INTEGER NOT NULL REFERENCES questions (id),
    chosen_option TEXT NOT NULL,
    payload TEXT NOT NULL,
    PRIMARY KEY (question_id, chosen_option)
);
"""

# Columns added after the first release: (table, column, definition).
MIGRATIONS = (
    ("questions", "subtopic", "TEXT NOT NULL DEFAULT ''"),
    ("questions", "verification", "TEXT NOT NULL DEFAULT '{}'"),
    ("students", "token", "TEXT NOT NULL DEFAULT ''"),
)


@dataclass(frozen=True)
class Metrics:
    accepted: int = 0
    discarded: int = 0
    errors: int = 0
    api_calls: int = 0  # accepted and discarded attempts, HTTP retries included
    seconds: float = 0.0
    discard_reasons: dict[str, int] = field(default_factory=dict)
    error_calls: int = 0  # calls lost to API outages or quota, reported separately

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


@dataclass(frozen=True)
class AnswerRecord:
    question_id: int
    topic: str
    difficulty: int
    correct: bool
    error_type: str | None
    created_at: str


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
            for table, column, definition in MIGRATIONS:
                columns = {row["name"] for row in self._conn.execute(f"PRAGMA table_info({table})")}
                if column not in columns:
                    self._conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

    def close(self) -> None:
        self._conn.close()

    def _write(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Cursor:
        with self._lock, self._conn:
            return self._conn.execute(sql, tuple(params))

    def _one(self, sql: str, params: Iterable[Any] = ()) -> sqlite3.Row | None:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchone()

    def _all(self, sql: str, params: Iterable[Any] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._conn.execute(sql, tuple(params)).fetchall()

    # --- questions -------------------------------------------------------
    def save_question(self, item: VerifiedQuestion) -> int:
        q = item.question
        cur = self._write(
            "INSERT INTO questions (topic, difficulty, payload, subtopic, generator_model,"
            " verifier_model, math_check, verification, source)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                q.topic,
                q.difficulty,
                q.model_dump_json(),
                item.subtopic,
                item.generator_model,
                item.verifier_model,
                item.math_check,
                item.verification.model_dump_json(),
                item.source,
            ),
        )
        return int(cur.lastrowid)

    def get_question(self, question_id: int) -> VerifiedQuestion | None:
        row = self._one("SELECT * FROM questions WHERE id = ?", (question_id,))
        return _row_to_question(row) if row else None

    def all_questions(self, *, include_reported: bool = False) -> list[VerifiedQuestion]:
        where = "" if include_reported else " WHERE reports = 0"
        return [
            _row_to_question(r) for r in self._all(f"SELECT * FROM questions{where} ORDER BY id")
        ]

    def has_stem(self, stem: str) -> bool:
        return (
            self._one("SELECT 1 FROM questions WHERE json_extract(payload, '$.stem') = ?", (stem,))
            is not None
        )

    def cached_question(
        self,
        topic: str,
        difficulty: int,
        exclude_ids: Iterable[int] = (),
        *,
        subtopic: str = "",
    ) -> VerifiedQuestion | None:
        """A random unreported verified question not in `exclude_ids`.

        Questions with the same `subtopic` come first when one is given.
        """
        excluded = list(exclude_ids)
        not_in = f" AND id NOT IN ({','.join('?' * len(excluded))})" if excluded else ""
        row = self._one(
            "SELECT * FROM questions WHERE topic = ? AND difficulty = ? AND reports = 0"
            f"{not_in} ORDER BY (subtopic = ?) DESC, RANDOM() LIMIT 1",
            (topic, difficulty, *excluded, subtopic),
        )
        return _row_to_question(row) if row else None

    def count_questions(self) -> int:
        row = self._one("SELECT COUNT(*) FROM questions")
        return int(row[0]) if row else 0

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

    # --- students and answers -------------------------------------------
    def create_student(self, student: Student) -> Student:
        token = student.token or secrets.token_urlsafe(16)
        cur = self._write(
            "INSERT INTO students (name, target, exam_date, syllabus, token)"
            " VALUES (?, ?, ?, ?, ?)",
            (student.name, student.target, student.exam_date.isoformat(), student.syllabus, token),
        )
        return student.model_copy(update={"id": int(cur.lastrowid), "token": token})

    def get_student(self, student_id: int) -> Student | None:
        return self._student(self._one("SELECT * FROM students WHERE id = ?", (student_id,)))

    def get_student_by_token(self, token: str) -> Student | None:
        if not token:
            return None
        return self._student(self._one("SELECT * FROM students WHERE token = ?", (token,)))

    @staticmethod
    def _student(row: sqlite3.Row | None) -> Student | None:
        if not row:
            return None
        return Student(
            id=row["id"],
            token=row["token"],
            name=row["name"],
            target=row["target"],
            exam_date=date.fromisoformat(row["exam_date"]),
            syllabus=row["syllabus"],
        )

    def record_answer(
        self,
        *,
        student_id: int,
        question: VerifiedQuestion,
        chosen_option: str,
        correct: bool,
        error_type: str | None = None,
    ) -> None:
        self._write(
            "INSERT INTO answers (student_id, question_id, topic, difficulty, chosen_option,"
            " correct, error_type) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                student_id,
                question.id,
                question.question.topic,
                question.question.difficulty,
                chosen_option,
                int(correct),
                error_type,
            ),
        )

    def answer_history(self, student_id: int) -> list[AnswerRecord]:
        rows = self._all(
            "SELECT question_id, topic, difficulty, correct, error_type, created_at"
            " FROM answers WHERE student_id = ? ORDER BY id",
            (student_id,),
        )
        return [
            AnswerRecord(
                question_id=r["question_id"],
                topic=r["topic"],
                difficulty=r["difficulty"],
                correct=bool(r["correct"]),
                error_type=r["error_type"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def seen_question_ids(self, student_id: int) -> set[int]:
        rows = self._all(
            "SELECT DISTINCT question_id FROM answers WHERE student_id = ?", (student_id,)
        )
        return {r[0] for r in rows}

    # --- tutor feedback cache -------------------------------------------
    def get_feedback(self, question_id: int, chosen_option: str) -> TutorFeedback | None:
        row = self._one(
            "SELECT payload FROM tutor_feedback WHERE question_id = ? AND chosen_option = ?",
            (question_id, chosen_option),
        )
        return TutorFeedback.model_validate_json(row["payload"]) if row else None

    def save_feedback(self, question_id: int, chosen_option: str, feedback: TutorFeedback) -> None:
        self._write(
            "INSERT OR REPLACE INTO tutor_feedback (question_id, chosen_option, payload)"
            " VALUES (?, ?, ?)",
            (question_id, chosen_option, feedback.model_dump_json()),
        )

    def all_feedback(self, question_id: int) -> dict[str, TutorFeedback]:
        rows = self._all(
            "SELECT chosen_option, payload FROM tutor_feedback WHERE question_id = ?",
            (question_id,),
        )
        return {r["chosen_option"]: TutorFeedback.model_validate_json(r["payload"]) for r in rows}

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
        self._write(
            "INSERT INTO generation_log (topic, difficulty, status, reason, api_calls,"
            " seconds) VALUES (?, ?, ?, ?, ?, ?)",
            (topic, difficulty, status, reason, api_calls, seconds),
        )

    def metrics(self) -> Metrics:
        rows = self._all(
            "SELECT status, reason, COUNT(*) AS n, SUM(api_calls) AS calls,"
            " SUM(seconds) AS secs FROM generation_log GROUP BY status, reason"
        )
        counts = {"accepted": 0, "discarded": 0, "error": 0}
        reasons: dict[str, int] = {}
        calls, secs, error_calls = 0, 0.0, 0
        for row in rows:
            counts[row["status"]] = counts.get(row["status"], 0) + row["n"]
            if row["status"] == "error":
                error_calls += row["calls"] or 0
                continue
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
            error_calls=error_calls,
        )


def _row_to_question(row: sqlite3.Row) -> VerifiedQuestion:
    return VerifiedQuestion(
        id=row["id"],
        question=Question.model_validate_json(row["payload"]),
        subtopic=row["subtopic"],
        generator_model=row["generator_model"],
        verifier_model=row["verifier_model"],
        math_check=row["math_check"],
        verification=Verification.model_validate_json(row["verification"] or "{}"),
        source=row["source"],
    )
