"""Planner: mastery and schedule are computed in Python; the LLM only writes the text."""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field
from datetime import date, timedelta

from evaluai import prompts
from evaluai.agents.generator import SUBTOPICS, sanitize_user_text
from evaluai.db import AnswerRecord
from evaluai.llm import LLMClient
from evaluai.schemas import ERROR_LABELS_ES, TOPIC_LABELS_ES, TOPICS, PlanText, Student, Topic

RECENT_ANSWERS = 20  # mastery uses each topic's most recent answers
MAX_PLAN_DAYS = 14
WEAK, STRONG = 0.5, 0.75
MIN_ANSWERS_STRONG = 4  # two lucky answers are not mastery


@dataclass(frozen=True)
class TopicMastery:
    topic: Topic
    attempts: int
    correct: int
    mastery: float  # 0..1, difficulty-weighted and smoothed
    errors: dict[str, int] = field(default_factory=dict)

    @property
    def level(self) -> str:
        if self.attempts == 0:
            return "Sin datos"
        if self.mastery < WEAK:
            return "Débil"
        if self.mastery < STRONG or self.attempts < MIN_ANSWERS_STRONG:
            return "En progreso"
        return "Dominado"


@dataclass(frozen=True)
class DayPlan:
    day: int
    date: date
    topic: Topic
    minutes: int
    title: str
    activities: list[str]


@dataclass(frozen=True)
class StudyPlan:
    summary: str
    days: list[DayPlan]
    days_left: int
    written_by_ai: bool


def compute_mastery(history: list[AnswerRecord]) -> list[TopicMastery]:
    """Per-topic mastery: difficulty-weighted accuracy with Laplace smoothing.

    Harder questions weigh more (weight = difficulty), and the +1/+2 smoothing keeps
    a single lucky answer from showing 100%. Topics with no answers show 0.5.
    """
    result = []
    for topic in TOPICS:
        answers = [a for a in history if a.topic == topic][-RECENT_ANSWERS:]
        weight = sum(a.difficulty for a in answers)
        earned = sum(a.difficulty for a in answers if a.correct)
        errors = Counter(a.error_type for a in answers if not a.correct and a.error_type)
        result.append(
            TopicMastery(
                topic=topic,
                attempts=len(answers),
                correct=sum(a.correct for a in answers),
                mastery=(earned + 1) / (weight + 2),
                errors=dict(errors),
            )
        )
    return result


def next_difficulty(history: list[AnswerRecord], topic: Topic) -> int:
    """Adaptive difficulty: two correct in a row goes up, a wrong answer goes down."""
    recent = [a for a in history if a.topic == topic][-2:]
    if not recent:
        return 1
    level = recent[-1].difficulty
    if not recent[-1].correct:
        level -= 1
    elif len(recent) == 2 and all(a.correct for a in recent):
        level += 1
    return min(max(level, 1), 3)


def recommend(history: list[AnswerRecord]) -> tuple[Topic, int]:
    """Next topic and difficulty: untried topics first, then the weakest."""
    mastery = compute_mastery(history)
    target = min(mastery, key=lambda m: (m.attempts > 0, m.mastery)).topic
    return target, next_difficulty(history, target)


def build_schedule(
    mastery: list[TopicMastery], exam_date: date, today: date
) -> list[tuple[int, date, Topic, int]]:
    """Days until the exam (max 14), weaker topics get more days, interleaved.

    Returns (day number, date, topic, minutes) tuples.
    """
    days_left = (exam_date - today).days
    n_days = min(max(days_left, 1), MAX_PLAN_DAYS)
    weights = {m.topic: (1 - m.mastery) + 0.1 for m in mastery}
    total = sum(weights.values())
    raw = {t: n_days * w / total for t, w in weights.items()}
    counts = {t: math.floor(v) for t, v in raw.items()}
    # Largest remainder: hand out the leftover days to the biggest fractions.
    for topic in sorted(raw, key=lambda t: raw[t] - counts[t], reverse=True):
        if sum(counts.values()) >= n_days:
            break
        counts[topic] += 1

    order: list[Topic] = []
    remaining = dict(counts)
    while len(order) < n_days:
        # Weakest topic first; avoid the same topic two days in a row when possible.
        candidates = sorted(
            (t for t in remaining if remaining[t] > 0), key=lambda t: weights[t], reverse=True
        )
        pick = next((t for t in candidates if not order or t != order[-1]), candidates[0])
        order.append(pick)
        remaining[pick] -= 1

    minutes = 60 if days_left <= 7 else 45
    return [(i + 1, today + timedelta(days=i), topic, minutes) for i, topic in enumerate(order)]


def fallback_day(topic: Topic, day: int) -> tuple[str, list[str]]:
    subtopics = SUBTOPICS[topic]
    focus = subtopics[(day - 1) % len(subtopics)]
    label = TOPIC_LABELS_ES[topic]
    return (
        f"{label}: práctica enfocada",
        [
            f"Repasa la teoría del tema ({focus}) durante 15 minutos.",
            f"Resuelve 5 preguntas de {label} en EvaluAI.",
            "Revisa cada error con el Tutor y anota la idea clave.",
        ],
    )


def _days_left(student: Student, today: date) -> int:
    return max((student.exam_date - today).days, 0)


@dataclass
class PlannerAgent:
    llm: LLMClient
    model: str

    def write(
        self, student: Student, mastery: list[TopicMastery], schedule: list, today: date
    ) -> PlanText:
        errors = Counter()
        for m in mastery:
            errors.update(m.errors)
        prompt = prompts.render(
            "planner_user",
            name=sanitize_user_text(student.name, 80),
            target=sanitize_user_text(student.target, 200) or "not specified",
            days_left=_days_left(student, today),
            mastery="\n".join(
                f"- {TOPIC_LABELS_ES[m.topic]}: {round(m.mastery * 100)}% "
                f"({m.attempts} answers, level {m.level})"
                for m in mastery
            ),
            errors=", ".join(f"{ERROR_LABELS_ES[k]}: {v}" for k, v in errors.most_common())
            or "no data yet",
            syllabus=sanitize_user_text(student.syllabus) or "(none)",
            schedule="\n".join(
                f"{day} | {d.isoformat()} | {TOPIC_LABELS_ES[t]} | {mins}"
                for day, d, t, mins in schedule
            ),
        )
        return self.llm.generate(
            model=self.model,
            system=prompts.load("planner_system"),
            prompt=prompt,
            schema=PlanText,
        )


def assemble_plan(
    student: Student,
    mastery: list[TopicMastery],
    schedule: list[tuple[int, date, Topic, int]],
    today: date,
    text: PlanText | None,
) -> StudyPlan:
    """Merge the Python schedule with the LLM text (template text for any missing day)."""
    by_day = {d.day: d for d in text.days} if text else {}
    days = []
    for day, when, topic, minutes in schedule:
        written = by_day.get(day)
        title, activities = (
            (written.title, written.activities) if written else fallback_day(topic, day)
        )
        days.append(DayPlan(day, when, topic, minutes, title, list(activities)))

    days_left = _days_left(student, today)
    if text:
        summary = text.summary
    else:
        tried = [m for m in mastery if m.attempts]
        weakest = min(tried, key=lambda m: m.mastery) if tried else None
        focus = (
            f"Empezamos por {TOPIC_LABELS_ES[weakest.topic]}, tu tema más débil por ahora."
            if weakest
            else "Practica un poco de cada tema para que podamos medir tu dominio."
        )
        summary = f"Faltan {days_left} días para tu examen. {focus}"
    return StudyPlan(
        summary=summary, days=days, days_left=days_left, written_by_ai=text is not None
    )
