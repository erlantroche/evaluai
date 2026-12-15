"""Application service: the single entry point used by the Streamlit UI.

Policy (deterministic, no LLM decides it):
- Verified questions are served from the SQLite cache first (instant).
- In live mode, new questions are generated when the cache runs out, for "similar"
  questions, and for students who pasted a syllabus (personalized). The next one is
  prefetched in the background so the student rarely waits.
- If the API fails or quota runs out, the student still gets cached verified questions.
"""

from __future__ import annotations

import json
import logging
import queue
import re
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

from pydantic import ValidationError

from evaluai import redteam
from evaluai.agents.planner import (
    PlannerAgent,
    StudyPlan,
    TopicMastery,
    assemble_plan,
    build_schedule,
    compute_mastery,
    next_difficulty,
    recommend,
)
from evaluai.agents.tutor import TutorAgent, fallback_feedback
from evaluai.config import ConfigError, Settings, load_settings
from evaluai.db import Database, Metrics
from evaluai.llm import GeminiClient, LLMClient, LLMError, LLMQuotaError
from evaluai.orchestrator import GenerationResult, Orchestrator, StepCallback
from evaluai.schemas import (
    Student,
    Topic,
    TutorFeedback,
    VerifiedQuestion,
)

TOKEN_RE = re.compile(r"[A-Za-z0-9_-]{16,64}")

logger = logging.getLogger(__name__)

DEMO_PATH = Path(__file__).resolve().parents[2] / "data" / "demo_questions.json"
# Longest a student waits for the AI before getting verified content instead. The work
# keeps running in the background and its result is saved, so it is not wasted.
LIVE_WAIT_SECONDS = 75.0  # a new question (Generator + Verifier, maybe retries)
TEXT_WAIT_SECONDS = 40.0  # a Tutor explanation or the Planner's text

NOTICE_QUOTA = "Se agotó por ahora la cuota gratuita de IA. Te mostramos preguntas ya verificadas."
NOTICE_API = "No pudimos conectar con la IA. Te mostramos una pregunta ya verificada."
NOTICE_SLOW = "La IA está tardando más de lo normal. Te mostramos una pregunta ya verificada."
NOTICE_UNVERIFIED = (
    "No logramos verificar una pregunta nueva a tiempo, así que te mostramos una ya verificada."
)
NOTICE_REPEAT = "Ya respondiste todas las preguntas de este nivel; repasemos una anterior."


@dataclass(frozen=True)
class ServedQuestion:
    item: VerifiedQuestion
    from_cache: bool
    notice: str = ""


@dataclass(frozen=True)
class AnswerOutcome:
    correct: bool
    correct_option: str
    feedback: TutorFeedback | None  # None when the answer is correct
    error_type: str | None  # None if correct or the mistake could not be classified
    notice: str = ""


class EvaluAI:
    def __init__(
        self,
        settings: Settings,
        db: Database,
        *,
        llm: LLMClient | None = None,
        background_llm: LLMClient | None = None,
        force_demo: bool = False,
        config_warning: str = "",
    ) -> None:
        self.settings = settings
        self.db = db
        self.config_warning = config_warning
        self.live = settings.llm_enabled and not settings.demo_mode and not force_demo
        self.orchestrator: Orchestrator | None = None
        self._bg_orchestrator: Orchestrator | None = None
        self.tutor: TutorAgent | None = None
        self.planner: PlannerAgent | None = None
        if self.live:
            llm = llm or GeminiClient(settings.gemini_api_key)
            # Background work gets its own client so per-question metrics stay accurate.
            background_llm = background_llm or (
                GeminiClient(settings.gemini_api_key) if isinstance(llm, GeminiClient) else llm
            )
            models = {
                "generator_model": settings.generator_model,
                "verifier_model": settings.verifier_model,
            }
            self.orchestrator = Orchestrator(db, llm, **models)
            self._bg_orchestrator = Orchestrator(db, background_llm, **models)
            self.tutor = TutorAgent(llm, settings.generator_model)
            self.planner = PlannerAgent(llm, settings.generator_model)
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="evaluai-bg")
        # What a student is waiting for right now never queues behind background work.
        self._live_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="evaluai-live")
        self._prefetch: dict[tuple[int, str, int], Future[GenerationResult]] = {}
        self._refilling: set[tuple[str, int]] = set()
        self._lock = threading.Lock()
        self._metrics_snapshot: Metrics | None = None  # from the demo file

    @classmethod
    def from_env(cls) -> EvaluAI:
        """Build from environment variables. Falls back to demo mode if config is missing."""
        try:
            settings, warning, force_demo = load_settings(), "", False
        except ConfigError as exc:
            settings, warning, force_demo = load_settings(require_llm=False), str(exc), True
        service = cls(
            settings, Database(settings.db_path), force_demo=force_demo, config_warning=warning
        )
        service.load_demo()
        return service

    # --- demo data -------------------------------------------------------
    def load_demo(self, path: Path = DEMO_PATH) -> int:
        """Import pre-generated verified questions (and tutor feedback) if not present."""
        if not path.exists():
            return 0
        data = json.loads(path.read_text(encoding="utf-8"))
        if snapshot := data.get("generation_metrics"):
            self._metrics_snapshot = Metrics(**snapshot)
        added = 0
        for entry in data.get("questions", []):
            try:
                item = VerifiedQuestion.model_validate(entry["item"])
            except ValidationError as exc:  # one bad entry must not stop the app
                logger.warning("Skipping invalid demo question: %s", exc.errors()[0]["msg"])
                continue
            if self.db.has_stem(item.question.stem):
                continue
            item = item.model_copy(update={"id": None, "source": "demo"})
            question_id = self.db.save_question(item)
            for letter, feedback in entry.get("tutor_feedback", {}).items():
                self.db.save_feedback(question_id, letter, TutorFeedback.model_validate(feedback))
            added += 1
        return added

    # --- students --------------------------------------------------------
    def create_student(
        self, name: str, exam_date: date, target: str = "", syllabus: str = ""
    ) -> Student:
        name = name.strip()[:80]
        if not name:
            raise ValueError("El nombre no puede estar vacío.")
        student = Student(
            name=name, exam_date=exam_date, target=target.strip()[:200], syllabus=syllabus.strip()
        )
        return self.db.create_student(student)

    def get_student(self, student_id: int) -> Student | None:
        return self.db.get_student(student_id)

    def student_by_token(self, token: str) -> Student | None:
        """Look a student up by the random token kept in their URL (?s=...)."""
        if not TOKEN_RE.fullmatch(token or ""):
            return None
        return self.db.get_student_by_token(token)

    # --- practice --------------------------------------------------------
    def recommend(self, student: Student, topic: Topic | None = None) -> tuple[Topic, int]:
        """Topic and adaptive difficulty. With no topic, the weakest one is chosen."""
        history = self.db.answer_history(student.id)
        if topic is None:
            return recommend(history)
        return topic, next_difficulty(history, topic)

    def next_question(
        self,
        student: Student,
        topic: Topic,
        difficulty: int,
        *,
        similar_to: VerifiedQuestion | None = None,
        exclude: set[int] | frozenset[int] = frozenset(),
        on_step: StepCallback | None = None,
    ) -> ServedQuestion | None:
        """Pick the next question. Returns None only if there is nothing at all to show."""
        deadline = time.monotonic() + LIVE_WAIT_SECONDS
        seen = self.db.seen_question_ids(student.id) | set(exclude)
        if similar_to is not None and similar_to.id is not None:
            seen.add(similar_to.id)
        key = (student.id, topic, difficulty)

        if similar_to is not None:
            cached = self.db.cached_question(topic, difficulty, seen, subtopic=similar_to.subtopic)
            if cached and similar_to.subtopic and cached.subtopic == similar_to.subtopic:
                return ServedQuestion(cached, from_cache=True)
            if not self.live:
                return self._fallback(topic, difficulty, seen, "")
            return self._generate(student, topic, difficulty, seen, on_step, similar_to, deadline)

        future = self._take_prefetch(key)
        if future is not None:
            try:
                result = future.result(timeout=max(deadline - time.monotonic(), 0))
            except FutureTimeout:
                return self._fallback(topic, difficulty, seen, NOTICE_SLOW)
            except Exception as exc:  # noqa: BLE001 - never break the UI
                logger.warning("Prefetch failed: %s", exc)
                result = None
            if result and result.ok and result.question.id not in seen:
                self._start_prefetch(student, topic, difficulty)
                return ServedQuestion(result.question, from_cache=False)

        personalized = self.live and bool(student.syllabus)
        if not personalized:
            cached = self.db.cached_question(topic, difficulty, seen)
            if cached:
                self._maybe_refill(topic, difficulty, seen | {cached.id})
                return ServedQuestion(cached, from_cache=True)
        if not self.live:
            return self._fallback(topic, difficulty, seen, "")
        served = self._generate(student, topic, difficulty, seen, on_step, None, deadline)
        if personalized and served is not None and not served.from_cache:
            self._start_prefetch(student, topic, difficulty)
        return served

    def answer(self, student: Student, item: VerifiedQuestion, chosen_option: str) -> AnswerOutcome:
        """Grade an answer, get the Tutor's explanation if wrong, and record it."""
        question = item.question
        correct = chosen_option == question.correct_option
        feedback, error_type, notice = None, None, ""
        if not correct:
            feedback = self.db.get_feedback(item.id, chosen_option)
            if feedback is None and self.tutor is not None:
                try:
                    feedback = self._live_pool.submit(self._explain, item, chosen_option).result(
                        timeout=TEXT_WAIT_SECONDS
                    )
                except (FutureTimeout, LLMError):
                    notice = (
                        "El Tutor no está disponible ahora; te mostramos la solución verificada."
                    )
            if feedback is not None:
                error_type = feedback.error_type
            else:
                feedback = fallback_feedback(question, chosen_option)
        self.db.record_answer(
            student_id=student.id,
            question=item,
            chosen_option=chosen_option,
            correct=correct,
            error_type=error_type,
        )
        return AnswerOutcome(correct, question.correct_option, feedback, error_type, notice)

    def _explain(self, item: VerifiedQuestion, chosen_option: str) -> TutorFeedback:
        feedback = self.tutor.explain(item.question, chosen_option)
        self.db.save_feedback(item.id, chosen_option, feedback)
        return feedback

    def report(self, item: VerifiedQuestion, reason: str = "") -> None:
        if item.id is not None:
            self.db.report_question(item.id, reason)

    # --- progress and plan ----------------------------------------------
    def mastery(self, student: Student) -> list[TopicMastery]:
        return compute_mastery(self.db.answer_history(student.id))

    def answered_count(self, student: Student) -> int:
        return len(self.db.answer_history(student.id))

    def plan(self, student: Student, today: date | None = None) -> StudyPlan:
        today = today or date.today()
        mastery = self.mastery(student)
        schedule = build_schedule(mastery, student.exam_date, today)
        text = None
        if self.planner is not None:
            try:
                text = self._live_pool.submit(
                    self.planner.write, student, mastery, schedule, today
                ).result(timeout=TEXT_WAIT_SECONDS)
            except (FutureTimeout, LLMError) as exc:
                logger.warning("Planner unavailable: %s", exc or "too slow")
        return assemble_plan(student, mastery, schedule, today, text)

    def metrics(self) -> Metrics:
        """Generation metrics from this database, or the demo snapshot if none were logged."""
        measured = self.db.metrics()
        if measured.accepted == 0 and self._metrics_snapshot is not None:
            return self._metrics_snapshot
        return measured

    def metrics_from_snapshot(self) -> bool:
        return self.db.metrics().accepted == 0 and self._metrics_snapshot is not None

    def redteam_report(self) -> redteam.RedTeamReport | None:
        """Saved result of `evaluai redteam` (planted errors vs. the verification gate)."""
        return redteam.load_report(redteam.REDTEAM_PATH)

    def redteam_comparison(self, report: redteam.RedTeamReport) -> list[redteam.ModelScore]:
        """The same sabotaged questions, judged by other candidate Verifier models."""
        return redteam.load_comparison(report, redteam.COMPARE_DIR)

    def question_count(self) -> int:
        return self.db.count_questions()

    def models_in_use(self) -> tuple[str, str]:
        """Generator and Verifier model names: configured ones, else the question bank's."""
        if self.settings.generator_model and self.settings.verifier_model:
            return self.settings.generator_model, self.settings.verifier_model
        for item in self.db.all_questions():
            if item.generator_model and item.verifier_model:
                return item.generator_model, item.verifier_model
        return "", ""

    # --- internals -------------------------------------------------------
    def _generate(
        self,
        student: Student,
        topic: Topic,
        difficulty: int,
        seen: set[int],
        on_step: StepCallback | None,
        similar_to: VerifiedQuestion | None,
        deadline: float,
    ) -> ServedQuestion | None:
        """Generate live, reporting each step, but never past `deadline`."""
        assert self.orchestrator is not None
        # Steps travel through a queue: Streamlit may only be called from the caller's thread.
        steps: queue.SimpleQueue[tuple[str, str]] = queue.SimpleQueue()
        future = self._live_pool.submit(
            self.orchestrator.generate_verified,
            topic,
            difficulty,
            syllabus=student.syllabus,
            target=student.target,
            similar_to=similar_to.question.stem if similar_to else "",
            subtopic=similar_to.subtopic if similar_to and similar_to.subtopic else None,
            on_step=lambda step, detail: steps.put((step, detail)),
        )
        while not (future.done() and steps.empty()) and time.monotonic() < deadline:
            try:
                step = steps.get(timeout=0.1)
            except queue.Empty:
                continue
            if on_step:
                on_step(*step)
        try:
            result = future.result(timeout=0)
        except FutureTimeout:
            future.cancel()  # only drops it if it had not started yet
            logger.warning("Live generation is slow; serving a cached question")
            return self._fallback(topic, difficulty, seen, NOTICE_SLOW)
        except LLMQuotaError:
            return self._fallback(topic, difficulty, seen, NOTICE_QUOTA)
        except LLMError as exc:
            logger.warning("Generation failed: %s", exc)
            return self._fallback(topic, difficulty, seen, NOTICE_API)
        if result.ok:
            return ServedQuestion(result.question, from_cache=False)
        return self._fallback(topic, difficulty, seen, NOTICE_UNVERIFIED)

    def _fallback(
        self, topic: Topic, difficulty: int, seen: set[int], notice: str
    ) -> ServedQuestion | None:
        """Cached question: same level, then any level of the topic, then a repeat."""
        for level in (difficulty, *(d for d in (1, 2, 3) if d != difficulty)):
            cached = self.db.cached_question(topic, level, seen)
            if cached:
                return ServedQuestion(cached, from_cache=True, notice=notice)
        cached = self.db.cached_question(topic, difficulty) or next(
            (q for d in (1, 2, 3) if (q := self.db.cached_question(topic, d))), None
        )
        if cached:
            return ServedQuestion(cached, from_cache=True, notice=notice or NOTICE_REPEAT)
        return None

    def _take_prefetch(self, key: tuple[int, str, int]) -> Future[GenerationResult] | None:
        with self._lock:
            return self._prefetch.pop(key, None)

    def _start_prefetch(self, student: Student, topic: Topic, difficulty: int) -> None:
        """Generate this student's next personalized question in the background."""
        if self._bg_orchestrator is None:
            return
        key = (student.id, topic, difficulty)
        with self._lock:
            if key in self._prefetch:
                return
            self._prefetch[key] = self._pool.submit(
                self._bg_orchestrator.generate_verified,
                topic,
                difficulty,
                syllabus=student.syllabus,
                target=student.target,
            )

    def _maybe_refill(self, topic: Topic, difficulty: int, seen: set[int]) -> None:
        """If the student is about to run out of cached questions, generate one more."""
        if self._bg_orchestrator is None or self.db.cached_question(topic, difficulty, seen):
            return
        with self._lock:
            if (topic, difficulty) in self._refilling:
                return
            self._refilling.add((topic, difficulty))
        self._pool.submit(self._refill, topic, difficulty)

    def _refill(self, topic: Topic, difficulty: int) -> None:
        try:
            self._bg_orchestrator.generate_verified(topic, difficulty)
        except LLMError as exc:
            logger.warning("Background refill failed: %s", exc)
        finally:
            with self._lock:
                self._refilling.discard((topic, difficulty))


def export_demo(db: Database, path: Path = DEMO_PATH) -> int:
    """Write every unreported verified question (with cached tutor feedback) to JSON."""
    entries = []
    for item in db.all_questions():
        feedback = db.all_feedback(item.id)
        entries.append(
            {
                "item": item.model_dump(mode="json", exclude={"id"}),
                "tutor_feedback": {k: v.model_dump(mode="json") for k, v in feedback.items()},
            }
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "version": 1,
        "generation_metrics": asdict(db.metrics()),
        "questions": entries,
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(entries)
