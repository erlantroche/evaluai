"""Shared Streamlit helpers: service singleton, session state, formatting, safe pages."""

from __future__ import annotations

import functools
import logging
from collections.abc import Callable
from datetime import date

import streamlit as st

from evaluai.schemas import Student
from evaluai.service import EvaluAI

logger = logging.getLogger("evaluai.ui")

WEEKDAYS_ES = ("lun", "mar", "mié", "jue", "vie", "sáb", "dom")
MONTHS_ES = ("ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic")
DIFFICULTY_LABELS = {1: "Básico", 2: "Intermedio", 3: "Avanzado"}

# Session keys owned by the practice and progress pages (cleared on student change).
PRACTICE_KEYS = ("served", "outcome", "chosen", "pending", "seen_now", "score", "topic", "plan")


@st.cache_resource(show_spinner="Preparando EvaluAI…")
def get_service() -> EvaluAI:
    """One service per server process: shares the SQLite cache across all students."""
    service = EvaluAI.from_env()
    if service.config_warning:
        logger.warning("Running in demo mode: %s", service.config_warning)
    return service


# --- session ---------------------------------------------------------------
STUDENT_PARAM = "s"


def current_student() -> Student | None:
    return st.session_state.get("student")


def sync_student_url(service: EvaluAI) -> None:
    """Keep the student across page reloads with their random token in the URL (?s=...).

    Runs on every rerun because Streamlit drops unbound query params on page switches.
    The token is random (not the numeric id), so other students' progress can't be guessed.
    """
    params = st.query_params
    token = params.get(STUDENT_PARAM)
    if current_student() is None and token:
        student = service.student_by_token(token)
        if student is None:
            del params[STUDENT_PARAM]
        else:
            st.session_state["student"] = student
    student = current_student()
    if student is not None and student.token and token != student.token:
        params[STUDENT_PARAM] = student.token


def reset_practice() -> None:
    for key in PRACTICE_KEYS:
        st.session_state.pop(key, None)


def set_student(student: Student) -> None:
    reset_practice()
    st.session_state["student"] = student


def logout() -> None:
    reset_practice()
    st.session_state.pop("student", None)
    st.query_params.pop(STUDENT_PARAM, None)


def days_left(student: Student, today: date | None = None) -> int:
    return max((student.exam_date - (today or date.today())).days, 0)


# --- formatting ------------------------------------------------------------
def fmt_date(value: date) -> str:
    """Short Spanish date without relying on the OS locale, e.g. 'lun 14 dic'."""
    return f"{WEEKDAYS_ES[value.weekday()]} {value.day} {MONTHS_ES[value.month - 1]}"


def numbered(steps: list[str]) -> str:
    return "\n".join(f"{i}. {step}" for i, step in enumerate(steps, 1))


# --- error handling --------------------------------------------------------
def safe_page(render: Callable[[], None]) -> Callable[[], None]:
    """Show a friendly message instead of a traceback if a page fails.

    Streamlit's own control flow (st.rerun, st.switch_page, st.stop) raises
    BaseException subclasses, so `except Exception` does not interfere with it.
    """

    @functools.wraps(render)
    def wrapper() -> None:
        try:
            render()
        except Exception:
            logger.exception("Page %s failed", render.__module__)
            st.error(
                "Ups, algo salió mal de nuestro lado. Tu progreso está guardado; "
                "intenta de nuevo en un momento.",
                icon=":material/error:",
            )
            if st.button("Reintentar", icon=":material/refresh:"):
                for key in ("served", "outcome", "pending"):
                    st.session_state.pop(key, None)
                st.rerun()

    return wrapper


# --- sidebar ---------------------------------------------------------------
def sidebar(service: EvaluAI) -> None:
    with st.sidebar:
        student = current_student()
        if student is not None:
            st.subheader(f"Hola, {student.name}")
            if student.target:
                st.caption(student.target)
            st.metric("Días para tu examen", days_left(student))
            correct, total = st.session_state.get("score", (0, 0))
            if total:
                st.metric("Aciertos en esta sesión", f"{correct} de {total}")
            st.button("Cambiar de estudiante", icon=":material/logout:", on_click=logout)
            st.divider()
        if service.live:
            st.badge("IA en vivo", icon=":material/bolt:", color="green")
            st.caption("Las preguntas nuevas se generan y verifican al momento.")
        else:
            st.badge("Modo demo", icon=":material/science:", color="orange")
            st.caption("Usamos preguntas ya verificadas, sin gastar cuota de IA.")
        st.caption(f"{service.question_count()} preguntas verificadas en el banco.")
