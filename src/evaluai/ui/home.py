"""Inicio: who the student is, their target and exam date, and an optional syllabus."""

from __future__ import annotations

from datetime import date, timedelta

import streamlit as st

from evaluai.agents.generator import MAX_USER_TEXT
from evaluai.ui import common, nav

FEATURES = (
    (
        ":material/verified:",
        "Preguntas verificadas",
        "Cada pregunta la resuelve una segunda IA, de otro modelo, antes de que la veas.",
    ),
    (
        ":material/school:",
        "Un tutor que te entiende",
        "Si fallas, descubre si fue un error de concepto, de cálculo o de lectura.",
    ),
    (
        ":material/event_note:",
        "Tu plan hasta el examen",
        "Mide tu dominio por tema y arma un plan día a día.",
    ),
)


def render() -> None:
    service = common.get_service()
    st.title("EvaluAI")
    st.markdown(
        "#### Prepárate gratis para el examen de ingreso a la universidad, "
        "con un tutor de matemáticas que no te enseña respuestas equivocadas."
    )
    columns = st.columns(len(FEATURES))
    for column, (icon, title, text) in zip(columns, FEATURES, strict=True):
        with column.container(border=True, height="stretch"):
            st.markdown(f"**{icon} {title}**")
            st.caption(text)

    student = common.current_student()
    if student is not None:
        _welcome_back(student)
    else:
        _signup_form(service.live)


def _welcome_back(student) -> None:
    st.subheader(f"¡Qué bueno verte, {student.name}!")
    days = common.days_left(student)
    st.write(
        f"Tu examen es el **{common.fmt_date(student.exam_date)} {student.exam_date.year}**: "
        f"faltan **{days} días**."
    )
    with st.container(horizontal=True):
        st.page_link(nav.page("practice"), label="Seguir practicando", icon=":material/edit_note:")
        st.page_link(nav.page("progress"), label="Ver mi progreso", icon=":material/monitoring:")


def _signup_form(live: bool) -> None:
    st.subheader("Cuéntanos sobre ti")
    today = date.today()
    with st.form("signup"):
        name = st.text_input("¿Cómo te llamas?", max_chars=80, placeholder="Ej.: Ana")
        target = st.text_input(
            "Universidad y carrera a la que postulas (opcional)",
            max_chars=200,
            placeholder="Ej.: UMSA – Ingeniería de Sistemas",
        )
        exam_date = st.date_input(
            "¿Cuándo es tu examen?",
            value=today + timedelta(days=30),
            min_value=today,
            max_value=today + timedelta(days=730),
            format="DD/MM/YYYY",
        )
        syllabus_help = (
            "Las preguntas se adaptarán a tu temario; se generan y verifican al momento, "
            "así que pueden tardar un poco más."
            if live
            else "En el modo demo las preguntas no se personalizan."
        )
        syllabus = st.text_area(
            "Pega el temario de matemáticas de tu examen (opcional)",
            max_chars=MAX_USER_TEXT,
            height=120,
            placeholder="Ej.: Ecuaciones de segundo grado, sistemas de ecuaciones, "
            "teorema de Pitágoras, identidades trigonométricas…",
            help=syllabus_help,
        )
        submitted = st.form_submit_button(
            "Empezar a practicar", type="primary", icon=":material/arrow_forward:"
        )

    if not submitted:
        return
    if not name.strip():
        st.error("Escribe tu nombre para empezar.", icon=":material/person:")
        return
    service = common.get_service()
    student = service.create_student(name, exam_date, target=target, syllabus=syllabus)
    common.set_student(student)
    st.switch_page(nav.page("practice"))
