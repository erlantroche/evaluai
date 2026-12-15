"""Progreso y plan: mastery per topic (computed in Python) and the day-by-day plan."""

from __future__ import annotations

import streamlit as st

from evaluai.agents.planner import MIN_ANSWERS_STRONG, StudyPlan, TopicMastery
from evaluai.schemas import ERROR_LABELS_ES, TOPIC_LABELS_ES
from evaluai.ui import charts, common, nav


def render() -> None:
    service = common.get_service()
    student = common.current_student()
    st.title("Tu progreso")
    if student is None:
        st.info("Primero cuéntanos sobre ti en Inicio.", icon=":material/person:")
        st.page_link(nav.page("home"), label="Ir a Inicio", icon=":material/arrow_forward:")
        return

    mastery = service.mastery(student)
    answered = sum(m.attempts for m in mastery)
    correct = sum(m.correct for m in mastery)
    tried = [m for m in mastery if m.attempts]
    weakest = min(tried, key=lambda m: m.mastery) if tried else None

    with st.container(horizontal=True):
        st.metric("Preguntas respondidas", answered, border=True)
        st.metric("Aciertos", f"{correct / answered:.0%}" if answered else "—", border=True)
        st.metric("Días para tu examen", common.days_left(student), border=True)
        st.metric(
            "Tema a reforzar",
            TOPIC_LABELS_ES[weakest.topic] if weakest else "—",
            border=True,
        )

    st.subheader("Dominio por tema")
    if not answered:
        st.info(
            "Responde algunas preguntas y aquí verás cuánto dominas cada tema.",
            icon=":material/insights:",
        )
        st.page_link(nav.page("practice"), label="Ir a practicar", icon=":material/edit_note:")
    else:
        st.caption(
            "Calculado con tus respuestas más recientes; las preguntas difíciles pesan más. "
            "Cada tema parte de un valor neutro y se ajusta con cada respuesta, así una sola "
            "pregunta no te deja en 0 % ni en 100 %. «Dominado» requiere al menos "
            f"{MIN_ANSWERS_STRONG} respuestas."
        )
        st.plotly_chart(charts.mastery_figure(mastery), config={"displayModeBar": False})
        _errors_summary(mastery)
        with st.expander("Ver como tabla", icon=":material/table:"):
            st.dataframe(_mastery_rows(mastery), hide_index=True)

    st.subheader("Tu plan de estudio")
    _plan_section(service, student, answered)


def _errors_summary(mastery: list[TopicMastery]) -> None:
    totals = {kind: 0 for kind in ERROR_LABELS_ES}
    for m in mastery:
        for kind, count in m.errors.items():
            totals[kind] = totals.get(kind, 0) + count
    if not any(totals.values()):
        return
    st.markdown("**Tus errores, según el Tutor**")
    with st.container(horizontal=True):
        for kind, label in ERROR_LABELS_ES.items():
            st.metric(f"De {label.lower()}", totals[kind], border=True)


def _mastery_rows(mastery: list[TopicMastery]) -> list[dict]:
    return [
        {
            "Tema": TOPIC_LABELS_ES[m.topic],
            "Nivel": m.level,
            "Dominio": f"{round(m.mastery * 100)}%" if m.attempts else "—",
            "Respondidas": m.attempts,
            "Correctas": m.correct,
        }
        for m in mastery
    ]


def _plan_section(service, student, answered: int) -> None:
    state = st.session_state
    saved = state.get("plan")  # (answered count when made, StudyPlan)
    plan: StudyPlan | None = saved[1] if saved else None
    stale = saved is not None and saved[0] != answered

    if plan is None:
        st.write(
            "El **Planificador** reparte los días que faltan para tu examen, "
            "dando más tiempo a tus temas más débiles."
        )
    label = "Actualizar mi plan" if plan else "Crear mi plan"
    if stale:
        st.caption("Respondiste más preguntas desde que creaste tu plan.")
    if st.button(
        label,
        type="primary" if plan is None or stale else "secondary",
        icon=":material/event_note:",
    ):
        with st.spinner("El Planificador está armando tu plan…"):
            plan = service.plan(student)
        state.plan = (answered, plan)
        st.rerun()  # refresh the button label and the stale hint

    if plan is not None:
        _show_plan(plan)


def _show_plan(plan: StudyPlan) -> None:
    st.markdown(plan.summary)
    if plan.written_by_ai:
        st.caption(
            "Horario calculado en Python; actividades redactadas por el agente Planificador."
        )
    else:
        st.caption("Plan base con actividades estándar: este plan no usó IA.")
    columns = st.columns(2)
    for i, day in enumerate(plan.days):
        with columns[i % 2].container(border=True):
            st.markdown(
                f"**Día {day.day} · {common.fmt_date(day.date)}**  \n"
                f"{TOPIC_LABELS_ES[day.topic]} · {day.minutes} min"
            )
            st.markdown(f"*{day.title}*")
            st.markdown("\n".join(f"- {activity}" for activity in day.activities))
