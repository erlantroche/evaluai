"""Práctica: question -> answer -> Tutor explanation -> similar question / report."""

from __future__ import annotations

import time

import streamlit as st
from streamlit.delta_generator import DeltaGenerator

from evaluai.schemas import (
    ERROR_LABELS_ES,
    LETTERS,
    TOPIC_LABELS_ES,
    TOPICS,
    Student,
    VerifiedQuestion,
)
from evaluai.service import AnswerOutcome, EvaluAI, ServedQuestion
from evaluai.ui import common, nav

AUTO = "auto"
RESULT_PAUSE_SECONDS = 1.2  # the last steps take milliseconds: leave time to read them

DISCARD_LABELS = {
    "mismatch": "el Verificador llegó a otra respuesta",
    "ill_posed": "el Verificador la encontró ambigua o mal planteada",
    "sympy_failed": "SymPy encontró un error en el resultado",
    "invalid_output": "la respuesta del modelo no tenía el formato correcto",
}


def render() -> None:
    service = common.get_service()
    student = common.current_student()
    st.title("Práctica")
    if student is None:
        st.info(
            "Primero cuéntanos sobre ti para personalizar tu práctica.",
            icon=":material/person:",
        )
        st.page_link(nav.page("home"), label="Ir a Inicio", icon=":material/arrow_forward:")
        return

    state = st.session_state
    state.setdefault("score", (0, 0))
    state.setdefault("seen_now", set())  # served this session, answered or not
    state.setdefault("topic", AUTO)

    st.pills(
        "Tema",
        [AUTO, *TOPICS],
        default=state.topic,
        required=True,
        format_func=lambda t: "✨ Recomendado para ti" if t == AUTO else TOPIC_LABELS_ES[t],
        key="topic_widget",
        on_change=_on_topic_change,
    )

    if flash := state.pop("flash", None):
        st.toast(flash, icon=":material/check_circle:")

    pending = state.pop("pending", None)
    if pending is not None or "served" not in state:
        _load_question(service, student, similar_to=pending)

    served: ServedQuestion | None = state.get("served")
    if served is None:
        st.warning(
            "Por ahora no hay preguntas disponibles para este tema. Prueba con otro tema.",
            icon=":material/hourglass_empty:",
        )
        return

    outcome: AnswerOutcome | None = state.get("outcome")
    _question_card(served, outcome, state.get("chosen"))
    if outcome is None:
        _answer_form(service, student, served.item)
    else:
        _feedback(served.item, outcome)
        _next_actions(service, served.item)


# --- state transitions -----------------------------------------------------
def _on_topic_change() -> None:
    st.session_state.topic = st.session_state.topic_widget or AUTO
    st.session_state.pop("served", None)


def _request_next(similar_to: VerifiedQuestion | None = None) -> None:
    """Button callback: the next run loads a new (or similar) question."""
    st.session_state.pending = similar_to
    if similar_to is None:
        st.session_state.pop("served", None)


def _load_question(service: EvaluAI, student: Student, similar_to: VerifiedQuestion | None) -> None:
    state = st.session_state
    if similar_to is not None:
        topic, difficulty = similar_to.question.topic, similar_to.question.difficulty
    else:
        choice = None if state.topic == AUTO else state.topic
        topic, difficulty = service.recommend(student, choice)

    progress = _GenerationProgress(st.empty())
    served = service.next_question(
        student,
        topic,
        difficulty,
        similar_to=similar_to,
        exclude=state.seen_now,
        on_step=progress,
    )
    progress.clear()
    state.served, state.outcome, state.chosen = served, None, None
    if served is not None:
        state.seen_now.add(served.item.id)


class _GenerationProgress:
    """Shows the agents at work while a new question is generated live.

    Cached questions never call it, so they appear instantly with no status box.
    """

    def __init__(self, slot: DeltaGenerator) -> None:
        self.slot = slot
        self.status = None
        self.accepted = False

    def __call__(self, step: str, detail: str) -> None:
        if self.status is None:
            self.status = self.slot.status("Creando una pregunta nueva para ti…", expanded=True)
        line = {
            "generating": f"✍️ El **Generador** escribe una pregunta original ({_attempt(detail)})…",
            "verifying": f"🔎 El **Verificador** (`{detail}`) la resuelve sin ver la respuesta…",
            "checking": "🧮 **SymPy** comprueba el valor exacto…",
            "accepted": "✅ ¡Verificada! Los dos modelos llegaron a la misma respuesta.",
            "discarded": f"♻️ Descartada: {DISCARD_LABELS.get(detail, detail)}. Generando otra…",
        }.get(step)
        self.accepted = step == "accepted"
        if line:
            self.status.write(line)
            # `expanded` must be repeated: without it Streamlit closes the box on every update.
            self.status.update(label=line.replace("**", "").replace("`", ""), expanded=True)

    def clear(self) -> None:
        if self.accepted:
            time.sleep(RESULT_PAUSE_SECONDS)
        self.slot.empty()


def _attempt(detail: str) -> str:
    number = detail.rsplit(" ", 1)[-1]
    return f"intento {number}" if number.isdigit() else "intento"


# --- question and answer ---------------------------------------------------
def _question_card(served: ServedQuestion, outcome: AnswerOutcome | None, chosen: str | None):
    question = served.item.question
    if served.notice:
        st.info(served.notice, icon=":material/info:")
    with st.container(border=True):
        with st.container(horizontal=True):
            st.badge(TOPIC_LABELS_ES[question.topic], color="blue")
            st.badge(
                f"Nivel {question.difficulty} · {common.DIFFICULTY_LABELS[question.difficulty]}",
                color="gray",
            )
            st.badge(
                "Verificada por 2 IAs",
                icon=":material/verified:",
                color="green",
                help="Otro modelo de IA resolvió esta pregunta por su cuenta, "
                "sin ver la respuesta, y llegó al mismo resultado.",
            )
        st.markdown(question.stem)
        if outcome is not None:
            for letter, text in question.option_map().items():
                if letter == question.correct_option:
                    mark = ":material/check_circle:"
                elif letter == chosen:
                    mark = ":material/cancel:"
                else:
                    mark = ":material/radio_button_unchecked:"
                st.markdown(f"{mark} **{letter})** {text}")


def _answer_form(service: EvaluAI, student: Student, item: VerifiedQuestion) -> None:
    options = item.question.option_map()
    with st.form(f"answer_{item.id}", border=False):
        choice = st.radio(
            "Elige tu respuesta",
            LETTERS,
            index=None,
            format_func=lambda letter: f"**{letter})** {options[letter]}",
            key=f"choice_{item.id}",
        )
        submitted = st.form_submit_button("Responder", type="primary", icon=":material/check:")
    with st.container(horizontal=True):
        st.button("Saltar", icon=":material/skip_next:", type="tertiary", on_click=_request_next)
        if st.button("Reportar pregunta", icon=":material/flag:", type="tertiary"):
            _report_dialog(service, item)

    if not submitted:
        return
    if choice is None:
        st.warning("Elige una opción antes de responder.", icon=":material/touch_app:")
        return
    spinner = (
        "El Tutor está analizando tu respuesta…"
        if service.live and choice != item.question.correct_option
        else "Revisando tu respuesta…"
    )
    with st.spinner(spinner):
        outcome = service.answer(student, item, choice)
    correct, total = st.session_state.score
    st.session_state.score = (correct + outcome.correct, total + 1)
    st.session_state.outcome, st.session_state.chosen = outcome, choice
    st.rerun()


def _feedback(item: VerifiedQuestion, outcome: AnswerOutcome) -> None:
    question = item.question
    if outcome.correct:
        st.success("¡Correcto! Muy bien hecho.", icon=":material/celebration:")
        with st.expander("Ver la solución paso a paso", icon=":material/list:"):
            st.markdown(common.numbered(question.solution_steps))
    else:
        st.error(
            f"Esta vez no. La respuesta correcta es **{question.correct_option}) "
            f"{question.correct_text}**.",
            icon=":material/close:",
        )
        feedback = outcome.feedback
        with st.container(border=True):
            st.subheader("Tu Tutor te explica", icon=":material/school:")
            if outcome.error_type:
                st.badge(
                    f"Tipo de error: {ERROR_LABELS_ES[outcome.error_type]}",
                    icon=":material/psychology:",
                    color="orange",
                )
            st.markdown(feedback.diagnosis)
            st.markdown("**Paso a paso**")
            st.markdown(common.numbered(feedback.explanation_steps))
            st.info(f"**Consejo:** {feedback.tip}", icon=":material/lightbulb:")
            st.markdown(f"*{feedback.encouragement}*")
        if outcome.notice:
            st.caption(outcome.notice)
    _verification_details(item)


def _verification_details(item: VerifiedQuestion) -> None:
    """Only shown after answering: the Verifier's reasoning would give the answer away."""
    with st.expander("¿Cómo se verificó esta pregunta?", icon=":material/fact_check:"):
        if item.generator_model and item.verifier_model:
            st.markdown(
                f"- **Generador:** `{item.generator_model}` escribió la pregunta y su solución.\n"
                f"- **Verificador:** `{item.verifier_model}`, un modelo distinto, la resolvió "
                "viendo solo el enunciado y las opciones, y eligió la misma respuesta."
            )
        verification = item.verification
        if verification.verifier_reasoning:
            st.markdown("**Razonamiento del Verificador:**")
            st.text(verification.verifier_reasoning)
        if item.math_check == "passed":
            st.markdown("- **SymPy** comprobó que el valor exacto coincide con la opción correcta.")
        else:
            st.markdown("- **SymPy:** no aplica a esta pregunta (la respuesta no es un número).")


def _next_actions(service: EvaluAI, item: VerifiedQuestion) -> None:
    with st.container(horizontal=True):
        st.button(
            "Siguiente pregunta",
            type="primary",
            icon=":material/arrow_forward:",
            on_click=_request_next,
        )
        st.button(
            "Otra similar",
            icon=":material/repeat:",
            on_click=_request_next,
            args=(item,),
            help="Una pregunta del mismo tema y nivel, para practicar lo que acabas de ver.",
        )
        if st.button("Reportar pregunta", icon=":material/flag:", type="tertiary"):
            _report_dialog(service, item)


@st.dialog("Reportar pregunta")
def _report_dialog(service: EvaluAI, item: VerifiedQuestion) -> None:
    st.write(
        "¿Crees que la pregunta o su respuesta tienen un error? Avísanos: dejará de "
        "mostrarse a todos los estudiantes hasta que la revisemos."
    )
    reason = st.text_area(
        "¿Qué está mal? (opcional)",
        max_chars=500,
        placeholder="Ej.: ninguna opción es correcta",
    )
    if st.button("Enviar reporte", type="primary", icon=":material/send:"):
        service.report(item, reason)
        st.session_state.flash = "Gracias por avisarnos. Esa pregunta ya no se mostrará."
        _request_next()
        st.rerun()
