"""Cómo funciona: the agents, cross-model verification and live metrics (for judges)."""

from __future__ import annotations

import streamlit as st

from evaluai.ui import common

DISCARD_REASONS_ES = {
    "mismatch": "el Verificador eligió otra respuesta",
    "ill_posed": "pregunta ambigua o mal planteada",
    "sympy_failed": "SymPy encontró un error",
    "invalid_output": "salida del modelo con formato inválido",
}

PIPELINE_DOT = """
digraph {
  rankdir=LR; bgcolor="transparent"; nodesep=0.3; ranksep=0.3;
  node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=16,
        color="#94a3b8", fillcolor="#dbeafe", fontcolor="#0f172a", margin="0.12,0.06"];
  edge [fontname="Helvetica", fontsize=14, color="#64748b", fontcolor="#334155"];
  gen  [label="Generador\\n(modelo A)"];
  ver  [label="Verificador\\n(modelo B)\\nno ve la\\nrespuesta"];
  cmp  [label="¿Igual?", shape=diamond, fillcolor="#fef9c3"];
  sym  [label="SymPy"];
  bank [label="Banco\\nverificado", shape=cylinder, fillcolor="#dcfce7"];
  est  [label="Tú", shape=ellipse, fillcolor="#f1f5f9"];
  gen -> ver -> cmp;
  cmp -> sym [label="sí"];
  cmp -> gen [label="no: descartar", style=dashed, color="#dc3c3d", fontcolor="#b91c1c",
              constraint=false];
  sym -> bank -> est;
}
"""

AGENTS = (
    (
        ":material/edit:",
        "Generador",
        "Escribe preguntas originales de opción múltiple (A–D) por tema y nivel, adaptadas "
        "a tu temario si lo pegaste. Su salida se valida con Pydantic.",
    ),
    (
        ":material/fact_check:",
        "Verificador",
        "Un modelo **distinto** resuelve la pregunta viendo solo el enunciado y las opciones, "
        "nunca la respuesta. Si no coincide, la pregunta se descarta y se genera otra. "
        "Cuando el resultado es un número, SymPy lo comprueba de forma exacta.",
    ),
    (
        ":material/school:",
        "Tutor",
        "Cuando fallas, identifica el tipo de error (concepto, cálculo o lectura) y te "
        "explica paso a paso, con lenguaje sencillo. Luego te ofrece una pregunta similar.",
    ),
    (
        ":material/event_note:",
        "Planificador",
        "Tu dominio por tema se calcula en Python con tu historial, sin IA. La IA solo "
        "redacta tu plan día a día hasta la fecha del examen.",
    ),
)


def render() -> None:
    service = common.get_service()
    st.title("Cómo funciona")
    st.markdown(
        "Una IA puede equivocarse, y un tutor que enseña una respuesta incorrecta hace más "
        "daño que no tener tutor. Por eso en EvaluAI **ninguna pregunta llega a un estudiante "
        "sin que otra IA, de otro modelo, la resuelva por su cuenta y llegue a la misma "
        "respuesta**."
    )
    st.graphviz_chart(
        PIPELINE_DOT,
        width="stretch",
        alt="Flujo: el Orquestador pide una pregunta al Generador; el Verificador la resuelve "
        "sin ver la respuesta; si coinciden, SymPy comprueba el valor y la pregunta entra al "
        "banco verificado; si no, se descarta y se genera otra.",
    )

    st.subheader("Cuatro agentes y un orquestador")
    columns = st.columns(2)
    for i, (icon, name, text) in enumerate(AGENTS):
        with columns[i % 2].container(border=True, height="stretch"):
            st.markdown(f"**{icon} {name}**")
            st.markdown(text)
    st.caption(
        "El **Orquestador** es código Python determinista, no una IA: conecta a los agentes, "
        "maneja errores y reintentos, y guarda todo en SQLite. Si la IA no está disponible, "
        "seguimos sirviendo preguntas ya verificadas."
    )

    generator, verifier = service.models_in_use()
    if generator and verifier:
        st.markdown(f"Generador: `{generator}` · Verificador: `{verifier}`")

    st.subheader("En números")
    metrics = service.metrics()
    with st.container(horizontal=True):
        st.metric(
            "Descartadas por verificación",
            f"{metrics.discard_rate:.0%}",
            border=True,
            help="Preguntas generadas que no pasaron el control y nunca llegaron a un estudiante.",
        )
        st.metric(
            "Llamadas a la API por pregunta",
            f"{metrics.calls_per_question:.1f}",
            border=True,
            help="Incluye los reintentos de las preguntas descartadas.",
        )
        st.metric(
            "Tiempo por pregunta",
            f"{metrics.seconds_per_question:.0f} s",
            border=True,
            help="Tiempo promedio para generar y verificar una pregunta aceptada.",
        )
        st.metric("Preguntas en el banco", service.question_count(), border=True)
    if metrics.discard_reasons:
        reasons = " · ".join(
            f"{DISCARD_REASONS_ES.get(reason, reason)}: {count}"
            for reason, count in sorted(metrics.discard_reasons.items(), key=lambda kv: -kv[1])
        )
        st.caption(f"Motivos de descarte: {reasons}.")
    if metrics.errors:
        st.caption(
            f"Aparte, {metrics.errors} generaciones ({metrics.error_calls} llamadas) se cortaron "
            "porque la API estaba saturada o sin cuota. No cuentan en los promedios."
        )
    if service.metrics_from_snapshot():
        st.caption("Medido al generar el banco de preguntas de esta demo.")
    elif metrics.accepted == 0:
        st.caption("Aún no se generaron preguntas en este servidor.")

    report = service.redteam_report()
    if report is not None and report.total:
        _redteam(report)
        _comparison(service.redteam_comparison(report), report.verifier_model)


def _redteam(report) -> None:
    """Planted-error test: proof that the Verifier does not just approve everything."""
    st.subheader("Prueba de sabotaje")
    st.markdown(
        "Que casi ninguna pregunta se descarte, ¿significa que el Verificador aprueba todo? "
        "Para comprobarlo, **saboteamos a propósito** preguntas ya verificadas: cambiamos un "
        "número del enunciado y dejamos la respuesta anterior, que ahora es incorrecta. "
        "El Verificador las resolvió sin saber que estaban saboteadas."
    )
    with st.container(horizontal=True):
        st.metric(
            "Errores detectados",
            f"{report.caught} de {report.total}",
            border=True,
            help="Preguntas saboteadas que el control rechazó: nunca llegarían a un estudiante.",
        )
        st.metric("Tasa de detección", f"{report.catch_rate:.0%}", border=True)
    if report.by_reason:
        reasons = " · ".join(
            f"{DISCARD_REASONS_ES.get(reason, reason)}: {count}"
            for reason, count in sorted(report.by_reason.items(), key=lambda kv: -kv[1])
        )
        st.caption(f"Cómo se detectaron: {reasons}. Verificador: `{report.verifier_model}`.")

    missed = [c for c in report.cases if not c.caught]
    examples = [c for c in report.cases if c.caught][:3] + missed
    with st.expander("Ver ejemplos de preguntas saboteadas", icon=":material/bug_report:"):
        for case in examples:
            verdict = "✅ Detectada" if case.caught else "⚠️ No detectada"
            if case.reason == "ill_posed":
                finding = "el Verificador avisó que la pregunta no tiene una única opción correcta"
            else:
                finding = (
                    f"respuesta guardada: {case.key}, el Verificador eligió: {case.verifier_option}"
                )
            change = case.change.replace("->", "→")
            st.markdown(f"**{verdict}** · cambiamos {change} · {finding}")
            st.markdown(f"> {case.stem}")
            st.caption(case.verifier_reasoning)
            st.divider()
        if missed:
            st.caption(
                "Una pregunta «no detectada» puede no ser un fallo: a veces el número cambiado "
                "no altera la respuesta (por ejemplo, un dato que no se usa)."
            )


def _comparison(scores, production_model: str) -> None:
    """Same sabotaged questions, other models: the choice of Verifier is measured, not guessed."""
    if len(scores) < 2:
        return
    st.subheader("¿Da igual qué modelo verifica?")
    st.markdown(
        f"No. Repetimos la prueba con otros modelos, sobre las **mismas {scores[0].total} "
        "preguntas saboteadas**:"
    )
    rows = [
        f"| `{s.model}`{' (el que usamos)' if s.model == production_model else ''} "
        f"| {s.caught} de {s.total} | {s.caught / s.total:.0%} |"
        for s in scores
    ]
    st.markdown("\n".join(["| Verificador | Errores detectados | Tasa |", "|---|---|---|", *rows]))

    weakest = scores[-1]
    if not weakest.missed:
        return
    case = weakest.missed[0]
    with st.expander(
        "Ver un error que un Verificador más débil dejó pasar", icon=":material/gpp_bad:"
    ):
        st.markdown(f"Cambiamos {case.change.replace('->', '→')} en esta pregunta:")
        st.markdown(f"> {case.stem}")
        st.markdown(
            f"`{weakest.model}` aprobó la respuesta guardada ({case.key}), aunque ya no era "
            "válida. Este fue su razonamiento:"
        )
        st.text(case.verifier_reasoning)
    st.caption(
        "Es una muestra pequeña, y a veces el número cambiado no altera la respuesta. Aun así, "
        "muestra por qué conviene medir a un modelo antes de confiarle la verificación."
    )
