"""Plotly figures (pure functions, easy to test)."""

from __future__ import annotations

import plotly.graph_objects as go

from evaluai.agents.planner import STRONG, WEAK, TopicMastery
from evaluai.schemas import TOPIC_LABELS_ES

# Status palette: the level word is always printed next to the bar, so color never
# carries the meaning alone (colorblind-safe by redundancy).
LEVEL_COLORS = {
    "Débil": "#dc3c3d",
    "En progreso": "#fbb315",
    "Dominado": "#0aac23",
    "Sin datos": "#c2c2c2",
}
REFERENCE_INK = "#666666"


def mastery_figure(mastery: list[TopicMastery]) -> go.Figure:
    """Horizontal bars: mastery % per topic, colored by level, with the two thresholds."""
    rows = list(reversed(mastery))  # Plotly draws the first category at the bottom
    values = [round(m.mastery * 100) if m.attempts else 0 for m in rows]
    fig = go.Figure(
        go.Bar(
            orientation="h",
            x=values,
            y=[f"<b>{TOPIC_LABELS_ES[m.topic]}</b><br>{m.level}" for m in rows],
            width=0.4,
            marker={
                "color": [LEVEL_COLORS[m.level] for m in rows],
                "cornerradius": 4,
                "line": {"width": 0},
            },
            text=[f"{v}%" if m.attempts else "—" for v, m in zip(values, rows, strict=True)],
            textposition="outside",
            cliponaxis=False,
            customdata=[[TOPIC_LABELS_ES[m.topic], m.level, m.correct, m.attempts] for m in rows],
            hovertemplate=(
                "<b>%{customdata[0]}</b><br>Dominio: %{x}%<br>Nivel: %{customdata[1]}"
                "<br>Correctas: %{customdata[2]} de %{customdata[3]}<extra></extra>"
            ),
        )
    )
    for threshold, name in ((WEAK, "En progreso"), (STRONG, "Dominado")):
        fig.add_vline(
            x=threshold * 100,
            line={"dash": "dash", "width": 1.5, "color": REFERENCE_INK},
            annotation={
                "text": f"{name} {round(threshold * 100)}%",
                "font": {"size": 11, "color": REFERENCE_INK},
            },
            annotation_position="top",
        )
    fig.update_layout(
        height=300,
        margin={"l": 0, "r": 30, "t": 30, "b": 10},
        showlegend=False,
        xaxis={
            "range": [0, 105],
            "tickvals": [0, 25, 50, 75, 100],
            "ticksuffix": "%",
            "fixedrange": True,
        },
        yaxis={"fixedrange": True},
    )
    return fig
