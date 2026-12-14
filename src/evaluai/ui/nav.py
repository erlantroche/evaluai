"""Page registry, so pages can link to each other without import cycles."""

from __future__ import annotations

import streamlit as st

from evaluai.ui import common

_PAGES: dict[str, st.Page] = {}


def build() -> list[st.Page]:
    from evaluai.ui import home, how, practice, progress

    _PAGES.update(
        home=st.Page(
            common.safe_page(home.render),
            title="Inicio",
            icon=":material/home:",
            url_path="inicio",
            default=True,
        ),
        practice=st.Page(
            common.safe_page(practice.render),
            title="Práctica",
            icon=":material/edit_note:",
            url_path="practica",
        ),
        progress=st.Page(
            common.safe_page(progress.render),
            title="Progreso y plan",
            icon=":material/monitoring:",
            url_path="progreso",
        ),
        how=st.Page(
            common.safe_page(how.render),
            title="Cómo funciona",
            icon=":material/hub:",
            url_path="como-funciona",
        ),
    )
    return list(_PAGES.values())


def page(name: str) -> st.Page:
    return _PAGES[name]
