"""EvaluAI: Streamlit entry point.  Run with:  uv run streamlit run app.py"""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import streamlit as st

# Make `src/` importable even where the project is not installed (e.g. Streamlit Cloud).
SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from evaluai.ui import common, nav  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")


def secrets_to_env() -> None:
    """Expose top-level Streamlit Secrets (Streamlit Cloud) as env vars for `config.py`.

    Real environment variables win, so a local `.env` or the test setup is never overridden.
    """
    if not st.secrets.load_if_toml_exists():
        return
    for key, value in st.secrets.to_dict().items():
        if key.isupper() and isinstance(value, str | bool | int | float):
            os.environ.setdefault(key, str(value))


secrets_to_env()

st.set_page_config(
    page_title="EvaluAI · Tutor de matemáticas",
    page_icon=":material/school:",
    layout="centered",
)

try:
    service = common.get_service()
except Exception:
    logging.getLogger("evaluai.ui").exception("Could not start the service")
    st.error(
        "No pudimos iniciar EvaluAI. Intenta de nuevo en unos minutos.",
        icon=":material/error:",
    )
    st.stop()

common.sync_student_url(service)
page = st.navigation(nav.build(), position="top")
common.sidebar(service)
page.run()
