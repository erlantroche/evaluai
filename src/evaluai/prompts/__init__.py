"""Prompt templates stored as Markdown files next to this module.

Placeholders use `{{name}}` (not str.format) so LaTeX braces in prompts are safe.
"""

from __future__ import annotations

from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent


@cache
def load(name: str) -> str:
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def render(template: str, /, **values: object) -> str:
    text = load(template)
    for key, value in values.items():
        text = text.replace("{{" + key + "}}", str(value))
    return text
