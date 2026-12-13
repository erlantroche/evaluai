"""Deterministic answer check with SymPy.

The Verifier returns `answer_expression`, the exact numeric value it computed.
If the options are numeric, we evaluate both and check that the Verifier's value
matches the Generator's correct option.

Security: the expression is text written by an LLM (that may have read a
user-pasted syllabus), and SymPy parsing uses `eval`. So input is normalized and
then checked against a strict allow-list of characters and function names
before parsing.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Literal

import sympy
from sympy.parsing.sympy_parser import (
    convert_xor,
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

from evaluai.schemas import LETTERS, Question

MAX_EXPR_LENGTH = 120
MAX_POWERS = 2
MAX_EXPONENT = 1000
REL_TOL = 1e-6

_ALLOWED_NAMES: dict[str, object] = {
    "sqrt": sympy.sqrt,
    "pi": sympy.pi,
    "sin": sympy.sin,
    "cos": sympy.cos,
    "tan": sympy.tan,
    "cot": sympy.cot,
    "sec": sympy.sec,
    "csc": sympy.csc,
    "log": sympy.log,
    "ln": sympy.log,
    "exp": sympy.exp,
    "abs": sympy.Abs,
    "e": sympy.E,
}
_ALLOWED_CHARS = re.compile(r"^[0-9a-z+\-*/^().,\s]*$")
_IDENTIFIER = re.compile(r"[a-z]+")
_LONG_NUMBER = re.compile(r"\d{16,}")
_SYMPY_GLOBALS: dict[str, object] = {}
exec("from sympy import *", _SYMPY_GLOBALS)  # noqa: S102 - constant string, standard SymPy setup
_TRANSFORMS = (*standard_transformations, implicit_multiplication_application, convert_xor)

# Text that may decorate a numeric option but does not change its value.
_UNITS = re.compile(
    r"(cm|mm|km|m|u|unidades|grados|°|º|bs|\$|%)?\s*[²³]?$|^\s*(bs\.?|\$)", re.IGNORECASE
)

Status = Literal["passed", "failed", "skipped"]


@dataclass(frozen=True)
class MathCheckResult:
    status: Status
    detail: str


def _normalize(text: str) -> str:
    text = text.strip().strip("$").lower()
    text = text.replace("\\sqrt", "√").replace("\\pi", "π").replace("\\cdot", "*")
    text = text.replace("\\frac{", "(").replace("}{", ")/(").replace("{", "(").replace("}", ")")
    text = text.replace("π", "pi").replace("×", "*").replace("·", "*").replace("÷", "/")
    text = text.replace("−", "-").replace("–", "-")
    text = re.sub(r"√\s*(\d+(?:\.\d+)?|[a-z]+)", r"sqrt(\1)", text)  # √3 -> sqrt(3)
    text = text.replace("√", "sqrt")  # √(x+1) -> sqrt(x+1)
    text = re.sub(r"(\d),(\d)", r"\1.\2", text)  # Spanish decimal comma: 3,5 -> 3.5
    return text


def safe_parse(text: str) -> sympy.Expr | None:
    """Parse a numeric expression, or return None if it is unsafe or not a plain number."""
    if not text or len(text) > MAX_EXPR_LENGTH:
        return None
    expr = _normalize(text)
    if not _ALLOWED_CHARS.match(expr) or _LONG_NUMBER.search(expr):
        return None
    if expr.count("**") + expr.count("^") > MAX_POWERS:
        return None
    if any(name not in _ALLOWED_NAMES for name in _IDENTIFIER.findall(expr)):
        return None
    try:
        value = parse_expr(
            expr,
            local_dict=dict(_ALLOWED_NAMES),
            global_dict={**_SYMPY_GLOBALS, "__builtins__": {}},
            transformations=_TRANSFORMS,
            evaluate=False,  # never build huge exact integers like 9**(10**8)
        )
        if not isinstance(value, sympy.Expr) or value.free_symbols:
            return None
        for node in sympy.preorder_traversal(value):
            if isinstance(node, sympy.Pow) and abs(complex(node.exp.evalf(15))) > MAX_EXPONENT:
                return None
    except Exception:  # noqa: BLE001 - any failure just means "not checkable"
        return None
    return value


def to_number(text: str) -> float | None:
    """Numeric value of an option or expression, e.g. '2√3 cm' -> 3.4641..."""
    if "=" in text:
        text = text.rsplit("=", 1)[1]
    text = _UNITS.sub("", text.strip()).strip()
    expr = safe_parse(text)
    if expr is None:
        return None
    try:
        value = complex(expr.evalf(30))
    except (TypeError, ValueError):
        return None
    if abs(value.imag) > 1e-12 or not math.isfinite(value.real) or abs(value.real) > 1e15:
        return None
    return value.real


def _close(a: float, b: float) -> bool:
    return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-9)


def check(question: Question, answer_expression: str) -> MathCheckResult:
    """Compare the Verifier's computed value with the Generator's correct option.

    - passed: the value matches the correct option (and only that option).
    - failed: the value matches a different option, or two options are equal.
    - skipped: not checkable (non-numeric options or no usable expression).
    """
    values = [to_number(option) for option in question.options]
    if any(value is None for value in values):
        return MathCheckResult("skipped", "options are not all numeric")
    numbers = [v for v in values if v is not None]
    for i in range(4):
        for j in range(i + 1, 4):
            if _close(numbers[i], numbers[j]):
                return MathCheckResult(
                    "failed", f"options {LETTERS[i]} and {LETTERS[j]} have the same value"
                )

    computed = to_number(answer_expression) if answer_expression else None
    if computed is None:
        return MathCheckResult("skipped", "no usable answer expression")

    matches = [LETTERS[i] for i, value in enumerate(numbers) if _close(value, computed)]
    if matches == [question.correct_option]:
        return MathCheckResult("passed", f"value {computed:.6g} matches {question.correct_option}")
    if matches:
        return MathCheckResult("failed", f"value {computed:.6g} matches {matches[0]}")
    return MathCheckResult("skipped", f"value {computed:.6g} matches no option")
