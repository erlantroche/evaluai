"""Tests for evaluai.math_check: safe numeric parsing and the SymPy answer check."""

import math
import time

import pytest

from evaluai.math_check import MAX_EXPR_LENGTH, check, to_number
from evaluai.schemas import Question

TRIG_OPTIONS = ["√3/2", "1/2", "√2/2", "1"]


def make_question(options, correct="A") -> Question:
    return Question(
        stem="Pregunta de prueba",
        options=options,
        correct_option=correct,
        solution_steps=["paso"],
        topic="trigonometry",
        difficulty=2,
    )


# --- to_number -------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("5", 5.0),
        ("-3", -3.0),
        ("2√3", 2 * math.sqrt(3)),
        ("√3/2", math.sqrt(3) / 2),
        ("$\\frac{\\sqrt{3}}{2}$", math.sqrt(3) / 2),
        ("π/4", math.pi / 4),
        ("45°", 45.0),
        ("x = 5", 5.0),
        ("3,5", 3.5),  # Spanish decimal comma
        ("12 cm²", 12.0),
        ("Bs. 50", 50.0),
        ("sin(pi/6)", 0.5),
        ("2^10", 1024.0),
    ],
)
def test_to_number_parses_numeric_text(text, expected):
    assert to_number(text) == pytest.approx(expected)


@pytest.mark.parametrize(
    "text",
    [
        "",
        "x^2",  # free symbol
        "__import__('os')",  # code injection
        "().__class__",
        "factorial(10**10)",  # function not in the allow-list
        "9**99999999",  # huge exponent
        "9**(9**9)",  # nested huge exponent
        "9^9^9",
        "exp(exp(exp(9)))",
        "sqrt(-1)",  # not a real number
        "1/0",
    ],
)
def test_to_number_rejects_hostile_or_non_numeric_input_quickly(text):
    start = time.perf_counter()
    assert to_number(text) is None
    assert time.perf_counter() - start < 1.0


def test_to_number_rejects_text_longer_than_limit():
    short = "+".join(["1"] * (MAX_EXPR_LENGTH // 2))
    too_long = short + "+1"
    assert len(short) <= MAX_EXPR_LENGTH < len(too_long)
    assert to_number(short) == MAX_EXPR_LENGTH // 2
    assert to_number(too_long) is None


# --- check -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("options", "correct", "expression"),
    [
        (TRIG_OPTIONS, "A", "sqrt(3)/2"),
        (["10 cm²", "12 cm²", "14 cm²", "16 cm²"], "B", "12"),
        (["30°", "45°", "60°", "90°"], "C", "60"),
    ],
)
def test_check_passes_when_value_matches_correct_option(options, correct, expression):
    result = check(make_question(options, correct), expression)
    assert result.status == "passed"
    assert correct in result.detail


def test_check_fails_when_value_matches_another_option():
    result = check(make_question(TRIG_OPTIONS, correct="A"), "1/2")
    assert result.status == "failed"
    assert "matches B" in result.detail


def test_check_fails_when_two_options_have_the_same_value():
    result = check(make_question(["1/2", "0.5", "2", "3"]), "1/2")
    assert result.status == "failed"
    assert "A and B" in result.detail


@pytest.mark.parametrize(
    ("options", "expression"),
    [
        (["triángulo", "cuadrado", "círculo", "rombo"], "1"),  # non-numeric options
        (TRIG_OPTIONS, ""),  # empty expression
        (TRIG_OPTIONS, "x + 1"),  # unusable expression
        (TRIG_OPTIONS, "7"),  # value matches no option
    ],
)
def test_check_skips_when_not_checkable(options, expression):
    assert check(make_question(options), expression).status == "skipped"
