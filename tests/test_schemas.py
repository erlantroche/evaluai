"""Tests for evaluai.schemas: Question validation and helpers."""

import pytest
from pydantic import ValidationError

from evaluai.schemas import Question, VerifierAnswer


def make_question(**overrides) -> Question:
    data = {
        "stem": "¿Cuánto es 2 + 3?",
        "options": ["4", "5", "6", "7"],
        "correct_option": "B",
        "solution_steps": ["2 + 3 = 5"],
        "topic": "arithmetic",
        "difficulty": 1,
    }
    return Question(**(data | overrides))


def test_valid_question():
    q = make_question(stem="  ¿Cuánto es 2 + 3?  ")
    assert q.stem == "¿Cuánto es 2 + 3?"
    assert q.options == ["4", "5", "6", "7"]


def test_option_prefixes_are_stripped():
    q = make_question(options=["A) 5", "b. 6", "C: 7", "d - 8"])
    assert q.options == ["5", "6", "7", "8"]


@pytest.mark.parametrize(
    "options",
    [
        ["a + b", "a - b", "b - a", "2a"],
        ["a - 1", "b) 2", "3", "4"],  # labels not on all four options in order
        ["B) 5", "A) 6", "C) 7", "D) 8"],  # labels out of order
    ],
)
def test_option_text_kept_unless_all_four_are_labelled_in_order(options):
    assert make_question(topic="algebra", options=options).options == options


@pytest.mark.parametrize(
    "options",
    [
        ["5", "5", "6", "7"],
        ["x + 1", "x+1", "2", "3"],  # differ only in whitespace
        ["Pi", "pi", "2", "3"],  # differ only in case
        ["A) 5", "B) 5", "C) 6", "D) 7"],  # equal after prefix stripping
    ],
)
def test_duplicate_options_rejected(options):
    with pytest.raises(ValidationError, match="distinct"):
        make_question(options=options)


@pytest.mark.parametrize("options", [["A) ", "B) 5", "C) 6", "D) 7"], ["   ", "5", "6", "7"]])
def test_empty_option_rejected(options):
    with pytest.raises(ValidationError, match="must not be empty"):
        make_question(options=options)


@pytest.mark.parametrize("options", [[], ["1", "2", "3"], ["1", "2", "3", "4", "5"]])
def test_wrong_number_of_options_rejected(options):
    with pytest.raises(ValidationError):
        make_question(options=options)


@pytest.mark.parametrize("difficulty", [-1, 0, 4])
def test_difficulty_out_of_range_rejected(difficulty):
    with pytest.raises(ValidationError):
        make_question(difficulty=difficulty)


@pytest.mark.parametrize("letter", ["c", " c ", "C"])
def test_correct_option_is_uppercased(letter):
    assert make_question(correct_option=letter).correct_option == "C"


@pytest.mark.parametrize(
    "overrides",
    [
        {"correct_option": "E"},
        {"stem": "   "},
        {"solution_steps": []},
        {"topic": "chemistry"},
    ],
)
def test_other_invalid_fields_rejected(overrides):
    with pytest.raises(ValidationError):
        make_question(**overrides)


def test_correct_index_text_and_option_map():
    q = make_question(options=["A) 4", "B) 5", "C) 6", "D) 7"], correct_option="c")
    assert q.correct_index == 2
    assert q.correct_text == "6"
    assert q.option_map() == {"A": "4", "B": "5", "C": "6", "D": "7"}


def test_verifier_answer_uppercases_chosen_option():
    answer = VerifierAnswer(
        reasoning="2 + 3 = 5", chosen_option="b", well_posed=True, answer_expression="5"
    )
    assert answer.chosen_option == "B"


@pytest.mark.parametrize(
    "stem",
    [
        "Un kilo cuesta $18. Si mezclamos con otro de $16, ¿cuánto cuesta?",  # two prices
        "Un saco cuesta $800.",
        "Si $x = 2$, la entrada cuesta $15 y la otra vale $20 en total.",
    ],
)
def test_dollar_sign_for_money_is_rejected(stem):
    with pytest.raises(ValidationError, match="money"):
        make_question(stem=stem)


def test_dollar_money_is_rejected_in_options_and_steps():
    with pytest.raises(ValidationError, match="money"):
        make_question(options=["$14", "$18", "$20", "$22"])
    with pytest.raises(ValidationError, match="money"):
        make_question(solution_steps=["$x = 20$.", "El precio es de $20."])


@pytest.mark.parametrize(
    "stem",
    [
        r"Un cateto mide $5\text{ cm}$ y el trapecio es $ABCD$.",
        r"Calcula: $$E = \frac{4\cos(60^\circ)}{\operatorname{sen}(30^\circ)}$$",
        r"$$\begin{cases} 2x + y = 11 \\ x - y = 1 \end{cases}$$ Halla $x$.",
        r"Un saco cuesta \$800 y $x = 2$.",
    ],
)
def test_real_math_is_accepted(stem):
    assert make_question(stem=stem).stem == stem


@pytest.mark.parametrize(
    ("raw", "fixed"),
    [
        ("$5 \times 13$", r"$5 \times 13$"),  # "\t" became a TAB in the model's JSON
        ("$32\text{ cm}^2$", r"$32\text{ cm}^2$"),
        ("$\frac{7}{2}$", r"$\frac{7}{2}$"),
        ("$\beta$ y $x \neq 2$", r"$\beta$ y $x \neq 2$"),
        (r"$54\\\pi$", r"$54\pi$"),
        ("Halla $x$:\n\n$$x = 2$$", "Halla $x$:\n\n$$x = 2$$"),  # real line breaks stay
        (
            r"$$\begin{cases} x = 1 \\y = 2 \end{cases}$$",
            r"$$\begin{cases} x = 1 \\y = 2 \end{cases}$$",
        ),
    ],
)
def test_lost_latex_escapes_are_repaired(raw, fixed):
    assert make_question(stem=raw).stem == fixed
