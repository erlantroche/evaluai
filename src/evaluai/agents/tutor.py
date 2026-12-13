"""Tutor agent: classifies the student's mistake and explains the solution kindly."""

from __future__ import annotations

from dataclasses import dataclass

from evaluai import prompts
from evaluai.llm import LLMClient
from evaluai.schemas import LETTERS, Question, TutorFeedback


@dataclass
class TutorAgent:
    llm: LLMClient
    model: str

    def explain(self, question: Question, chosen_option: str) -> TutorFeedback:
        options = question.option_map()
        prompt = prompts.render(
            "tutor_user",
            stem=question.stem,
            options="\n".join(f"{letter}) {text}" for letter, text in options.items()),
            correct=f"{question.correct_option}) {question.correct_text}",
            chosen=f"{chosen_option}) {options[chosen_option]}",
            solution="\n".join(f"{i}. {step}" for i, step in enumerate(question.solution_steps, 1)),
        )
        return self.llm.generate(
            model=self.model,
            system=prompts.load("tutor_system"),
            prompt=prompt,
            schema=TutorFeedback,
        )


def fallback_feedback(question: Question, chosen_option: str) -> TutorFeedback:
    """Explanation without the LLM (demo mode or API down): the verified solution steps."""
    if chosen_option not in LETTERS:
        raise ValueError(f"invalid option: {chosen_option}")
    return TutorFeedback(
        error_type="concept",  # placeholder: not recorded, the mistake was not classified
        diagnosis=(
            f"Elegiste {chosen_option}, pero la respuesta correcta es "
            f"{question.correct_option}. Revisemos juntos la solución."
        ),
        explanation_steps=list(question.solution_steps),
        tip="Vuelve a leer el enunciado y comprueba cada paso antes de elegir.",
        encouragement="¡Cada error es una oportunidad para aprender algo nuevo!",
    )
