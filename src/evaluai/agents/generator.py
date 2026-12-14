"""Generator agent: writes original multiple-choice questions."""

from __future__ import annotations

import re
from dataclasses import dataclass

from evaluai import prompts
from evaluai.llm import LLMClient
from evaluai.schemas import TOPIC_LABELS_ES, Question, Topic

MAX_USER_TEXT = 4000

SUBTOPICS: dict[str, tuple[str, ...]] = {
    "arithmetic": (
        "fractions and decimals",
        "percentages",
        "ratios and proportions",
        "powers and roots",
        "LCM and GCD",
        "word problems with operations",
    ),
    "algebra": (
        "linear equations",
        "quadratic equations",
        "systems of two linear equations",
        "factoring and algebraic identities",
        "inequalities",
        "exponent laws",
        "functions and their values",
    ),
    "geometry": (
        "areas and perimeters",
        "Pythagorean theorem",
        "angles and parallel lines",
        "circles: arc length, area, sectors",
        "similar triangles",
        "volumes of solids",
    ),
    "trigonometry": (
        "trigonometric ratios in right triangles",
        "values at notable angles",
        "basic identities",
        "degree and radian conversion",
        "law of sines and law of cosines",
        "simple trigonometric equations",
    ),
}


# Any spelling of our data-block tags: case, spaces or attributes (</SYLLABUS >, <reference x>).
_DATA_TAG = re.compile(r"<\s*/?\s*(?:syllabus|reference)\b[^>]*>", re.IGNORECASE)


def sanitize_user_text(text: str, limit: int = MAX_USER_TEXT) -> str:
    """Truncate student text and strip tags it could use to escape its data block.

    Repeats until stable, so nested tricks like "</sylla</syllabus>bus>" cannot rebuild a tag.
    """
    previous = None
    while previous != text:
        previous, text = text, _DATA_TAG.sub("", text)
    return text.strip()[:limit]


@dataclass
class GeneratorAgent:
    llm: LLMClient
    model: str

    def generate(
        self,
        topic: Topic,
        difficulty: int,
        *,
        subtopic: str,
        syllabus: str = "",
        target: str = "",
        similar_to: str = "",
    ) -> Question:
        similar = ""
        if similar_to:
            similar = (
                "Write a question that practices the same concept as this one, with different "
                "numbers and context:\n<reference>\n"
                + sanitize_user_text(similar_to, 1500)
                + "\n</reference>"
            )
        prompt = prompts.render(
            "generator_user",
            topic=topic,
            topic_es=TOPIC_LABELS_ES[topic],
            subtopic=subtopic,
            difficulty=difficulty,
            target=sanitize_user_text(target, 200) or "not specified",
            syllabus=sanitize_user_text(syllabus) or "(none)",
            similar=similar,
        )
        question = self.llm.generate(
            model=self.model,
            system=prompts.load("generator_system"),
            prompt=prompt,
            schema=Question,
        )
        # The orchestrator decides topic and difficulty, not the model.
        return question.model_copy(update={"topic": topic, "difficulty": difficulty})
