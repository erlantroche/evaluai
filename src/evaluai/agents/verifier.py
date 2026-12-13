"""Verifier agent: solves a question blind, with a different model than the Generator."""

from __future__ import annotations

from dataclasses import dataclass

from evaluai import prompts
from evaluai.llm import LLMClient
from evaluai.schemas import LETTERS, VerifierAnswer


@dataclass
class VerifierAgent:
    llm: LLMClient
    model: str

    def solve(self, stem: str, options: list[str]) -> VerifierAnswer:
        """Solve from the stem and options only: the expected answer is never passed in."""
        prompt = prompts.render(
            "verifier_user",
            stem=stem,
            options="\n".join(
                f"{letter}) {option}" for letter, option in zip(LETTERS, options, strict=True)
            ),
        )
        return self.llm.generate(
            model=self.model,
            system=prompts.load("verifier_system"),
            prompt=prompt,
            schema=VerifierAnswer,
        )
