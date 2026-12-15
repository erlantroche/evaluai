# EvaluAI

**A free, Spanish-language AI math tutor for Latin American students preparing for university entrance exams, built so it never teaches a wrong answer.**

Every question is solved independently by a second, *different* AI model before a student ever sees it. If the two models disagree, the question is thrown away.

> Built from scratch, solo, for **GenHacks 2026**: *AI, Agentic Systems, Cybersecurity and Dev Tools*.
>
> **Live demo:** _coming soon_ · **Video (3 min):** _coming soon_

| Practice | The Tutor explains a mistake |
|---|---|
| ![Practice screen](docs/screenshots/practice.png) | ![Tutor explanation](docs/screenshots/tutor.png) |
| **Progress per topic** | **Sabotage test of the Verifier** |
| ![Progress screen](docs/screenshots/progress.png) | ![Sabotage test](docs/screenshots/sabotage-test.png) |

---

## The problem

In Bolivia and across Latin America, admission to public universities depends on an entrance exam, and math is the subject that filters out the most students. Prep academies are expensive, so many students study alone from photocopied old exams, with no feedback and no idea which topics they are actually failing.

LLMs could be the patient tutor those students can't pay for, but they make math mistakes. A tutor that confidently explains a wrong answer does more harm than no tutor at all.

## What EvaluAI does

1. **Personalized practice.** The student gives their name, exam date and, optionally, their target university/career and the official math syllabus. Questions adapt to the syllabus.
2. **Only cross-verified questions.** Each multiple-choice question (arithmetic, algebra, geometry, trigonometry; three levels) is written by one model and solved blind by another. SymPy double-checks numeric answers.
3. **A tutor that diagnoses the mistake.** When the student fails, the Tutor tells them whether it was a *concept*, *calculation* or *reading* error, and explains the solution step by step in simple, kind Spanish. Then it offers a similar question.
4. **Progress and a study plan.** Mastery per topic is computed in Python from the student's history (no AI guessing), and the Planner writes a day-by-day plan up to the exam date, giving more time to the weakest topics.
5. **Students can report a question.** A reported question is hidden from everyone immediately.

## How it works

```mermaid
flowchart LR
    S([Student]) --> O[Orchestrator<br/>deterministic Python]
    O -->|topic, level, syllabus| G[Generator<br/>model A]
    G -->|stem + options only| V[Verifier<br/>model B, never sees the answer]
    V --> J{Same answer?<br/>well posed?}
    J -->|no| X[Discard and regenerate<br/>max 2 retries] --> G
    J -->|yes| M[SymPy exact check]
    M -->|fails| X
    M -->|passes| DB[(SQLite<br/>verified bank)]
    DB --> S
    S -->|wrong answer| T[Tutor<br/>error type + steps]
    S -->|history| P[Planner<br/>mastery in Python,<br/>plan text by LLM]
```

| Agent | Model | What it does |
|---|---|---|
| **Generator** | `GEMINI_MODEL_GENERATOR` | Writes an original question (stem, 4 options, key, solution steps) as JSON validated by Pydantic. |
| **Verifier** | `GEMINI_MODEL_VERIFIER` (a different model) | Receives **only the stem and options**, solves it, picks an option and flags ill-posed questions. Also returns the exact value as a SymPy expression. |
| **Tutor** | Generator model | Classifies the student's error (concept / calculation / reading) and explains step by step. |
| **Planner** | Generator model | Writes the activities of a day-by-day plan. The schedule and mastery scores are computed in Python. |
| **Orchestrator** | none: plain Python | Wires the agents, retries, discards, logs every attempt and persists to SQLite. An LLM never decides what reaches a student. |

### Design decisions

- **Blind cross-model verification.** Two different models rarely make the *same* mistake on the same problem. The Verifier never receives the answer key or the solution, so it cannot just agree with the Generator. A test enforces this.
- **Cache first, then live.** Verified questions are served instantly from SQLite. New ones are generated in the background, and the screen shows each agent at work while a live question is being made.
- **Graceful degradation.** If the API is slow (75 s for a question, 40 s for a text), runs out of quota or fails, the app serves an already verified question, and the Tutor and Planner fall back to non-AI explanations and plans. No tracebacks reach the screen.
- **Demo mode.** `DEMO_MODE=true` serves a pre-generated, verified bank (`data/demo_questions.json`) with pre-computed Tutor explanations, so the demo never depends on quota.

## Measuring the Verifier

| Metric | Value |
|---|---|
| Generated questions discarded by the gate | 0 of 27 (0%) |
| API calls per accepted question | 2.6 (2 is the minimum; the rest are retries) |
| Average time to generate + verify one question | 41 s (cached questions are instant) |
| **Planted errors caught (red-team test)** | **17 of 17 (100%)** |

Another 10 generation runs were cut short by Gemini outages or the free-tier quota; they are reported apart and not included in the averages.

A 0% discard rate raises a fair question: *does the Verifier ever reject anything?* So we test it on purpose. `uv run evaluai redteam` takes questions that already passed, **changes one number in the stem while keeping the old answer key**, so the question no longer matches its key, and sends it through the exact same gate used in production (`orchestrator.judge`). The blind Verifier has to notice. The result is saved to `data/redteam.json` and shown on the app's *Cómo funciona* page, with examples. It is a small sample: the free tier allows 20 Verifier requests per day, so the run covers the first 17 questions of the bank, in order. `evaluai redteam` resumes where it stopped and never re-asks an answered case, so results can't be re-rolled.

**Does the choice of Verifier matter?** Yes. We gave other models the same 17 sabotaged questions (`evaluai redteam --compare`):

| Verifier | Planted errors caught |
|---|---|
| **`gemini-4-hydrogen`** (the one we use) | **17 of 17** |
| `gemma-4-31b-it` (accurate, but 34–74 s per question when we timed it) | 16 of 17 |
| `gemini-3.5-flash-lite` | 15 of 17 |
| `gemini-3.1-flash-lite` | 14 of 17 |

The misses are instructive. Asked to solve 3cos(x) − √3 = 0, which none of the options satisfies, `gemini-3.1-flash-lite` reasoned *"maybe the equation was meant to be 2\*cos(x) - sqrt(3) = 0?"* and approved the old key: a weak Verifier repairs the question until it fits an option. SymPy can't help there, because it checks the Verifier's value, not the question. This is a small sample, and in one case that all three other models missed (a right angle changed to 108°) the old key still follows from the rest of the statement.

## Security

The hackathon category includes cybersecurity, and a tutor for teenagers must be safe:

- **Prompt injection:** the syllabus a student pastes is treated as untrusted data. It is length-limited, stripped of anything that could close its delimiter tag, and the system prompts say never to follow instructions inside it.
- **Safe SymPy:** model-written expressions are checked against an allow-list of characters and function names, with limits on length, powers and exponents, before parsing. Inputs like `9**(9**9)` are rejected in under a millisecond.
- **Unguessable student links:** the student's session survives a page reload through a random URL token, never the numeric id, so nobody can open another student's progress by changing a number.
- **Secrets:** the API key lives only in `.env` (git-ignored) or Streamlit Cloud Secrets. Model names are configuration, never hard-coded.
- **No error leaks:** Streamlit is configured to hide error details; every page is wrapped to show a friendly message and log the details server-side.

## Run it locally

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/erlantroche/evaluai.git && cd evaluai
uv sync
cp .env.example .env        # then fill in GEMINI_API_KEY and two different model names
uv run streamlit run app.py
```

No API key? Set `DEMO_MODE=true` in `.env`: the app runs on the verified demo bank. The public demo also runs this way, because the Gemini free tier allows only 20 requests per model per day.

Command line:

```bash
uv run evaluai generate -n 10     # generate 10 cross-verified questions
uv run evaluai stats              # discard rate, API calls and time per question
uv run evaluai redteam            # plant errors and measure how many the gate catches
uv run evaluai redteam --compare  # same test for another GEMINI_MODEL_VERIFIER
uv run evaluai prepare-demo       # pre-compute Tutor feedback and export the demo bank
```

### Tests

```bash
uv run ruff format . && uv run ruff check . && uv run pytest
```

The test suite runs against a **fake LLM** (no network, no quota): agents, orchestrator, retries, SymPy safety, the red-team gate, the database, and the four Streamlit screens end to end with `AppTest`.

## Project structure

```
app.py                  Streamlit entry point
src/evaluai/
  orchestrator.py       deterministic pipeline and the acceptance gate
  agents/               generator, verifier, tutor, planner
  prompts/              prompt templates (Markdown)
  llm.py                Gemini client with retries and usage stats
  math_check.py         safe SymPy verification
  redteam.py            planted-error evaluation of the gate
  service.py            the single entry point used by the UI (cache, live, demo)
  db.py                 SQLite: question bank, students, answers, metrics
  ui/                   the four screens
data/                   demo question bank and red-team results
tests/                  pytest suite with a fake LLM
docs/                   AI disclosure, Devpost text, video script
```

## Built with

Python · Gemini API (`google-genai`) · Pydantic · SymPy · Streamlit · Plotly · SQLite · tenacity · uv · pytest · ruff

## AI disclosure

EvaluAI uses the Gemini API at runtime, and it was built with the help of Claude Code. Details in [docs/AI_DISCLOSURE.md](docs/AI_DISCLOSURE.md).

## License

[MIT](LICENSE)
