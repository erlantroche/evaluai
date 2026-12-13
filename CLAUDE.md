# CLAUDE.md — EvaluAI

Multi-agent AI tutor for Latin American students preparing university entrance exams (in Spanish).
Built from scratch for **GenHacks 2026** (Devpost), category *AI, Agentic Systems, Cybersecurity, and Dev Tools*.

---

## 1. Working agreement

- **Talk to the user in Spanish.** Code, commits, comments and docs in **English**. App UI text in **Spanish**.
- User: 2nd-semester AI Engineering student (Bolivia), intermediate Python, Linux, solo, first hackathon.
- Priority: **speed with quality**. Working well > many features.
- Explanations: **2–3 lines max**. At the end of each day, give a short summary of key concepts (judges may ask).
- Ask for approval **only** on big decisions: architecture, new libraries, scope changes. Do everything else directly.
- Use **parallel subagents** when tasks are independent.
- Frequent commits, **Conventional Commits** in English. **Never push without asking.**
- If something takes **> 30 min**, warn the user and propose a simpler version.
- If a library may have changed (especially the `google-genai` SDK), **check official docs before using it**.

### Secrets (hard rule)
- NEVER put keys in code, commits, logs, tests or screenshots.
- Keys live in `.env` (git-ignored); document variables in `.env.example`.
- Never ask the user to paste a key in chat: tell them which file/variable to fill in.
- Streamlit Cloud: key goes in the app's **Secrets**.

### Before every commit
```bash
uv run ruff format . && uv run ruff check . && uv run pytest
```

---

## 2. Hackathon rules (mandatory)

- Official deadline: **Dec 26, 2026, 18:00 Bolivia time**. Personal goal: **submitted Tuesday Dec 15, 2026 at night**.
- Solo participation (allowed). Project created from scratch during the hackathon.
- **All AI tools used must be disclosed** (including Claude Code) → `docs/AI_DISCLOSURE.md`.
- Deliverables: Devpost page, YouTube video **≤ 3 min**, **public** GitHub repo.
- Judging (25% each): impact, technical execution, creativity, presentation.

---

## 3. The product

**Problem:** many students can't afford prep academies and don't know which topics they fail.
**Solution:** general (not tied to one university) Spanish-language tutor. Student may give their target
university/career and paste their syllabus to personalize questions.

### Agents
1. **Generator** — original multiple-choice questions (A–D) by topic and difficulty (1–3), adapted to the
   syllabus if provided. Output JSON validated with Pydantic:
   `stem, options, correct_option, solution_steps, topic, difficulty`.
2. **Verifier** — uses a **different model** than the Generator. Receives **only stem + options** (never the
   answer), solves independently, and compares. Mismatch → discard and regenerate (**max 2 retries**).
   Extra check with **sympy** when possible. **This is the key differentiator: never teach wrong answers.**
3. **Tutor** — when the student fails: classifies the error type (**concept, calculation, reading**) and
   explains step by step in simple, kind Spanish. Offers a similar question.
4. **Planner** — mastery per topic computed **in Python** from history; the LLM only writes a day-by-day
   study plan until the exam date.
- **Orchestrator** — deterministic Python (NOT an LLM): wires agents, handles errors, persists to SQLite.
- Students can **report** a question as wrong.
- Questions must be **original**: never copy real exams or textbooks.

### Metrics (shown in README/UI)
- % of questions discarded by the Verifier
- API calls per accepted question
- Average generation time

---

## 4. Scope (strict MVP)

- **Math only**: arithmetic, algebra, geometry, trigonometry.
- **4 screens** (Streamlit, Spanish, responsive, loading messages, no tracebacks on screen):
  1. **Inicio** — name, target university/career (optional), exam date, syllabus (optional).
  2. **Práctica** — question → answer → explanation → "Otra similar" → "Reportar pregunta".
  3. **Progreso + Plan** — mastery chart per topic (Plotly) + day-by-day plan.
  4. **Cómo funciona** — visual explanation of agents and cross-verification (for judges).
- `DEMO_MODE=true` → ~30 pre-generated, verified questions (`data/demo_questions.json`) so the demo never
  runs out of quota.
- **Out of scope:** other subjects, password accounts, fallback models.

---

## 5. Stack

- Python 3.11+ managed with **uv** + `pyproject.toml`
- **Gemini API** (free tier) via SDK **`google-genai`**
  - Env vars: `GEMINI_API_KEY`, `GEMINI_MODEL_GENERATOR`, `GEMINI_MODEL_VERIFIER` (two different models,
    exact names copied by the user from AI Studio). **Never hard-code model names.**
  - Missing variable → clear, friendly error.
- Pydantic v2, sympy, Streamlit, SQLite, python-dotenv, tenacity (retries on 429), Plotly
- pytest with a **fake LLM** (tests never spend real quota), ruff
- SQLite cache of verified questions
- Public GitHub repo; deploy on **Streamlit Community Cloud**

---

## 6. Repository layout

```
app.py                      # Streamlit entry point
src/evaluai/
  config.py                 # env loading + validation
  llm.py                    # Gemini client (retries, metrics) + LLM protocol
  schemas.py                # Pydantic models
  orchestrator.py           # deterministic pipeline
  db.py                     # SQLite persistence + cache
  math_check.py             # sympy verification
  agents/                   # generator, verifier, tutor, planner
  prompts/                  # prompt templates
data/demo_questions.json
tests/
docs/AI_DISCLOSURE.md, docs/DEVPOST.md, docs/VIDEO_SCRIPT.md
README.md                   # English, with Mermaid diagram, screenshots, metrics
```

---

## 7. Plan & definition of done

| Day | Goal | Done when |
|---|---|---|
| **Sun Dec 13** — engine | env, repo, skeleton, config, Gemini client w/ retries, schemas, Generator, Verifier, math_check, Orchestrator, SQLite, tests | From the console: generate 10 verified questions, saved to DB, discard % printed |
| **Mon Dec 14** — product | Tutor, Planner, 4 Streamlit screens, DEMO_MODE, friendly error handling | A student uses the app end to end with no errors |
| **Tue Dec 15** — launch | AM: public GitHub + Streamlit Cloud + README. PM: AI_DISCLOSURE, DEVPOST (Inspiration, What it does, How we built it, Challenges, Accomplishments, What we learned, What's next), VIDEO_SCRIPT (≤ 3 min, exact timings). Night: record + submit | Submitted on Devpost |
