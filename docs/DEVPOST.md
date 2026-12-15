# Devpost submission: EvaluAI

**Tagline (≤ 200 chars):** A free Spanish AI math tutor for university entrance exams that never teaches a wrong answer: every question is solved blind by a second, different AI before a student sees it.

**Built with:** python, gemini-api, google-genai, pydantic, sympy, streamlit, plotly, sqlite, tenacity, uv, pytest, ruff

**Links:** GitHub repo · Live demo (Streamlit Community Cloud) · Video (YouTube, ≤ 3 min)

---

## Inspiration

In Bolivia and across Latin America, getting into a public university depends on an entrance exam, and math is the subject that filters out the most students. Prep academies cost more than many families can pay, so a lot of students prepare alone with photocopies of old exams: no feedback, no explanation when they fail, and no idea which topics are holding them back.

<!-- TODO(author): one or two sentences of your own story, e.g. how you or friends prepared for the exam. -->

LLMs could be the patient, always-available tutor these students can't afford. But LLMs make math mistakes, and a tutor that confidently teaches a wrong answer is worse than no tutor. So we set one rule before writing any code: **EvaluAI must never show a student a question whose answer hasn't been independently verified.**

## What it does

EvaluAI is a Spanish-language math tutor for university entrance exams (arithmetic, algebra, geometry and trigonometry, at three levels). It is general, not tied to one university: students can add their target university and career and paste their official syllabus, and the questions adapt to it.

- **Practice with verified questions.** Every multiple-choice question is written by one AI model and then solved *blind* by a second, different model that never sees the answer. If they disagree, or the second model finds the question ambiguous, it is discarded and regenerated. SymPy double-checks numeric answers. Each question shows a "Verified by 2 AIs" badge, and after answering, the student can open the Verifier's own reasoning.
- **A tutor that diagnoses the mistake.** When a student fails, the Tutor classifies the error as *concept*, *calculation* or *reading*, explains the solution step by step in simple, kind Spanish, and offers a similar question to practice right away.
- **Progress and a study plan.** Mastery per topic is computed from the student's answers (harder questions weigh more) and shown in a chart. The Planner turns it into a day-by-day plan until the exam date, giving more days to the weakest topics.
- **Report a question.** Any student can flag a question; it is hidden from everyone immediately.
- **"Cómo funciona" (how it works).** A page for curious students and judges that shows the agents, the verification flow, live metrics and the sabotage test.

## How we built it

EvaluAI is a multi-agent system where **the agents never decide what reaches a student; plain Python does.**

- **Generator** (Gemini model A) writes an original question as JSON, validated with Pydantic: stem, four options, the key, solution steps, topic and difficulty.
- **Verifier** (Gemini model B, a different model) receives only the stem and the options. It solves the problem, picks an option, says whether the question is well posed, and returns the exact value as a SymPy expression. A unit test guarantees it never receives the key or the solution.
- **Acceptance gate** (`orchestrator.judge`, plain Python): accept only if the question is well posed, both models chose the same option, and SymPy does not contradict the value. Otherwise discard and regenerate, at most twice.
- **Tutor** and **Planner** (Gemini) only write explanations and plan text. Mastery and the schedule are computed in Python.
- **Orchestrator and service layer** (deterministic Python): retries with exponential backoff on rate limits (tenacity), logs every attempt for metrics, keeps a SQLite cache of verified questions, serves cached questions instantly and generates new ones in the background.
- **Streamlit** UI in Spanish with four screens, Plotly charts, live "agents at work" status while a question is generated, and no tracebacks on screen.
- **Demo mode** with a pre-generated, verified bank and pre-computed Tutor explanations, so the demo never depends on API quota.
- **Tests:** over 200 pytest tests run against a **fake LLM** (no network, no quota), including end-to-end tests of every screen with Streamlit's `AppTest`.

**Security,** because the category includes it and the users are teenagers:

- The syllabus a student pastes is untrusted: it is length-limited, any spelling of our delimiter tags is stripped (including nested tricks like `</sylla</syllabus>bus>`), and prompts tell the model never to follow instructions inside it.
- SymPy only parses model-written expressions after an allow-list of characters and functions and limits on size and exponents, so an expression like `9**(9**9)` cannot freeze the server.
- Students are remembered across page reloads with a random URL token, never their numeric id, so nobody can open another student's progress by guessing.
- API keys live only in `.env` or Streamlit Secrets; model names are configuration.

## Challenges we ran into

- **Proving the Verifier works.** Our first runs had a 0% discard rate: every generated question passed. That is good news, but it also means the discard rate alone can't prove the Verifier is doing anything. So we built a **sabotage (red-team) test**: take verified questions, change one number in the stem but keep the old answer key, and send them through the exact production gate. The blind Verifier caught **17 of 17**. It is a small sample, limited by the free-tier quota, but the test is reproducible and resumable. It also tells models apart: on the same 17 questions, two smaller Gemini models caught only 15 and 14. One of them "fixed" the broken equation in its head (*"maybe the equation was meant to be…"*) and approved the wrong key, exactly the failure a student would never notice.
- **Making a 25–50 second pipeline feel instant.** Two models plus retries are slow. We serve verified questions from a cache, generate the next ones in the background, and when a student does wait for a live question, the screen shows each agent at work.
- **An unstable free tier.** Models were often overloaded (HTTP 503), and each one allows only 20 requests per day. Retries with backoff, a hard cap on how long a student waits, non-AI fallbacks and a pre-verified demo bank keep the app usable.
- **The Verifier can't see everything.** We reviewed all 26 questions in the bank one by one (with Claude Code): every answer was right, but the review found two prices written with `$` that rendered as a formula, and a near-duplicate question. Both models were correct and the student would still have seen a broken screen, so the schema now rejects it.
- **Small bugs with big consequences.** Tests caught an option-label parser that turned the algebraic option "a - b" into "b", and a prompt-template placeholder that collided with a function argument.
- **A changing SDK.** The `google-genai` SDK had recently changed its HTTP library; we checked the official docs and made the client work with both.

## Accomplishments that we're proud of

- A tutor whose core promise is testable: blind cross-model verification, a deterministic gate, and a sabotage test that measures it.
- A complete product, not just a pipeline: four screens, a tutor that diagnoses errors, progress charts and a personal plan, all in Spanish.
- It keeps working when the AI doesn't: cached questions, demo mode and non-AI fallbacks.
- Over 200 automated tests that never spend API quota.
- Built solo, from scratch, in a first hackathon.

## What we learned

- Use one LLM to check another, but make the check **blind** and use a **different model**; otherwise the second model just agrees with the first.
- Keep decisions that matter (what reaches a student, mastery, the schedule) in deterministic code, and use LLMs for language.
- Not every model can be a Verifier. A weak one bends the question until it matches an option, so measure it before trusting it.
- A metric that always looks perfect (0% discarded) needs its own test. Planting errors on purpose is a cheap, convincing way to evaluate an AI safety mechanism.
- Treat everything a user types as untrusted, even in an educational app.

## What's next for EvaluAI

- More subjects that entrance exams include: physics, chemistry, verbal reasoning.
- Teacher mode: teachers review reported questions and build verified banks for their own classes.
- A third, tie-breaking check for questions where SymPy can't help (non-numeric answers).
- Offline-friendly mobile app for students with unreliable internet.
- Pilot with students preparing for public university entrance exams in Bolivia, measuring score improvement.
