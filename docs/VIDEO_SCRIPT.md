# Video script (target 2:50, hard limit 3:00)

**Setup before recording**

- Run the app locally in live mode (`DEMO_MODE=false`) with a fresh student, browser at 110–125 % zoom, light theme, notifications off.
- Pre-warm: answer nothing yet, but make sure the bank has questions (instant) and that one live generation works.
- Record screen + voice (OBS or the GNOME/KDE recorder). Speak slowly: about 400 words total.
- Cut dead time in editing (especially while a live question is generated: speed it up 3–4× and keep the status box visible).

| Time | On screen | Narration |
|---|---|---|
| **0:00–0:20** | Title card "EvaluAI", then the *Inicio* page | In Bolivia and across Latin America, getting into a public university depends on an entrance exam, and math filters out the most students. Prep academies are expensive, so many students study alone, with no feedback. AI could be their tutor, but AI makes math mistakes. |
| **0:20–0:30** | Zoom on the headline "…un tutor que no te enseña respuestas equivocadas" | EvaluAI is a free Spanish math tutor with one rule: it never shows a student a question whose answer hasn't been independently verified. |
| **0:30–0:50** | Fill in name, target "UMSA – Ingeniería de Sistemas", exam date, paste a short syllabus, click *Empezar a practicar* | Students enter their exam date and, if they want, their university and official syllabus, so questions adapt to their exam. |
| **0:50–1:15** | *Práctica*: choose a topic so a live question is generated; show the status box: Generator writing → Verifier solving blind → SymPy → verified | Here's what happens behind each question. A Generator model writes an original question. Then a *different* model, the Verifier, solves it seeing only the question and the options, never the answer. If they disagree, the question is thrown away. SymPy double-checks the number. |
| **1:15–1:45** | Pick a **wrong** answer, submit. Show the red box, *Tu Tutor te explica*, the error-type badge, the steps and the tip | Let's get one wrong on purpose. The Tutor doesn't just show the answer: it figures out whether I made a concept, calculation or reading mistake, and explains step by step, in simple Spanish. |
| **1:45–1:55** | Open *¿Cómo se verificó esta pregunta?* | And I can see exactly how this question was verified: which models, and the Verifier's own reasoning. |
| **1:55–2:05** | Click *Otra similar*, answer it correctly, show "¡Correcto!" | Then it gives me a similar question, so I practice the same skill right away. |
| **2:05–2:25** | *Progreso y plan*: mastery chart, then *Crear mi plan* and scroll the day cards | My progress is computed in plain Python from my answers, not guessed by an AI. The Planner turns it into a day-by-day plan until my exam, with more time for my weakest topics. |
| **2:25–2:45** | *Cómo funciona*: diagram, metrics, then the **Prueba de sabotaje** metrics and the table comparing Verifiers | How do we know the Verifier works? We sabotaged verified questions on purpose, changing a number but keeping the old answer, and the Verifier caught 17 out of 17. A smaller model let three through. A deterministic Python orchestrator, not an AI, decides what reaches a student. |
| **2:45–2:55** | GitHub README with the diagram; end card with repo and demo URLs | EvaluAI is open source, has over 200 tests that never spend API quota, and runs in demo mode even without a key. EvaluAI: practice that you can trust. |

Check that **17 of 17** still matches the *Cómo funciona* page before recording.

---

## Versión en español (si prefieres narrar en español con subtítulos en inglés)

| Tiempo | Narración |
|---|---|
| 0:00–0:20 | En Bolivia y en toda Latinoamérica, entrar a una universidad pública depende de un examen de ingreso, y matemáticas es la materia que más estudiantes deja afuera. Las academias son caras, así que muchos estudian solos, sin nadie que les corrija. La IA podría ser su tutor, pero la IA se equivoca en matemáticas. |
| 0:20–0:30 | EvaluAI es un tutor de matemáticas gratuito, en español, con una regla: nunca muestra una pregunta cuya respuesta no haya sido verificada de forma independiente. |
| 0:30–0:50 | El estudiante pone la fecha de su examen y, si quiere, su universidad y el temario oficial, para que las preguntas se adapten a su examen. |
| 0:50–1:15 | Esto pasa detrás de cada pregunta. Un modelo Generador escribe una pregunta original. Después, un modelo *distinto*, el Verificador, la resuelve viendo solo el enunciado y las opciones, nunca la respuesta. Si no coinciden, la pregunta se descarta. SymPy comprueba el número. |
| 1:15–1:45 | Me equivoco a propósito. El Tutor no solo me da la respuesta: descubre si fue un error de concepto, de cálculo o de lectura, y me explica paso a paso, en palabras simples. |
| 1:45–1:55 | Y puedo ver cómo se verificó esta pregunta: qué modelos participaron y el razonamiento del Verificador. |
| 1:55–2:05 | Luego me da una pregunta similar, para practicar lo mismo enseguida. |
| 2:05–2:25 | Mi progreso se calcula con Python a partir de mis respuestas, no lo adivina una IA. El Planificador lo convierte en un plan día a día hasta mi examen, con más tiempo para mis temas débiles. |
| 2:25–2:45 | ¿Cómo sabemos que el Verificador funciona? Saboteamos a propósito preguntas ya verificadas, cambiando un número pero dejando la respuesta anterior, y el Verificador detectó 17 de 17. Un modelo más pequeño dejó pasar tres. Un orquestador en Python, no una IA, decide qué llega al estudiante. |
| 2:45–2:55 | EvaluAI es de código abierto, tiene más de 200 pruebas que no gastan cuota y funciona en modo demo incluso sin clave. EvaluAI: práctica en la que puedes confiar. |
