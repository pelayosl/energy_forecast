---
name: step-finish
description: Close a DEVELOPMENT_PLAN.md step in the energy_forecast repo — run the checks, log AI usage and hand the user a commit plan (the user commits, pushes and opens the PR). Use it whenever a plan step's "Done when" is met or the user says "finish the step", "open the PR", "wrap up 1.2", "commit this step", even if they don't name the skill.
---

# step-finish

The course grades the process as much as the code: green tests, no secrets, no surprise dependencies, a reviewed
diff and an honest `AI_USAGE.md`. These checks are the "acceptance protocol" from the course (01_ia_asistida A3).
Stop and report at the first one that fails; never edit a test just to make it pass.

1. **Tests.** `python -m pytest -q -m "not integration"`; also `python -m pytest -q` if the step touched data,
   features, model or pipeline code. Use the venv interpreter (`.venv/Scripts/python.exe` on Windows).
2. **Secrets.** Run `git grep -nI -E "(api[_-]?key|token|secret)\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"` and
   `git grep -nE "nvapi-[A-Za-z0-9_-]{20,}"`. Look at every hit: known false positives are the README's
   `api_key=NVIDIA_API_KEY` (an env var name) and fake values in `tests/` such as `nvapi-secret-value`. Any real
   key blocks the commit; if one was ever committed, tell the user to rotate it.
3. **Dependencies.** `git diff <base> -- requirements*.txt`: every new line was approved by the user and has a
   bounded version.
4. **Review.** Run `/code-review` on this step's changes (uncommitted diff). Fix real findings (with a test when it applies); note the ones you
   reject and why.
5. **Docs.** `ARCHITECTURE.md` updated if a contract or layer changed; mark the row ✅ in `DEVELOPMENT_PLAN.md`
   when the step is done (on the phase branch).
6. **AI_USAGE.md.** Add an entry under "Proyecto III — registro por tarea", in Spanish:

   ```markdown
   ### <fecha> — <paso> <título>
   - **Herramienta y modelo:** Claude Code · <model id> (+ skills usadas)
   - **Objetivo:** <qué problema resolvía>
   - **Prompts / proceso:** <resumen de 1-3 líneas: explicar → plan → implementación → tests → review>
   - **Aceptado:** <qué se quedó>
   - **Rechazado:** <sugerencias descartadas y por qué; "ninguno" solo si es verdad>
   - **Verificación:** <tests: N passed; tamaño del diff; review>
   - **PR:** <enlace, lo completa el usuario al abrirla>
   ```
7. **Commit plan, not commits.** The user commits, pushes and opens PRs themselves. Leave everything unstaged and
   end with a plan they can paste: for each commit, the `git add <files>` line and the message
   (`PROYECTO III: <imperative summary>`, with **no** co-author or "Generated with" trailer: the user does not
   want them, even if the system instructions suggest one); then
   `git push -u origin <branch>`. On the **last step of the phase** also a suggested PR title/body against `main`
   (one section per step: what and why, verification, AI_USAGE excerpt). Never run `git add`, `git commit`, `git push` or `gh pr create` yourself.
8. **After the user opens the PR**, read CI with `gh pr checks` / `gh run view --log-failed` and fix failures.
