---
name: step-start
description: Begin a step (a row like 1.2 or 3.0) of DEVELOPMENT_PLAN.md in the energy_forecast repo. Use it whenever the user says "start step X", "next step", "do 1.3", "begin phase N" or otherwise asks to implement part of the plan, before editing any code, so every step starts on its phase branch with a written plan and tests first.
---

# step-start

Each phase is one branch and one PR; each plan row is one or more commits on it (DEVELOPMENT_PLAN.md §6). Starting the same way each time keeps the
diffs small and reviewable and leaves the evidence the course grades (plan, tests, AI_USAGE entry).

1. **Read the row.** Find it in `DEVELOPMENT_PLAN.md` §7 (What / Tests / Done when), plus any decision (§5) or
   tool (§6.1) it names. If the step needs a tool install (1.0, 3.0, 5.0) or a new dependency, ask the user first.
2. **Clean tree.** `git status` must be clean; if not, stop and ask what to do with the changes.
3. **Branch.** One per phase, named `phase<N>/<short-name>`.
   - First step of the phase: `git switch main && git pull && git switch -c <branch>`.
   - Later steps: stay on the phase branch (`git switch <branch>` if needed); the previous step's commits must
     already be made by the user.
4. **Explain, then plan.** Read the code the step touches. Write a short plan (files, contracts touched, tests to
   add, risks) and show it to the user. If the step changes a contract (`domain/schema.py`, `domain/models.py`,
   API schemas, error body), wait for the user's OK before coding.
5. **Tests first.** Where there is a contract, write or un-skip the tests before the implementation and check they
   fail for the right reason. Before a refactor, add a safety-net test of the current behaviour and keep it green.
6. **Implement in small steps.** Aim for < 300 changed lines without tests; split the step if it grows. Update
   `ARCHITECTURE.md` in the same step when a contract or layer changes.

When the "Done when" column is met, run the `step-finish` skill.
