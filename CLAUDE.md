@AGENTS.md

## Claude Code specifics

- Start each plan step with the `step-start` skill and close it with `step-finish` (`.claude/skills/`).
- A PostToolUse hook (`.claude/hooks/fast_tests.py`) runs the fast suite in the background after editing a `.py`
  file and reports back only on failure. Fix the failure before moving on.
