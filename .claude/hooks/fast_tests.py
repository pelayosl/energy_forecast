"""PostToolUse hook: run the fast test suite after Claude edits a Python file.

Reads the hook payload (JSON) from stdin. Non-Python edits are ignored. On failure it prints the tail of the
pytest output to stderr and exits with code 2, which (with `asyncRewake`) wakes the agent with the failure.
Only the standard library is used, so it runs with the project's venv interpreter.
"""

import json
import subprocess
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[2]
TAIL_LINES = 40


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    tool_input = payload.get("tool_input") or {}
    file_path = tool_input.get("file_path") or (payload.get("tool_response") or {}).get("filePath") or ""
    if not file_path.endswith(".py"):
        return 0

    result = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-x", "-m", "not integration", "-p", "no:cacheprovider"],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        return 0
    tail = "\n".join((result.stdout + result.stderr).splitlines()[-TAIL_LINES:])
    print(f"Fast tests failed after editing {file_path}:\n{tail}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
