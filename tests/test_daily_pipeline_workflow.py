"""`daily-pipeline.yml` (step 6.0): the 08:00 UTC retry only runs when the 05:00 run stored no forecast that day.

A typo here fails silently on GitHub (the skip never applies, or the retry never runs), so the wiring is checked.
"""

import yaml

from energy_forecast.config import PROJECT_DIR

WORKFLOW = PROJECT_DIR / ".github" / "workflows" / "daily-pipeline.yml"
MAIN_RUN, RETRY = "0 5 * * *", "0 8 * * *"


def load() -> dict:
    spec = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    spec["on"] = spec.pop(True)  # YAML 1.1 reads the `on:` key as the boolean True
    return spec


def test_a_main_run_and_a_retry_are_scheduled():
    assert [entry["cron"] for entry in load()["on"]["schedule"]] == [MAIN_RUN, RETRY]


def test_only_the_retry_checks_today_and_the_trigger_obeys_the_check():
    steps = {step.get("id") or step.get("name"): step for step in load()["jobs"]["run"]["steps"]}
    check = steps["today"]
    assert check["if"] == f"github.event.schedule == '{RETRY}'"  # the 05:00 run and manual runs always trigger
    assert "scripts/forecast_ran_today.py" in check["run"]
    trigger = steps["Trigger the pipeline on the deployed API"]
    assert trigger["if"] == "steps.today.outputs.done != 'true'"
