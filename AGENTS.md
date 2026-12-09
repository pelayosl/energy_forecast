# AGENTS.md — context for coding agents

Single source of truth for any coding agent working in this repo (Claude Code reads it through `CLAUDE.md`).
Keep it short; details live in the linked docs.

## What this repo is

Spain's hourly electricity demand forecast for the next 24 h (DSIA Project III, built on the Project II baseline).
CSV from `dsia-dataset` → `ingest` (validation) → SQLite → `train` (sklearn, HGB) → `forecast` (24 predictions +
Open-Meteo weather + LLM explanation, mock by default) → FastAPI API → Streamlit dashboard → Render.

- Work plan, decisions D1–D7, protocol and tooling: [`DEVELOPMENT_PLAN.md`](DEVELOPMENT_PLAN.md) (read §6 before any step).
- Layers and data contracts: [`ARCHITECTURE.md`](ARCHITECTURE.md). Usage and results: [`README.md`](README.md).
- AI usage log (graded): [`AI_USAGE.md`](AI_USAGE.md).

## Commands

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements-dev.txt   # Windows; .venv/bin/... elsewhere
python -m pytest -q -m "not integration"     # fast suite, no network, what CI runs
python -m pytest -q                          # everything, incl. the pipeline integration test on data/*_sample.csv
python -m energy_forecast.cli.ingest | train | forecast | pipeline     # CLIs (exit codes 0/1/2)
python -m energy_forecast.cli.bootstrap_data   # clean clone → DB + model (ingest, train if none); CI + deploy build
python -m uvicorn energy_forecast.api.app:create_app --factory --no-access-log   # API on :8000 (own access log)
python -m streamlit run dashboard/app.py    # dashboard on :8501 (API_URL, default the local API); `-m` puts the root on sys.path
# Production (Render): the same commands plus `--host 0.0.0.0 --port $PORT` (API) and
# `--server.port $PORT --server.address 0.0.0.0` (dashboard); no other difference
python scripts/smoke_test.py http://localhost:8000   # smoke test of a running API (stdlib only; exit 0 = usable)
PIPELINE_TOKEN=... python -m energy_forecast.cli.forecast_from_here <API_URL>   # deployed run with weather from this IP
docker compose up --build -d --wait          # local fallback: bootstrap + API (:8000) + dashboard (:8501), same commands
```

Tests need no keys or network: `AI_PROVIDER=mock` is the default and external clients have fakes in `tests/fakes.py`.

## Architecture rules

- Layers: interface (`cli/`, `api/`) → `services/` → `domain/` (pure, no I/O). `infrastructure/` implements the
  `Protocol`s the services use. `bootstrap.py` is the only place that picks concrete classes.
- The API never parses CSVs or holds business logic; the dashboard (`dashboard/`) only talks HTTP to the API.
- Contracts (`domain/schema.py`, `domain/models.py`, API schemas) change only together with `ARCHITECTURE.md` and a test.
- Error body for every API endpoint: `{"error": {"code", "message", "request_id"}}`; validation errors are 422.

## Conventions

- Code, comments, docstrings and commit messages in English; README / ARCHITECTURE / AI_USAGE in Spanish (D6).
- Commit message: `PROYECTO III: <imperative summary>`.
- Python 3.12 is the target (CI, Render); keep code working on the local 3.14 too.
- New dependency → ask the user first, then add it to `requirements.txt` with a bounded version.

## Never

- Read, print or edit `.env` (secrets). Put keys in code, YAML, README, logs or prompts.
- Edit a test only to make it pass; skip the safety-net test before a refactor.
- Add `if ENV == "prod"` branches, or work directly on `main`.
- Run `git add`, `git commit`, `git push`, `gh pr create` or merge: the user does all of that. Leave changes
  unstaged and give them a commit plan (files per commit + message + push/PR commands).

## Skill caveats

- FastAPI official skill: ignore its FastAPI Cloud, `fastapi` CLI, uv and OpenTelemetry advice. We deploy on Render
  with `uvicorn`, install with pip and log with the stdlib `logging` (decisions D2, D4).
- Streamlit official skill (`developing-with-streamlit`, copied from the `streamlit` 1.68 package because Windows
  without Developer Mode can't create the symlinks; re-copy after upgrading Streamlit): ignore its uv /
  `pyproject.toml`, Snowflake, `st.connection` and `secrets.toml` advice. We install with pip, and the dashboard
  reads `API_URL` from the environment and only talks HTTP to the API.
