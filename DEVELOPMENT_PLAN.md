# Development plan — Project III (End-to-End)

Working plan for the coding agent (Claude Code) that builds Project III on top of the Project II baseline
(commit `591a240`). It says **what** to build, **in which order**, **how to know each step is done**, and **how the
agent must work** so that the process itself is gradable (Project III is about agentic coding, and the course grades the
process: small diffs, tests, `AI_USAGE.md`).

Sources this plan is derived from:

- Brief: `dsia-26-27/proyectos/proyecto_iii/README.md` (8 minimum requirements + rubric).
- Course material: `4_desarrollo_end_to_end/01_arquitectura_e2e.md` (contracts, layers, mock edge),
  `02_robustez_logging.md` (error taxonomy, `request_id`, actionable `/health`), `03_despliegue.md` (packaging, env
  config, Render, smoke, rollback), `5_entornos_ia_generativa/01_ia_asistida.md` + E6/E7 (agent protocol, `AGENTS.md`,
  `AI_USAGE.md`, release candidate), `6_ejemplos_prueba/REQUISITOS OBLIGATORIOS.pdf` (system diagram).
- Baseline docs: [`README.md`](README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md) (pieces marked **(P. III)**),
  [`AI_USAGE.md`](AI_USAGE.md), stubs in `energy_forecast/api/`, `services/monitoring.py`, `dashboard/README.md`,
  `tests/api/test_api.py`.

Course deadlines in the READMEs are **not** binding for this plan: order matters, dates don't.

---

## 1. Where we start (gap analysis)

| Area | State in the baseline | Gap for Project III |
|---|---|---|
| Data → ingest → SQLite | Done, idempotent, validated, exit codes | Rejected rows are only logged (no quarantine). Full CSV not in the repo, so a deploy can't build it without a source |
| sklearn model | Done (HGB, MAE test 640 MW), `train` CLI, `metrics.json` | `model.joblib` not versioned, so a deploy must train or ship it |
| Forecast + AI edge | Done: `ForecastService`, mock / NVIDIA, fallback | Only reachable from the CLI |
| Orchestration | `cli/pipeline.py` + `scripts/run_pipeline.sh` (cron) | Nothing runs it in a deployed environment |
| **API** | Stubs only (`create_app`, `/health`, `/forecast` raise `NotImplementedError`) | Everything: app, routers, error handlers, `request_id`, extra endpoints |
| **Monitoring** | `MonitoringService.error_metrics` stub; `pipeline_runs` table exists | Service, `/metrics`, `/pipeline/status`, actionable `/health` |
| **Dashboard** | Only `dashboard/README.md` | Everything (mandatory requirement 5) |
| Tests | 350 pass, 3 skipped (`tests/api`) | API, robustness, monitoring and dashboard-client tests |
| **CI** | None in this repo (it lived in the old course repo) | GitHub Actions workflow in `.github/workflows/` |
| **Deploy** | Nothing | Packaging, `render.yaml`, smoke test, release/rollback |
| Agent context | None | `AGENTS.md` / `CLAUDE.md`, permissions, `AI_USAGE.md` log per task |
| Docs | Written for Project II; many `proyecto_ii/` paths; refs to `docs/arquitectura_sistema.html` (not in repo) and a CI job that doesn't exist here | Rewrite for Project III; system diagram per the mandatory-diagram PDF |

## 2. Requirement traceability

Every brief requirement maps to plan steps. A requirement is done when its steps are done **and** the evidence column exists.

| # | Brief requirement | Steps | Evidence |
|---|---|---|---|
| 1 | Modular architecture + clear README | 0.3, 6.1, 6.2 | `ARCHITECTURE.md` updated, README with every command |
| 2 | Real data processing | baseline + 4.4 | Ingest of the full dsia-dataset CSV; quarantine table |
| 3 | sklearn and/or GenAI, provider or justified mock, production-ready interface | baseline + 1.3, 2.3 | `/forecast` and `/explain` with `provider` in the response |
| 4 | Automated tests + CI evidence | 0.4, every step, 6.4 | Green Actions run, coverage gate, badge in README |
| 5 | Dashboard (product **and** operation lines) | Phase 3 | Dashboard calling the live API |
| 6 | Accessible deploy **or** verifiable packaging (API + dashboard) | Phase 5 | Public URLs + `render.yaml` + smoke OK, or the local prod rehearsal |
| 7 | 5–7 min presentation with dashboard demo | — | Given by the user before 6.3 (2026-12-02); no demo script in the repo |
| 8 | AI usage policy (citations) | 0.2 + every step | `AI_USAGE.md` entries with accepted **and** rejected suggestions |
| Delivery | README: train/infer, start API, start dashboard, deploy URL; proof the dashboard uses the real backend | 6.2, 3.x, 5.x | README sections + dashboard request logs / tests against the API |

Rubric weights to keep in mind when prioritising: integration data + model/AI + API 20 %, value/complexity 20 %,
code & architecture 15 %, dashboard 15 %, tests/robustness/deploy 15 %, presentation & docs 15 %.

## 3. Day-1 contracts (course E2E I, A1)

Fix these before writing the API, in `ARCHITECTURE.md`, with a test each:

1. **Input schema**: unchanged (`domain/schema.py`, ARCHITECTURE §4.1).
2. **Output schemas**: `Forecast` for `/forecast` (unchanged, ARCHITECTURE §4.2) and the new endpoints in §4 below.
   Error body, the same for every endpoint: `{"error": {"code": str, "message": str, "request_id": str}}`.
   Validation errors use **422** everywhere (FastAPI default; pick one and never mix in 400).
3. **Default AI provider**: `mock`. Real only with `AI_PROVIDER=nvidia` + `NVIDIA_API_KEY`.
4. **"Demo ready"**: from a clean clone, without keys, three commands (bootstrap data → start API + dashboard →
   smoke) work and `pytest -q` passes without network. Written in the README as exact commands.

## 4. Target API (FastAPI)

| Endpoint | Method | Service | Success | Errors |
|---|---|---|---|---|
| `/health` | GET | `HealthService` (only cheap, known state) | 200 `{status: ok\|degraded, version, checks: {model, database, last_pipeline_run, ai_provider, drift}}` | always 200 (course "option A": Render must not restart on `degraded`) |
| `/forecast` | POST `{origin?, explain=true}` | `ForecastService.forecast` | 200 `Forecast` | 422 invalid input / insufficient history · 503 no model · 502 Open-Meteo failed · 504 timeout · 500 |
| `/forecast/latest` | GET | `PredictionRepository` | 200 last stored `Forecast` (no recompute; what the dashboard shows by default) | 404 none yet |
| `/history` | GET `?start&end` (max window, e.g. 31 days) | `ObservationRepository` + `PredictionRepository` | 200 hourly real `load_mw` and stored predictions | 422 bad/too large range |
| `/explain` | POST `{origin?}` (only stored forecasts: a client-sent `Forecast` was dropped in 1.3b) | `ForecastSummary` + `AIClient` | 200 `{origin, explanation, provider, ai_model}` | 404 no stored forecast · 409 stored before summaries existed · 502 provider down · 504 timeout (**no** silent fallback here, so the controlled-failure demo is visible) |
| `/metrics` | GET `?days=7` | `MonitoringService` | 200 live MAE/RMSE/MAPE vs test MAE, MAE by hour, n predictions verified, `drift` | 422 |
| `/model` | GET | `ModelStore` metadata | 200 `model_version`, test metrics, training periods, features | 503 no model |
| `/pipeline/status` | GET `?kind&limit=20` | `MonitoringService.pipeline_status` | 200 `{last: {ingest, train, forecast}, runs: [...]}` (newest first) | 422 unknown `kind` / `limit` not in 1..100 |
| `/pipeline/run` | POST, `Authorization: Bearer $PIPELINE_TOKEN` | `cli.pipeline` logic | 202 run id | 401 · 409 already running (D3) |

Cross-cutting: middleware that creates a `request_id` (or reuses `X-Request-ID`), logs one line per request
(`event method path status latency_ms request_id`), returns `X-Request-ID`. Logs to stdout only in the API. Never log
keys, the `Authorization` header or full prompts.

## 5. Decisions (settled 2026-11-23: the user accepted every recommendation)

| # | Decision | Options | Chosen | Affects |
|---|---|---|---|---|
| D1 | Dashboard tech | Streamlit · Dash · FastAPI + Jinja/HTMX | **Streamlit**: fastest to a usable demo, course example, separate service that only talks HTTP | Phase 3 |
| D2 | How the deployed service gets data + model (ephemeral disk, full CSV not in repo) | (a) build runs `ingest` from a CSV **URL** (raw GitHub/Release of dsia-dataset) + `train`; (b) commit a release artifact (`model.joblib` + small SQLite snapshot) via GitHub Release and download in build; (c) Postgres (Render/Neon free) as persistent DB | **(a)** for the API, train in build (HGB on ~70k rows fits the free plan); revisit if build time/RAM fails. **CSV source (user's decision):** a scheduled workflow in `dsia-dataset` (~04:00 UTC, before our 05:00 run) restores `data/raw/` with `actions/cache`, runs `build_dataset --update` and uploads the CSV to a fixed GitHub Release; `DATASET_URL` points to that asset. Rejected: committing the CSV daily (7 MB per day in git history) and building the CSV from this repo's workflow (couples the repos). Work happens in the `dsia-dataset` repo; check first that changing the Proyecto I deliverable is allowed. **Done (2026-12-08):** dsia-dataset is the user's own public data repo, not the Proyecto I deliverable; `update-dataset.yml` (04:00 UTC + manual) publishes to the release `dataset-latest`; `DATASET_PATH=https://github.com/pelayosl/dsia-dataset/releases/download/dataset-latest/energy_weather_es_hourly.csv` (ingest from it checked: 69 568 rows, 0 rejected). **Changed by the user (2026-12-09):** the database moves to option (c), a free **Neon** Postgres (permanent; Render's free Postgres expires after 30 days), because on the first deploy every sleep or restart wiped forecasts, runs and new data, leaving `/metrics` and drift empty; the build still ingests (idempotent upsert) and trains, the model stays on the ephemeral disk (step 5.4b) | Phase 5 (before 5.4) |
| D3 | How the pipeline runs daily when deployed | (a) GitHub Actions `schedule` calls `POST /pipeline/run` with a token; (b) Render cron job (paid); (c) only redeploy-triggered | **(a)**: free, visible in Actions, proves automation (penalised if missing) | 4.3 |
| D4 | Hosting | Render (course reference) · HF Spaces · Fly.io · Docker-only packaging | **Render**, Blueprint `render.yaml`, two web services (API + dashboard) | Phase 5 |
| D5 | Python version | 3.12 (course CI) · 3.14 (current local venv) | Pin **3.12** in `.python-version`, CI and Render; keep local 3.14 working (CI matrix 3.12 + 3.14 optional) | 0.4, 5.1 |
| D6 | Language of docs | Spanish (current repo) · English | Keep **Spanish** for README/ARCHITECTURE/AI_USAGE (graded audience); code, comments, commit messages in English as today | Phase 6 |
| D7 | Model improvements (README "Qué se ampliará") | do now · after RC · skip | **After RC, optional**, one experiment per branch, only if it beats `mae_by_hour` at midday | 4.5 |

The bold option is the decision. Revisit one only with the user (e.g. D2 if the Render build runs out of time or RAM),
and record the change here and in `ARCHITECTURE.md`.

---

## 6. How the agent works (protocol)

This is the part graded as "agentic coding". Follow it for every step.

**One branch and one PR per phase; one or more commits per step** (decided 2026-11-29: solo developer, so
per-step PRs only added merge overhead; until then Phase 0 and steps 1.0–1.1 used a branch per step).
Each step (one row of a phase table) still ends with its own checks, `AI_USAGE.md` entry and commit plan, so the
history keeps one reviewable unit per step.

**The user makes every commit, push and PR** (decided 2026-11-23). The agent leaves the changes uncommitted and
unstaged and ends the step with a *commit plan*: the files per commit, the commit message and the push/PR commands.
The agent may create the phase's branch, but never runs `git add`, `git commit`, `git push`, `gh pr create` or merges.

1. First step of a phase: `git switch main && git pull` → `git switch -c phase<N>/<short-name>`. Later steps of
   the same phase continue on that branch. Either way the step starts with its own changes committed.
2. **Explain → plan → implement → test → review**, the course chain (01_ia_asistida A2). Plan shown to the user before
   coding (and summarised per step in the phase PR); for steps touching contracts, ask the user to confirm the plan first.
3. Write or un-skip the **tests first** where a contract exists (API contract tests, robustness tests). Refactors get
   a safety-net test before the change.
4. Small diffs: aim < 300 changed lines per **step** (commit) excluding tests; split otherwise. The phase PR is
   reviewed commit by commit.
5. Run before every commit: `pytest -q -m "not integration"`, `pytest -q` when touching data/model code,
   `git diff requirements.txt` (no surprise deps: ask before adding any), secrets grep
   (`git grep -nI -E "(api[_-]?key|token|secret)\s*=\s*['\"]?[A-Za-z0-9_-]{12,}"` and `git grep -nE "nvapi-[A-Za-z0-9_-]{20,}"`).
6. Commit messages in the commit plan: `PROYECTO III: <imperative summary>`, without co-author or "Generated with"
   trailers (decided by the user on 2026-12-04; AI involvement is recorded in `AI_USAGE.md` instead).
7. Add an entry to `AI_USAGE.md` (date, tool **and model**, goal, prompts summary, accepted, **rejected and why**,
   verification, commit/PR). Rejections matter: record hallucinated APIs, tests that were wrong, deps declined.
8. Run `/code-review` on the changes and fix real findings, then hand over the commit plan. The user pushes when they
   like; the PR is opened at the end of the phase. After that, the agent can read CI with `gh pr checks` / `gh run view` and fix failures.
9. Update `ARCHITECTURE.md` **in the same step** when a contract or layer changes.

**Never:** read or print `.env`; put keys in code, YAML, README or logs; edit tests just to make them pass; add
`if ENV == "prod"` branches; let the API parse CSVs or the dashboard touch the DB.

**Layer rules (from ARCHITECTURE §2):** interface (CLI, API) → services → domain; infrastructure behind `Protocol`s;
`bootstrap.py` is the only composition root; the dashboard only speaks HTTP to the API.

### 6.1 Agent tooling (skills, plugins, CLIs)

Chosen 2026-11-23 with the user. Install each one in the step shown, not before; record the install in `AI_USAGE.md`.

| Tool | Source | Installed in | Used for | Caveats |
|---|---|---|---|---|
| **GitHub CLI** (`gh`) | cli.github.com | 0.0 (user installs + `gh auth login`) | Reading PRs and CI runs (`gh pr checks`, `gh run view`) | The user commits, pushes, opens and merges PRs |
| **`step-start` / `step-finish`** project skills | Written with `skill-creator`, versioned in `.claude/skills/` | 0.2 | Encode the protocol: start = branch, plan, tests first; finish = tests, secrets grep, review, `AI_USAGE.md` entry, commit plan for the user | Keep them short; the protocol text in §6 stays the source of truth |
| **FastAPI official skill** | Bundled in the installed `fastapi` package (0.165.0): `uvx library-skills install --skill fastapi --yes --claude` | 1.0 | Idiomatic API code: `Annotated` deps, return types vs `response_model`, routers, sync vs async, body limits | **Ignore** its FastAPI Cloud, `fastapi` CLI, uv and OpenTelemetry advice: we use Render, pip/uvicorn and stdlib logging (D2, D4). Say so in `AGENTS.md` |
| **Streamlit official skills** (`developing-with-streamlit` + bundled sub-skills) | Bundled in the `streamlit` package: `streamlit skills --yes` | 3.0 | Layout, theming, dashboards, caching, performance, testing | On Windows project-level links need Developer Mode, otherwise they install globally. Re-run after upgrading Streamlit |
| **Render plugin** (Render, Anthropic directory) | Plugin install (OAuth to the user's Render account) | 5.0, only if the user agrees | Blueprint (`render.yaml`) authoring + validation hook, env vars, deploy debugging, logs | Account access: user's call at that time |
| Built-in `/code-review` | Available | every PR (step 8 of §6) | Correctness review of the diff before the user merges | Triage: fix real findings, log the rest as rejected |
| Built-in `/security-review` | Available | 6.4 | Secrets, validation, timeouts, error leaks | — |
| Built-in `run` | Available | 1.2, 3.x, 5.1 | Start the API/dashboard and check behaviour, not only tests | — |
| Built-in `dataviz` | Available | 3.2, 3.3 | Chart design for the dashboard (colours, legends, light/dark) | — |
| Built-in `update-config` | Available | 0.2 | Permissions + hooks: deny reading `.env`, run fast tests after edits | — |

Not used: community FastAPI/Streamlit skills (official ones are version-matched), community review plugins and
CodeRabbit (duplicate `/code-review`; CodeRabbit sends code to a third party), the Data plugin (warehouse-oriented),
the GitHub MCP plugin (`gh` is enough).

---

## 7. Phases

Each row: files → tests → done criteria. Mark the row ✅ in this file when merged.

### Phase 0 — Repo, agent context and CI

| # | What | Done when |
|---|---|---|
| 0.0 | **User:** install the GitHub CLI and run `gh auth login` (§6.1) | `gh auth status` OK |
| 0.1 | Push baseline to `github.com/pelayosl/energy_forecast` (remote already set), branch protection on `main` (user does it in GitHub) | `main` on GitHub = `591a240` |
| 0.2 | `AGENTS.md` (single source of truth: stack, commands, layers, contracts, "never" list, protocol of §6) + `CLAUDE.md` that imports it (`@AGENTS.md`); `.claude/settings.json` with allowed read-only commands and `pytest`, a deny rule for `.env`, and a hook that runs the fast tests after edits (`update-config`); project skills `step-start` / `step-finish` (`skill-creator`, §6.1); `AI_USAGE.md` section "Proyecto III — registro por tarea" | Agent answers "what does this repo do / how to test / what not to touch" citing real files; both skills run once on this step |
| 0.3 | Clean Project II leftovers: `proyecto_ii/` paths in README/ARCHITECTURE/scripts, dangling `docs/arquitectura_sistema.html` refs, CI job description, "346 tests/99 %" figures | `git grep -n proyecto_ii` only in historical context |
| 0.4 | `.github/workflows/ci.yml`: Python 3.12, `AI_PROVIDER=mock`, `pytest -m "not integration" --cov=energy_forecast --cov-fail-under=80`; a second job runs the integration test on the versioned sample (no network: it already fakes Open-Meteo) | Green run on the PR; badge in README |
| 0.5 | Split deps: `requirements.txt` (runtime, **bounded** versions `>=x,<y`) + `requirements-dev.txt` (pytest, pytest-cov, ruff); `.python-version` = 3.12; optional `ruff` lint step in CI | Clean venv install + tests pass with the bounded set |

### Phase 1 — API core (requirement 3)

| # | What | Tests | Done when |
|---|---|---|---|
| 1.0 ✅ | Install the official FastAPI skill into `.claude/skills/` (§6.1) and add its "ignore Cloud/CLI/uv/OpenTelemetry" note to `AGENTS.md` | — | `/fastapi` loads in Claude Code; skill files committed |
| 1.1 ✅ | `api/errors.py`: `AppError` hierarchy mapped from domain errors (`InsufficientHistoryError`/`ValidationError` → 422, `ModelNotFoundError` → 503, `ExternalServiceError` → 502, new `ExternalTimeoutError` → 504, anything else → 500 generic); central handlers in `create_app`; request-id + access-log middleware; `setup_logging` at startup | un-skip `tests/api/test_api.py`; new `tests/api/test_errors.py` (each code, body shape, no traceback, `request_id` present, caplog has no secrets) | All error paths return the uniform body |
| 1.2 ✅ | `dependencies.py` (settings in `app.state` + services built once via `bootstrap`, on first use); `/health` basic; `/forecast`; app factory (`--factory`, no import side effects); settings fail at **startup** if invalid | `TestClient` + `dependency_overrides` with fakes from `tests/fakes.py` | `uvicorn energy_forecast.api.app:create_app --factory` + `curl /health` and `/forecast` work locally |
| 1.3 ✅ | `/forecast/latest`, `/history`, `/model`, `/explain` (+ schemas in `api/schemas.py`); repository methods they need (e.g. `PredictionRepository.latest()`) with contract tests against SQL **and** fakes | contract test per endpoint (schema validation of the JSON) | OpenAPI docs at `/docs` show every endpoint with response models |
| 1.4 ✅ | Split `ExternalServiceError` timeouts out in `weather_client.py` / `ai_client.py` (→ 504); `AI_MOCK_MODE=ok\|down\|timeout` in `MockClient` to provoke failures without network (course E2E II B2); in `ForecastService`, check the history **before** calling Open-Meteo and answer 422 for origins outside its window (~3 months back), instead of a 502 (found by the 1.2 review). Done: the window rule lives in the Open-Meteo client (`OriginOutOfRangeError`, before any request), the service only orders the checks | parametrised robustness tests: `down` → 502 on `/explain`, `timeout` → 504; `/forecast` still 200 with `mock-fallback` | Controlled failure demo works with one env var |

### Phase 2 — Monitoring and operations (requirement 5 "operation" line)

| # | What | Tests | Done when |
|---|---|---|---|
| 2.1 ✅ | `MonitoringService.error_metrics` (join predictions with observations by hour, reuse `domain/evaluation.py`), plus MAE by hour and "live MAE / test MAE" ratio; `/metrics` | service tests with in-memory repos (known errors → known MAE) | `/metrics` returns real numbers after a few forecasts. Also done here: model cache in `JoblibModelStore` (reload only when `model.joblib` changes) |
| 2.2 ✅ | `PipelineRunRepository.recent(kind, limit)`; `/pipeline/status`; decide whether `/explain` calls are recorded as an `explain` run kind (left out in 1.3b). **Decided by the user (2026-12-04): no `explain` run kind**; `pipeline_runs` stays the batch-pipeline log and AI call status belongs to the `ai_provider` check of 2.3 | repo contract tests | Last ingest/train/forecast runs visible |
| 2.3 ✅ | Actionable `/health`: checks `model` (file exists / loaded), `database` (cheap `SELECT 1`; done with `latest_time()`, which also needs data), `last_pipeline_run` (failed or older than 36 h → degraded), `ai_provider` (last known AI call status, no live call); `version` from package. **Decided by the user (2026-12-04):** `ai_provider` from an in-process recorder around the AI client (sees `/forecast` and `/explain`); `last_pipeline_run` is degraded if the latest run of any kind failed, the newest run is older than 36 h, or a run is `running` for more than 2 h; never run = degraded | tests forcing each check to `degraded` | `/health` never calls Open-Meteo/NVIDIA and still says what's wrong |
| 2.4 ✅ | Drift signal: if live MAE over the last 7 days > 1.5 × test MAE, `/metrics` flags `drift: true` and `/health` reports it. **Decided by the user (2026-12-04):** a separate `drift` check in `/health` that counts toward `degraded`; no verdict (`null`) under 24 verified hours; `/metrics?days=N` computes it over its own window; only the hours predicted by the current model count (so a retrain is not judged by the old model's errors). The dashboard part is done in 3.3 | unit test of the rule | Shown in the dashboard ops view |

### Phase 3 — Dashboard (requirement 5, mandatory) — Streamlit (D1)

| # | What | Tests | Done when |
|---|---|---|---|
| 3.0 ✅ | Add bounded `streamlit` to the requirements (ask first, §6 step 5), then `streamlit skills --yes` (§6.1); use `dataviz` for chart choices in 3.2–3.3. **Decided by the user (2026-12-06):** `streamlit>=1.68,<2` in `requirements.txt`; `httpx` moved to runtime for the dashboard client (3.1); skill copied into `.claude/skills/` (no symlinks on Windows without Developer Mode) | — | `/developing-with-streamlit` loads in Claude Code |
| 3.1 ✅ | `dashboard/api_client.py`: typed HTTP client to the API (`API_URL` env, timeouts, error body parsing) — the dashboard's only data source. **Decided by the user (2026-12-06):** it returns the API's own Pydantic contracts (`domain.models`, `api.schemas`); the import test allows nothing else from the package | tests with `httpx.MockTransport` / a `TestClient`-backed transport against the real app | No import of `energy_forecast.infrastructure` from `dashboard/` (test that asserts it) |
| 3.2 ✅ | **Product view**: latest forecast chart (24 h, local time) vs last week's real demand, peak/valley cards, AI explanation with provider badge, "Run forecast" button (`POST /forecast`), history explorer (`/history`). **Decided by the user (2026-12-06):** two charts (the week before + forecast, and the 24 h vs the same hours a week earlier); UI in English; hours always in Europe/Madrid | logic helpers unit-tested (data shaping kept out of Streamlit callbacks) | Usable end to end against the local API |
| 3.3 ✅ | **Operations view**: `/health` checks with colours, live error metrics + MAE by hour vs test (`/metrics`), drift flag, pipeline runs table (`/pipeline/status`), model card (`/model`), last request ids on errors | same | Ops view shows a provoked failure (`AI_MOCK_MODE=down`) |
| 3.4 ✅ | Evidence the dashboard uses the real backend: API access log lines with the dashboard's `User-Agent`/`request_id`, shown in the README and the demo. **Decided by the user (2026-12-07):** the access log gets `client=` with the first token of the `User-Agent` (never the whole header) | — | Brief "Entrega" bullet satisfied |

### Phase 4 — Automation and data quality (value / "automatización" penalties)

| # | What | Done when |
|---|---|---|
| 4.1 ✅ | `scripts/bootstrap_data.py` (or CLI `bootstrap`): `ingest` from `DATASET_PATH` (path **or URL**) → `train` if no model; exit codes as contract. Used by README, CI integration job and the deploy build. **Decided by the user (2026-12-07):** CLI `energy_forecast.cli.bootstrap_data`, **no forecast** (the build must not depend on Open-Meteo); deploy on Render's native Python runtime, Docker (5.5) only as a fallback. D2's CSV URL exists since 2026-12-08 (release `dataset-latest` of dsia-dataset) | One command builds a working state from a clean clone |
| 4.2 ✅ | Extract pipeline orchestration from `cli/pipeline.py` into a `PipelineService` so CLI and API share it (no logic in the interface). **Decided by the user (2026-12-07):** `ModelStore.exists()` for `--train auto`; the CLI tests that swapped `ingest/train/forecast.main` replaced by behaviour tests over the real steps (written first, green before and after) + service tests. `bootstrap_data` uses it too (`forecast=False`) | Existing `test_pipeline.py` still green; new service tests |
| 4.3 ✅ | Scheduled run (D3): `POST /pipeline/run` (token, one run at a time, background task); build the `PipelineService` once per app (or dispose its engine per run: `build_pipeline_service` creates one, found in the 4.2 review) + `.github/workflows/daily-pipeline.yml` (`schedule` + `workflow_dispatch`) calling it; README explains cron (local) vs Actions (deployed). **Decided by the user (2026-12-07):** **synchronous** 200 with the run summary instead of a 202 background task (the Actions job goes red when the run fails); no `PIPELINE_TOKEN` on the server → 503 `pipeline_run_disabled`. Verified locally through `scripts/trigger_pipeline.sh`; the run on Render is checked in 5.4 | A scheduled run appears in `/pipeline/status` |
| 4.4 ✅ | Quarantine: persist rejected rows with `rejection_reason` and `run_id` in a `rejected_observations` table; count in `/pipeline/status`; reprocessing = re-ingest is idempotent (document it). User's decisions: append-only (each ingest keeps its rejected rows), `rows_rejected` per `PipelineRun` | Matches the Bronze → validation → quarantine flow of the mandatory diagram |
| 4.5 | (Optional, after RC, D7) model experiments from README "Limitaciones": trend feature / `sample_weight` for recent years first (no dataset contract change); per-city radiation only if it pays off. Compare `mae_by_hour` at 11–15 h | Kept only if test MAE and midday MAE improve; documented either way |

### Phase 5 — Packaging and deploy (requirement 6) — Render, data + model built in the build step (D2, D4)

| # | What | Done when |
|---|---|---|
| 5.0 ✅ | Ask the user whether to install the Render plugin (OAuth to their account, §6.1). Without it, write `render.yaml` from Render's docs. **Decided by the user (2026-12-08):** install it (Render v0.2.2, partner-reviewed, `render-oss/render-plugin-claude-code`); the user installs it and does the OAuth, and can revoke access after Phase 5 | Decision recorded here |
| 5.1 ✅ | Production start commands: API `uvicorn energy_forecast.api.app:create_app --factory --no-access-log --host 0.0.0.0 --port $PORT`; dashboard `python -m streamlit run dashboard/app.py --server.port $PORT --server.address 0.0.0.0` (`-m` puts the repo root on `sys.path`, found in 3.2); no code differences between local and prod. Done: no code change needed; rehearsed 2026-12-08 in a fresh clone (Python 3.12, runtime deps only, no `.env`), commands in README / AGENTS / ARCHITECTURE | Local "prod rehearsal" in a clean venv passes the smoke test |
| 5.2 ✅ | `.env.example` lists **every** variable (`API_URL`, `PIPELINE_TOKEN`, `AI_MOCK_MODE`, …), safe defaults = mock. Done: grouped by who reads it (API/CLIs, dashboard, platform/scripts, GitHub); `DATASET_PATH` defaults to the D2 release URL; tests check every `Settings` field + `API_URL` is listed and the file loads as a mock config | Service starts with zero variables set |
| 5.3 ✅ | `scripts/smoke_test.sh <BASE_URL>`: `/health` (90 s timeout for cold start) + `/forecast` contract + `/metrics`; exit code = verdict. Also `smoke.yml` workflow (`workflow_dispatch`) against `vars.PROD_URL`. **Decided by the user (2026-12-08):** `scripts/smoke_test.py` in stdlib Python instead of bash (no jq, runs in PowerShell, testable); `POST /forecast` (full path; stores the forecast a fresh deploy needs); only the `model` and `database` checks fail it, other degraded checks warn. Wake budget raised to 300 s after the review (as `trigger_pipeline.sh`). The Actions run needs `PROD_URL`, so it moves to 5.4 | Smoke OK locally and in Actions |
| 5.4 ✅ | `render.yaml` Blueprint: API web service (build = deps + bootstrap data/model, health check `/health`, secrets `sync: false`) + dashboard web service (`API_URL` from the API service). **Decided by the user (2026-12-08):** frankfurt, provider nvidia, `PIPELINE_TOKEN` generated by Render. Found on the deploy and fixed: configuration errors echoed the input (part of the token in the build log → `hide_input_in_errors`) and Open-Meteo 429 with `Retry-After` hung `POST /forecast` (→ fail fast). The Blueprint follows `phase5/deploy` until the phase PR is merged, then `main` | Both services **Live**; smoke OK on the public URL; `PROD_URL` variable + `PIPELINE_TOKEN` secret set in GitHub and a `daily-pipeline` run (manual dispatch) visible in `/pipeline/status` (4.3) |
| 5.4b ✅ | Persistent database (D2 changed): Postgres on Neon through `DATABASE_URL` (secret, `sync: false`); `create_db_engine` maps `postgresql://` to psycopg 3 with `pool_pre_ping` and a bounded pool (5 + 5, 10 s wait); repository contract tests also against a real Postgres (`TEST_DATABASE_URL`, CI job `postgres`). **Decided by the user (2026-12-09):** Neon over Render Postgres; `psycopg[binary]>=3.2,<4` approved | Deploy on Neon: a forecast survives a restart; smoke OK |
| 5.5 ✅ | Optional `Dockerfile` + `docker-compose.yml` (API + dashboard) as the "verifiable packaging" fallback if Render fails. **Decided by the user (2026-12-09):** a one-shot `bootstrap` service (ingest + retrain, as each Render build) before the API, SQLite in named volumes, optional `.env` read at runtime (never in the image); the compose pins `DATABASE_URL`, `DATASET_PATH`, `MODEL_PATH` and `REPORTS_DIR` so it can never use the deployed Neon database | `docker compose up` gives the same demo |
| 5.6 ✅ | Release flow: tag `v0.9.0-rc1`, deploy, smoke, rehearse a rollback in Render; document in README "Despliegue" (URL, version, build, env, start, smoke, rollback). Done: `__version__` = `0.9.0rc1` (shown by `/health`, a test ties it to the README), `smoke_test.py --expect-version`; rollback in 51 s without a build, roll forward needs *Deploy latest commit* (re-enabling auto-deploy does not deploy). Found: Open-Meteo can exhaust its **daily** quota on Render's shared IP (`POST /forecast` 502 until the next day) | Rollback rehearsed once and written down |

### Phase 6 — Documentation, release candidate and presentation (requirements 1, 7, 8)

| # | What | Done when |
|---|---|---|
| 6.0 ✅ | Open-Meteo's daily quota on Render's shared IP (found in 5.6): the dashboard drops "Run forecast" and only shows the stored forecast (the daily run makes it; "Regenerate explanation" stays, it never calls Open-Meteo); the smoke test reads `GET /forecast/latest` instead of `POST /forecast`; `daily-pipeline` retries at 08:00 UTC only if there is no successful forecast that day (`scripts/forecast_ran_today.py`). `POST /forecast` stays in the API (pipeline, `/docs`). **Decided by the user (2026-12-09):** all four, reversing the 5.3 choice of `POST /forecast` in the smoke test. Also: the Docker bootstrap stores one forecast (nothing else would locally); the smoke test warns when the stored forecast is over 2 days old. The first real 08:00 retry runs once this is on `main` | Dashboard tests without the button; smoke OK on a day Open-Meteo answers 429; retry skipped when the 05:00 run succeeded |
| 6.0b ✅ | Weather fallback: when Open-Meteo fails (quota, outage, timeout), `ForecastService` forecasts with the weather observed in the same hours a week earlier (`domain/weather_fallback.py`) instead of failing; the forecast and its summary carry `weather_source` (`open-meteo` \| `fallback`), stored in a new table `forecast_weather_sources` (`init_schema` cannot add columns on Neon). The mock explanation and the LLM prompt say so, the dashboard shows an orange badge, and the 08:00 retry treats a fallback forecast as not done. If last week's weather is incomplete, Open-Meteo's error is raised as before; `OriginOutOfRangeError` stays a 422. **Decided by the user (2026-12-09):** fallback + manual override, as 6.0b + 6.0c, including the new `weather_source` response field | Service, repository, API, dashboard and retry tests for both sources; the old 502 / exit-1 paths still tested with no fallback weather |
| 6.0c ✅ | Manual override for the fallback: optional `weather` in the token-protected `POST /pipeline/run` body (24–168 `WeatherHour` rows: `time_utc` + `WEATHER_COLUMNS`); the forecast takes the 24 hours after its origin from it (`domain/provided_weather.py`), never calls Open-Meteo and is stored with `weather_source="provided"`; a window that misses an hour is a 422. New CLI `forecast_from_here URL`: wakes the API, reads the last known hour from `GET /history`, fetches Open-Meteo's forecast from the operator's IP, from that hour (at most 5 days back) to now + 48 h, with the project's client and posts it with `PIPELINE_TOKEN` from the shell environment. The 08:00 retry counts a `provided` forecast as done. **Decided by the user (2026-12-09):** as part of "6.0b + 6.0c", including the new `weather` request field | Domain, service, pipeline, API (valid, uncovered, malformed, no token) and CLI tests (no network); a real run against a local API |
| 6.1 ✅ | `ARCHITECTURE.md` for Project III: system diagram (Mermaid in the doc + exported image) following the mandatory-diagram PDF: sources → ingest → raw (CSV) → validation/quality → quarantine → silver (`observations`) → gold (features / predictions / metrics) → model + AI → API → dashboard → user; orchestrator and monitoring as dashed control flows; table of which components are batch vs request-time, store data, transform, run business logic, control execution, consume results; data / control / business flow paragraphs; ETL vs ELT justification. Done: §1 rewritten (top-to-bottom Mermaid, colour-coded; `docs/arquitectura_sistema.svg` + `.png`), `tests/test_architecture_doc.py` guards the mandatory stages, dashed control flows and local links. **Decided by the user (2026-12-09):** export with mermaid-cli through `npx` (npm cache only, nothing in the repo; exact command in `ARCHITECTURE.md` §1.1) | Every box explains its job, not just a technology name |
| 6.2 ✅ | README rewrite: business value (decision: day-ahead scheduling and market bids), quickstart in 3 commands, train/infer, start API, start dashboard, deploy URL + version, API table, tests + CI badge, limitations. Done: header with live URLs and the system flow, quickstart (one command per line: `&&` fails in Windows PowerShell 5.1), "Valor de negocio" with the decision and the error it carries, new `## API` table, Tests/CI updated (80 % coverage, 3 jobs, API/dashboard/scripts rows), "Mejoras posibles" instead of the P. II "what P. III will add". **Decided by the user (2026-12-09):** the 05:00 run covers the 24 h after the last published hour, i.e. the day in progress, so the business value is reframed as same-day operations (reserve, ramps, intraday adjustments); a ~48 h horizon for the day-ahead auction goes to "Mejoras posibles" (README, ARCHITECTURE and diagram updated) | A stranger can follow it from a clean clone (verify in a fresh clone) |
| 6.3 ✅ | `RELEASE.md`: version, what it includes, known issues. **Decided by the user (2026-12-09):** no demo script, backup plan or rehearsal: the presentation was already given (2026-12-02). Done: known issues include the day after a holiday (measured live on 2026-12-09); `tests/test_docs_links.py` checks the local links (and their `#anchors`) of README, RELEASE and ARCHITECTURE | `RELEASE.md` linked from the README; link test green |
| 6.4 ✅ | Release-candidate risk review (E7): assisted review for secrets, input validation, timeouts, error handling, abuse of the paid AI calls (`POST /explain` and `POST /forecast` have no token or rate limit: found in the 1.3b review), SQLite write locks while `/pipeline/run` ingests (no WAL / busy timeout; measured 1.6 s per ingest, under the 5 s default wait: found in the 4.3 review), no record of the exact CSV a run ingested (`dataset-latest` is overwritten daily: found in the 6.1 review), NVIDIA answers cut off at `max_tokens=200` (the real-provider test failed twice on 2026-12-09 after the 6.0b/6.0c prompt additions; production falls back to the mock), complexity; `/security-review` + `/code-review` on the full diff since `591a240`; fix ≥ 3 real findings; final coverage check. **Decided by the user (2026-12-09):** a shared rate limit (6/min per process, 429 `rate_limited`) on `POST /forecast` and `/explain` instead of a token, so the dashboard needs no secret; `max_tokens` 200 → 400 plus one paid real-provider run; SQLite locks documented only (production is Postgres). Done: 5 code-review fixes (off-the-hour rows rejected, in-memory SQLite URLs kept, `LOG_LEVEL` case and aliases, CLI origin checked in UTC, malformed NVIDIA answers fall back), a content fingerprint of each ingested CSV in the log; `/security-review` could not run (no `origin/HEAD`), so the security pass was manual; coverage 98.9 % | Findings + fixes logged in `AI_USAGE.md` |
| 6.5 ✅ | Final `AI_USAGE.md`: per-task entries, tools and models, accepted/rejected, the agentic workflow itself (AGENTS.md, permissions, branch-per-phase with a commit per step, review). Done: tools table, agentic-workflow section (context, permissions and the `.env` gap in the shell, hook, branches, decisions, review), accepted/rejected table and the agent's own errors, before the per-step log | Every AI-written part traceable to its step entry, review and user decision (the presentation was already given: see 6.3) |
| 6.6 ✅ | Tag `v1.0.0` after the user approves; deployed version = tag in README. Done: `__version__` and the README *Versión* row at `1.0.0` (`tests/test_release.py` checks they match); after the phase 6 PR is merged the user tags `v1.0.0` and the deploy is checked with `smoke_test --expect-version 1.0.0` | — |

---

## 8. Order and dependencies

```text
Phase 0 ──► Phase 1 ──► Phase 2 ──► Phase 3 (dashboard)
              │            │
              └──► 4.1/4.2 ┴──► 4.3 (needs API + PipelineService)
                                  │
Phase 5 needs 1.x + 3.x + 4.1 ───┘──► Phase 6 (RC, then v1.0.0)
4.4, 4.5 and 5.5 are independent and can run in parallel sessions/worktrees.
```

Minimum viable demo (if time runs short, stop here and do Phase 6): 0.0, 0.2, 0.4, 1.0–1.3, 2.1–2.3, 3.0–3.3, 4.1, 5.1–5.4.

## 9. Risks

| Risk | Mitigation |
|---|---|
| Render free plan: cold start (~1 min), 512 MB RAM, ephemeral disk | Wake services before the demo; train in build (D2; artifact download is the fallback); no runtime state that must survive restarts except what the daily run recreates; docker fallback (5.5) |
| Open-Meteo forecast only valid ~3 months back / 15 days ahead | Dashboard defaults to `/forecast/latest`; daily run keeps data fresh; clear 422 message otherwise |
| Dataset freshness depends on `dsia-dataset --update` | dsia-dataset's own daily workflow refreshes the Release CSV at ~04:00 UTC, before our 05:00 run (D2) |
| NVIDIA trial limits / outages | `mock` default; fallback in `/forecast`; explicit 502/504 in `/explain` |
| Local Python 3.14 vs CI/Render 3.12 | Pin 3.12 in CI/Render, bounded deps, run tests on both before RC |
| Diffs too large to review in the presentation | §6 protocol: one row = one commit (or a few), one PR per phase, `AI_USAGE.md` per step |
