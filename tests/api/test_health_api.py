"""Contract tests of `GET /health` (ARCHITECTURE §4.2): always 200, with one entry per check."""

from datetime import datetime, timedelta

import pytest
from fastapi.testclient import TestClient

from energy_forecast import __version__
from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_health_service
from energy_forecast.config import Settings
from energy_forecast.infrastructure.ai_status import AIStatusRecorder
from energy_forecast.infrastructure.db import create_db_engine, init_schema
from energy_forecast.infrastructure.repositories import SqlPredictionRepository
from energy_forecast.services.health import HealthService
from energy_forecast.services.monitoring import MonitoringService
from tests.fakes import (
    FakeModelStore,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
)
from tests.infrastructure.test_prediction_repository_contract import make_forecast, make_summary

pytestmark = pytest.mark.usefixtures("restore_root_logger")

CHECKS = {"model", "database", "last_pipeline_run", "ai_provider", "drift"}


def test_health_is_200_and_lists_every_check():
    app = create_app(Settings(_env_file=None))
    # Nothing ingested, no model, no runs: every check is degraded but the AI provider and drift (no data yet)
    observations, store, runs = InMemoryObservationRepository(), FakeModelStore(), InMemoryPipelineRunRepository()
    monitoring = MonitoringService(observations, InMemoryPredictionRepository(), store, runs, InMemoryRejectedObservationRepository())
    app.dependency_overrides[get_health_service] = lambda: HealthService(
        observations, store, runs, AIStatusRecorder(), ai_provider="mock", monitoring=monitoring,
    )

    response = TestClient(app).get("/health")

    assert response.status_code == 200  # degraded is still 200: Render must not restart the service
    body = response.json()
    assert set(body) == {"status", "version", "ts", "checks"}
    assert body["status"] == "degraded"
    assert body["version"] == __version__
    assert datetime.fromisoformat(body["ts"]).utcoffset() == timedelta(0)
    assert set(body["checks"]) == CHECKS
    assert all(set(check) == {"status", "detail"} for check in body["checks"].values())
    assert {name for name, check in body["checks"].items() if check["status"] == "degraded"} == CHECKS - {"ai_provider", "drift"}


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(
        _env_file=None, database_url=f"sqlite:///{(tmp_path / 'energy.db').as_posix()}",
        model_path=tmp_path / "model.joblib", reports_dir=tmp_path / "reports", ai_mock_mode="down",
    )


def test_a_failed_explain_shows_up_in_health(settings):
    """Real wiring, no network: the AI client of `/explain` and the `ai_provider` check share the recorder."""
    engine = create_db_engine(settings.database_url)
    init_schema(engine)
    SqlPredictionRepository(engine).save(make_forecast(), make_summary())
    engine.dispose()
    client = TestClient(create_app(settings))

    before = client.get("/health").json()["checks"]["ai_provider"]
    explain = client.post("/explain", json={})
    after = client.get("/health").json()

    assert before["status"] == "ok"
    assert explain.status_code == 502
    assert after["checks"]["ai_provider"]["status"] == "degraded"
    assert after["status"] == "degraded"


@pytest.mark.parametrize("database_url", ["sqlite:///{tmp}/missing/dir/energy.db", "nosuchdb://{tmp}/energy"])
def test_health_without_a_usable_database_is_still_200_and_creates_nothing(tmp_path, database_url):
    settings = Settings(
        _env_file=None, database_url=database_url.format(tmp=tmp_path.as_posix()),
        model_path=tmp_path / "model.joblib", reports_dir=tmp_path / "reports",
    )

    response = TestClient(create_app(settings)).get("/health")

    assert response.status_code == 200
    checks = response.json()["checks"]
    assert checks["database"]["status"] == checks["last_pipeline_run"]["status"] == "degraded"
    assert checks["drift"] == {"status": "ok", "detail": "no verdict: the database cannot be read"}  # reported once
    assert tmp_path.as_posix() not in response.text and str(tmp_path) not in response.text
    assert not (tmp_path / "missing").exists()


def test_openapi_documents_health():
    client = TestClient(create_app(Settings(_env_file=None)))

    operation = client.get("/openapi.json").json()["paths"]["/health"]["get"]

    assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/HealthResponse")
