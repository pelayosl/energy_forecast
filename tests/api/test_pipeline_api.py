"""Contract tests of `GET /pipeline/status` (ARCHITECTURE §4.2)."""

import pytest
from fastapi.testclient import TestClient

from energy_forecast.api.app import create_app
from energy_forecast.api.dependencies import get_monitoring_service
from energy_forecast.config import Settings
from energy_forecast.domain.models import PipelineStatus
from energy_forecast.domain.validator import validate_observations
from energy_forecast.services.monitoring import MonitoringService
from tests.fakes import (
    FakeModelStore,
    InMemoryObservationRepository,
    InMemoryPipelineRunRepository,
    InMemoryPredictionRepository,
    InMemoryRejectedObservationRepository,
    TickingClock,
)

pytestmark = pytest.mark.usefixtures("restore_root_logger")

RUN_FIELDS = {"run_id", "kind", "status", "started_at", "finished_at", "rows", "rows_rejected", "error"}


@pytest.fixture
def runs() -> InMemoryPipelineRunRepository:
    return InMemoryPipelineRunRepository(clock=TickingClock())


@pytest.fixture
def rejected() -> InMemoryRejectedObservationRepository:
    return InMemoryRejectedObservationRepository()


@pytest.fixture
def client(runs, rejected) -> TestClient:
    service = MonitoringService(
        InMemoryObservationRepository(), InMemoryPredictionRepository(), FakeModelStore(), runs, rejected
    )
    app = create_app(Settings(_env_file=None))
    app.dependency_overrides[get_monitoring_service] = lambda: service
    return TestClient(app)


def test_pipeline_status_lists_the_runs(client, runs, rejected, invalid_observations):
    ingest = runs.start("ingest")
    runs.finish(ingest, "ok", rows=381)
    rejected.save(ingest, validate_observations(invalid_observations)[1])
    train = runs.start("train")
    runs.finish(train, "error", error=r"FileNotFoundError: [Errno 2] No such file: 'C:\Users\someone\x.csv'")

    response = client.get("/pipeline/status")

    assert response.status_code == 200
    body = response.json()
    assert set(body) == {"last", "runs"}
    PipelineStatus.model_validate(body)  # the JSON is the documented contract
    assert set(body["last"]) == {"ingest", "train", "forecast"}
    assert body["last"]["ingest"]["rows"] == 381
    assert body["last"]["ingest"]["rows_rejected"] == 3  # the quarantine of that run (step 4.4)
    assert body["last"]["train"]["rows_rejected"] == 0
    assert body["last"]["train"]["status"] == "error"
    assert body["last"]["train"]["error"] == "FileNotFoundError"
    assert "someone" not in response.text and "x.csv" not in response.text  # no paths or messages leak
    assert body["last"]["forecast"] is None
    assert [run["run_id"] for run in body["runs"]] == [train, ingest]
    assert all(set(run) == RUN_FIELDS for run in body["runs"])


def test_pipeline_status_without_runs_is_200(client):
    response = client.get("/pipeline/status")

    assert response.status_code == 200
    assert response.json() == {"last": {"ingest": None, "train": None, "forecast": None}, "runs": []}


def test_pipeline_status_kind_and_limit(client, runs):
    for kind in ("forecast", "ingest", "forecast"):
        runs.finish(runs.start(kind), "ok")

    body = client.get("/pipeline/status", params={"kind": "forecast", "limit": 1}).json()

    assert [run["run_id"] for run in body["runs"]] == ["run-3"]


@pytest.mark.parametrize("params", [{"limit": "0"}, {"limit": "101"}, {"limit": "abc"}, {"kind": "explain"}])
def test_invalid_query_is_422(client, params):
    response = client.get("/pipeline/status", params=params)

    assert response.status_code == 422
    error = response.json()["error"]
    assert error["code"] == "validation_error"
    assert next(iter(params)) in error["message"]


def test_openapi_documents_pipeline_status(client):
    operation = client.get("/openapi.json").json()["paths"]["/pipeline/status"]["get"]

    assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/PipelineStatus")
    assert {"422", "500"} <= set(operation["responses"])
    assert {parameter["name"] for parameter in operation["parameters"]} == {"kind", "limit"}
