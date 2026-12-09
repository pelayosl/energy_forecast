"""Dependencies injected into the routes (`Depends`).

`create_app(settings)` stores the settings and the shared `AIStatusRecorder` in `app.state`; the services are built from them through `bootstrap`
the first time a route needs them and then reused, so creating the app never opens the database. `/health` reads it
through a read-only engine and never creates or changes it. Tests replace the services with `app.dependency_overrides[get_forecast_service]` (or the query one).
"""

import secrets
import threading
from collections.abc import Callable
from typing import Annotated, TypeVar

from fastapi import Depends, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from energy_forecast.api.errors import AppError
from energy_forecast.api.rate_limit import retry_after_header
from energy_forecast.bootstrap import (
    build_forecast_service,
    build_health_service,
    build_monitoring_service,
    build_pipeline_service,
    build_query_service,
)
from energy_forecast.config import Settings
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.health import HealthService
from energy_forecast.services.monitoring import MonitoringService
from energy_forecast.services.pipeline import PipelineService
from energy_forecast.services.queries import ForecastQueryService

Service = TypeVar("Service")

# Sync routes run in a thread pool: two first requests at once must not build a service twice
_build_lock = threading.Lock()


def _built_once(request: Request, name: str, build: Callable[[Settings], Service]) -> Service:
    state = request.app.state
    if getattr(state, name, None) is None:
        with _build_lock:
            if getattr(state, name, None) is None:
                setattr(state, name, build(state.settings))
    return getattr(state, name)


def get_forecast_service(request: Request) -> ForecastService:
    ai_status = request.app.state.ai_status
    return _built_once(request, "forecast_service", lambda settings: build_forecast_service(settings, ai_status))


def get_query_service(request: Request) -> ForecastQueryService:
    return _built_once(request, "query_service", build_query_service)


def get_monitoring_service(request: Request) -> MonitoringService:
    return _built_once(request, "monitoring_service", build_monitoring_service)


def get_health_service(request: Request) -> HealthService:
    ai_status = request.app.state.ai_status
    return _built_once(request, "health_service", lambda settings: build_health_service(settings, ai_status))


def get_pipeline_service(request: Request) -> PipelineService:
    """Built once per app: one engine for the life of the process, and one lock, so runs never overlap."""
    ai_status = request.app.state.ai_status
    return _built_once(request, "pipeline_service", lambda settings: build_pipeline_service(settings, ai_status))


# `auto_error=False`: a missing or malformed header reaches `require_pipeline_token` as `None`, so every refusal
# answers the uniform error body; the scheme also documents the header in `/docs`
_bearer = HTTPBearer(auto_error=False, description="PIPELINE_TOKEN of the server")


def require_pipeline_token(
    request: Request, credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]
) -> None:
    """503 if the server has no `PIPELINE_TOKEN` (the endpoint is off), 401 unless `Bearer <PIPELINE_TOKEN>`.

    Compared in constant time; neither the expected nor the received value is ever logged or echoed.
    """
    expected = request.app.state.settings.pipeline_token
    if expected is None:
        raise AppError(503, "pipeline_run_disabled", "Pipeline runs are disabled: PIPELINE_TOKEN is not configured")
    received = credentials.credentials if credentials is not None else ""
    if not secrets.compare_digest(received.encode(), expected.get_secret_value().encode()):
        raise AppError(401, "unauthorized", "Missing or invalid bearer token")


def limit_paid_calls(request: Request) -> None:
    """429 `rate_limited` once `POST /forecast` and `POST /explain` together pass the per-process budget
    (`api/rate_limit.py`). Runs before the body is validated and before any service is built, so a request
    that then fails validation (422) still counts: cheap, and a flood of valid requests blocks just the same."""
    wait_s = request.app.state.paid_call_limiter.acquire()
    if wait_s is not None:
        retry_after = retry_after_header(wait_s)
        raise AppError(429, "rate_limited",
                       f"Too many forecast or explanation requests; retry in {retry_after} s",
                       headers={"Retry-After": retry_after})


ForecastServiceDep = Annotated[ForecastService, Depends(get_forecast_service)]
PipelineServiceDep = Annotated[PipelineService, Depends(get_pipeline_service)]
QueryServiceDep = Annotated[ForecastQueryService, Depends(get_query_service)]
MonitoringServiceDep = Annotated[MonitoringService, Depends(get_monitoring_service)]
HealthServiceDep = Annotated[HealthService, Depends(get_health_service)]
