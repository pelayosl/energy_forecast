"""Dependencies injected into the routes (`Depends`).

`create_app(settings)` stores the settings and the shared `AIStatusRecorder` in `app.state`; the services are built from them through `bootstrap`
the first time a route needs them and then reused, so creating the app never opens the database. `/health` reads it
through a read-only engine and never creates or changes it. Tests replace the services with `app.dependency_overrides[get_forecast_service]` (or the query one).
"""

import threading
from collections.abc import Callable
from typing import Annotated, TypeVar

from fastapi import Depends, Request

from energy_forecast.bootstrap import (
    build_forecast_service,
    build_health_service,
    build_monitoring_service,
    build_query_service,
)
from energy_forecast.config import Settings
from energy_forecast.services.forecast import ForecastService
from energy_forecast.services.health import HealthService
from energy_forecast.services.monitoring import MonitoringService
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


ForecastServiceDep = Annotated[ForecastService, Depends(get_forecast_service)]
QueryServiceDep = Annotated[ForecastQueryService, Depends(get_query_service)]
MonitoringServiceDep = Annotated[MonitoringService, Depends(get_monitoring_service)]
HealthServiceDep = Annotated[HealthService, Depends(get_health_service)]
