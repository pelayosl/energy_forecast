"""Dependencies injected into the routes (`Depends`).

`create_app(settings)` stores the settings in `app.state`; the services are built from them through `bootstrap`
the first time a route needs them and then reused, so creating the app (or calling `/health`) never opens the
database. Tests replace the services with `app.dependency_overrides[get_forecast_service]`.
"""

import threading
from typing import Annotated

from fastapi import Depends, Request

from energy_forecast.bootstrap import build_forecast_service
from energy_forecast.services.forecast import ForecastService

# Sync routes run in a thread pool: two first requests at once must not build two services
_build_lock = threading.Lock()


def get_forecast_service(request: Request) -> ForecastService:
    state = request.app.state
    if getattr(state, "forecast_service", None) is None:
        with _build_lock:
            if getattr(state, "forecast_service", None) is None:
                state.forecast_service = build_forecast_service(state.settings)
    return state.forecast_service


ForecastServiceDep = Annotated[ForecastService, Depends(get_forecast_service)]
