"""FastAPI application.

Usage: uvicorn energy_forecast.api.app:create_app --factory --no-access-log [--reload]

`--factory`: uvicorn calls `create_app()` at startup, so importing this module (tests, tools) has no side effects
and invalid settings still stop the process before it serves any request. `--no-access-log`: uvicorn's own access
log includes query strings; the app writes its own access line (ARCHITECTURE §4.2).
"""

import sys

from fastapi import FastAPI

from energy_forecast import __version__
from energy_forecast.api.errors import register_error_handlers
from energy_forecast.api.middleware import RequestContextMiddleware
from energy_forecast.api.rate_limit import PAID_CALLS_PER_MINUTE, WINDOW_S, RateLimiter
from energy_forecast.api.routers import explain, forecast, health, history, metrics, model, pipeline
from energy_forecast.config import Settings, load_settings
from energy_forecast.bootstrap import build_ai_status
from energy_forecast.logging_config import setup_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Builds the app: logging to stdout, uniform error handlers, request-context middleware and the routes.

    Without `settings` they are loaded from the environment / `.env`; invalid values raise here, at startup.
    """
    settings = settings or load_settings()
    setup_logging(settings.log_level, stream=sys.stdout)

    app = FastAPI(title="Energy Forecast API", version=__version__)
    app.state.settings = settings  # read by `api/dependencies.py`
    app.state.ai_status = build_ai_status()  # written by the AI client, read by `/health`
    app.state.paid_call_limiter = RateLimiter(PAID_CALLS_PER_MINUTE, WINDOW_S)  # POST /forecast and /explain
    register_error_handlers(app)
    app.add_middleware(RequestContextMiddleware)
    app.include_router(health.router)
    app.include_router(forecast.router)
    app.include_router(explain.router)
    app.include_router(history.router)
    app.include_router(model.router)
    app.include_router(metrics.router)
    app.include_router(pipeline.router)
    return app
