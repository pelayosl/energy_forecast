"""Aplicación FastAPI.

Uso: uvicorn energy_forecast.api.app:app --reload
"""

import sys

from fastapi import FastAPI

from energy_forecast import __version__
from energy_forecast.api.errors import register_error_handlers
from energy_forecast.api.middleware import RequestContextMiddleware
from energy_forecast.config import Settings, load_settings
from energy_forecast.logging_config import setup_logging


def create_app(settings: Settings | None = None) -> FastAPI:
    """Builds the app: logging to stdout, uniform error handlers and the request-context middleware."""
    settings = settings or load_settings()
    setup_logging(settings.log_level, stream=sys.stdout)

    app = FastAPI(title="Energy Forecast API", version=__version__)
    register_error_handlers(app)
    app.add_middleware(RequestContextMiddleware)
    # TODO (1.2): `app.include_router(health.router)` and `app.include_router(forecast.router)`.
    return app


# TODO (1.2): uncomment once the routes and `dependencies.py` exist.
# app = create_app()
