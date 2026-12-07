"""The operations view, run headless with `AppTest` against the real app (in-process)."""

from pathlib import Path

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from dashboard import state
from dashboard.api_client import ApiClient
from tests.dashboard.conftest import build_app, mock_client
from tests.fakes import FailingAIClient, FakeModelStore

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"
PAGE = "app_pages/operations.py"

pytestmark = [
    pytest.mark.usefixtures("restore_root_logger"),
    pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument with the TestClient"),
]


@pytest.fixture
def open_app(monkeypatch):
    def open_(client: ApiClient) -> AppTest:
        monkeypatch.setattr(state, "get_client", lambda: client)
        st.cache_data.clear()
        app = AppTest.from_file(str(APP), default_timeout=60).run()
        assert not app.exception, app.exception
        return app

    return open_


def _table(app: AppTest, column: str):
    """The table with that column (`AppTest` only keys interactive dataframes)."""
    return next(frame.value for frame in app.dataframe if column in frame.value.columns)


def _text(app: AppTest) -> str:
    return "\n".join(str(element.value) for element in [*app.markdown, *app.caption, *app.error, *app.info])


def test_operations_view_shows_health_metrics_pipeline_and_model(open_app, client):
    app = open_app(client)
    app.button(key="run_forecast").click().run()

    app.switch_page(PAGE).run()

    assert not app.exception
    text = _text(app)
    for check in ("Model", "Database", "Last pipeline run", "AI provider", "Drift"):
        assert f"**{check}**" in text
    labels = [metric.label for metric in app.metric]
    assert "Verified hours" in labels
    assert "Model version" in labels
    assert len(app.echarts_chart) == 1  # MAE by hour
    runs = _table(app, "Kind")
    assert runs["Kind"].tolist() == ["forecast"]
    assert "No failed calls in this session" in text


def test_a_provoked_ai_failure_shows_in_health_and_in_the_error_log(open_app, observations, store, weather):
    """DEVELOPMENT_PLAN 3.3 "done when": the same failure as `AI_MOCK_MODE=down`, seen from the operations view."""
    app = open_app(ApiClient(TestClient(build_app(observations, store, weather, ai_client=FailingAIClient()))))
    app.button(key="run_forecast").click().run()
    app.button(key="regenerate_explanation").click().run()
    request_id = app.session_state[state.ERRORS_KEY][0]["request_id"]

    app.switch_page(PAGE).run()

    assert not app.exception
    assert ":orange-badge[:material/warning: Degraded]" in _text(app)  # overall status and the ai_provider check
    errors = _table(app, "Request id")
    assert errors["Request id"].tolist()[0] == request_id
    assert errors["HTTP"].tolist()[0] == 502


def test_without_a_model_the_card_says_retrain_and_no_error_is_recorded(open_app, observations, weather):
    app = open_app(ApiClient(TestClient(build_app(observations, FakeModelStore(), weather))))

    app.switch_page(PAGE).run()

    assert not app.exception
    assert any("No trained model" in info.value for info in app.info)
    assert not [e for e in app.session_state[state.ERRORS_KEY] if e["action"] == "Load /model"]


def test_a_503_that_is_not_the_api_is_an_error_not_a_missing_model(open_app):
    """e.g. Render's own 503 page while the service restarts."""
    app = open_app(mock_client(lambda request: httpx.Response(503, text="Service Unavailable")))

    app.switch_page(PAGE).run()

    assert not app.exception
    assert any(e["action"] == "Load /model" for e in app.session_state[state.ERRORS_KEY])
    assert not any("No trained model" in info.value for info in app.info)


def test_operations_view_with_the_api_down_shows_errors_not_a_crash(open_app):
    def refuse(request):
        raise httpx.ConnectError("refused")

    app = open_app(mock_client(refuse))
    app.switch_page(PAGE).run()

    assert not app.exception
    assert app.error
