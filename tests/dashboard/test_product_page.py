"""The product view, run headless with `AppTest` against the real app (in-process) or a failing transport."""

from pathlib import Path

import httpx
import pytest
import streamlit as st
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from dashboard import state
from dashboard.api_client import ApiClient
from dashboard.shaping import LOCAL_TIMEZONE
from tests.conftest import FORECAST_ORIGIN
from tests.dashboard.conftest import build_app, mock_client
from tests.fakes import FailingAIClient

APP = Path(__file__).resolve().parents[2] / "dashboard" / "app.py"

pytestmark = [
    pytest.mark.usefixtures("restore_root_logger"),
    pytest.mark.filterwarnings("ignore:You should not use the 'timeout' argument with the TestClient"),
]


@pytest.fixture
def open_app(monkeypatch):
    """Opens the dashboard with `client` as its API; caches are process-wide, so each test starts empty."""

    def open_(client: ApiClient) -> AppTest:
        monkeypatch.setattr(state, "get_client", lambda: client)
        st.cache_data.clear()
        app = AppTest.from_file(str(APP), default_timeout=60).run()
        assert not app.exception, app.exception
        return app

    return open_


def _text(app: AppTest) -> str:
    return "\n".join(str(element.value) for element in [*app.markdown, *app.caption, *app.error, *app.info])


def test_without_a_forecast_it_says_the_daily_pipeline_makes_it(open_app, client):
    app = open_app(client)

    assert app.info[0].proto.title == "No forecast yet"
    assert "daily pipeline" in app.info[0].value
    assert not app.error
    # The history explorer still works, and ends on the newest day with data (not today, not a forecast's day)
    last_day = FORECAST_ORIGIN.tz_convert(LOCAL_TIMEZONE).date()
    assert app.date_input(key="history_days").value[1] == last_day


def test_the_stored_forecast_shows_cards_charts_and_explanation(open_app, client):
    client.forecast()  # as the daily pipeline stores it

    app = open_app(client)

    assert not app.exception
    assert not app.error
    labels = [metric.label for metric in app.metric]
    assert [label.split(" · ")[0] for label in labels[:3]] == ["Peak", "Valley", "Energy in 24 h"]
    assert len(app.echarts_chart) == 3  # context, week ago, history
    assert "Explained." in _text(app)
    assert app.subheader[0].value.startswith("Next 24 hours from")


def test_the_dashboard_never_runs_a_forecast(open_app, client):
    # Open-Meteo limits Render's shared IP per day (6.0): only the daily pipeline calls POST /forecast
    client.forecast()

    app = open_app(client)

    assert [button.key for button in app.button] == ["regenerate_explanation"]


def test_a_failed_explanation_shows_the_request_id_and_is_recorded(open_app, observations, store, weather):
    client = ApiClient(TestClient(build_app(observations, store, weather, ai_client=FailingAIClient())))
    client.forecast()  # the forecast falls back to the mock text
    app = open_app(client)

    app.button(key="regenerate_explanation").click().run()

    assert not app.exception
    error = app.error[0]
    assert error.proto.title == "Regenerate explanation failed"
    recorded = app.session_state[state.ERRORS_KEY][0]
    assert recorded["status"] == 502
    assert recorded["request_id"] in error.value
    assert ":orange-badge[:material/warning: Mock text: the AI provider failed]" in _text(app)  # `st.badge`


def test_an_unreachable_api_is_an_error_not_a_crash(open_app):
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    app = open_app(mock_client(refuse))

    assert app.error
    assert "No answer from the API" in app.error[0].value
    assert app.session_state[state.ERRORS_KEY][0]["code"] == "api_unavailable"
    assert not app.info  # not "no forecast yet": we don't know


def test_the_api_is_woken_once_before_the_first_read(open_app, client, monkeypatch):
    """A sleeping Render API gets up to 90 s on the first load, not the 10 s of a read; reruns don't wait again."""
    calls = []
    wake = client.wake
    monkeypatch.setattr(client, "wake", lambda: calls.append("wake") or wake())
    latest = client.latest_forecast
    monkeypatch.setattr(client, "latest_forecast", lambda: calls.append("latest") or latest())

    app = open_app(client)
    app.run()

    assert calls[:2] == ["wake", "latest"]
    assert calls.count("wake") == 1


def test_a_failed_wake_up_leaves_the_error_to_the_page(open_app):
    def time_out(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("asleep")

    app = open_app(mock_client(time_out))

    actions = [e["action"] for e in app.session_state[state.ERRORS_KEY]]
    assert "Load the latest forecast" in actions  # the page's own calls report it, each with its request id
    assert not any("wak" in action.lower() for action in actions)
    assert "reload in a minute" in app.error[0].value


def test_an_invalid_api_url_is_a_message_not_a_traceback(monkeypatch):
    monkeypatch.setenv("API_URL", "my-api.onrender.com")
    st.cache_resource.clear()

    app = AppTest.from_file(str(APP), default_timeout=60).run()

    assert not app.exception
    assert "API_URL" in app.error[0].value


def test_a_range_longer_than_the_api_allows_is_a_warning(open_app, client):
    app = open_app(client)
    first, _ = app.date_input(key="history_days").value

    app.date_input(key="history_days").set_value((first.replace(year=first.year - 1), first)).run()

    assert app.warning
    assert "31 days" in app.warning[0].value
