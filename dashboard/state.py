"""Streamlit glue shared by the pages: one API client, cached reads and error reporting with request ids.

Tests replace `get_client` to run the pages against the in-process app or a fake transport.
"""

from datetime import datetime, timezone

import streamlit as st

from dashboard.api_client import ApiClient, ApiClientError, ApiError
from energy_forecast.api.schemas import HealthResponse
from energy_forecast.domain.models import Forecast, History, LiveMetrics, PipelineStatus, RunKind, TrainingResult

READ_TTL = "60s"  # reads are cheap for the API; this only avoids refetching on every widget change
HEALTH_TTL = "10s"  # the operations view should notice a failure quickly
AWAKE_TTL = "5m"  # Render puts the API to sleep after 15 idle minutes; within 5 it was just answering
MAX_RECORDED_ERRORS = 20
ERRORS_KEY = "api_errors"  # newest first; the operations view (3.3) lists them


@st.cache_resource
def get_client() -> ApiClient:
    return ApiClient.from_env()


@st.cache_data(ttl=AWAKE_TTL, show_spinner=False)
def _wake() -> bool:
    get_client().wake()
    return True  # failures raise, so they are not cached


def ensure_awake() -> None:
    """Before the pages read: waits, with a notice, for an API that Render put to sleep. A failure is not shown
    here: the pages' own calls fail next and show it with their request ids."""
    with st.spinner("Waking up the API… a free Render service sleeps when idle and takes up to a minute to start",
                    show_time=True):  # Streamlit shows it only after 0.5 s, so an awake API shows nothing
        try:
            _wake()
        except ApiClientError:
            pass


@st.cache_data(ttl=READ_TTL, show_spinner=False)
def latest_forecast() -> Forecast | None:
    return get_client().latest_forecast()


@st.cache_data(ttl=READ_TTL, show_spinner=False)
def history(start: datetime | None = None, end: datetime | None = None) -> History:
    return get_client().history(start, end)


@st.cache_data(ttl=HEALTH_TTL, show_spinner=False)
def health() -> HealthResponse:
    return get_client().health()


@st.cache_data(ttl=READ_TTL, show_spinner=False)
def metrics(days: int) -> LiveMetrics:
    return get_client().metrics(days)


@st.cache_data(ttl=READ_TTL, show_spinner=False)
def model() -> TrainingResult | None:
    """`None` if the API has no trained model (its own 503 `model_unavailable`); cached like a result, so a
    missing model is not asked for again on every rerun. Any other failure is raised."""
    try:
        return get_client().model()
    except ApiError as error:
        if error.status_code == 503 and error.code == "model_unavailable":
            return None
        raise


@st.cache_data(ttl=HEALTH_TTL, show_spinner=False)
def pipeline_status(kind: RunKind | None = None, limit: int = 20) -> PipelineStatus:
    return get_client().pipeline_status(kind, limit)


def refresh() -> None:
    """After a write (`POST /forecast`, `/explain`): the next reads go to the API."""
    st.cache_data.clear()


def init_session() -> None:
    if ERRORS_KEY not in st.session_state:
        st.session_state[ERRORS_KEY] = []


def show_error(action: str, error: ApiClientError) -> None:
    """Shows a failed call with its request id (the same id is in the API's access log) and records it."""
    status = error.status_code if isinstance(error, ApiError) else None
    code = error.code if isinstance(error, ApiError) else "api_unavailable"
    st.session_state.setdefault(ERRORS_KEY, []).insert(0, {
        "time": datetime.now(timezone.utc), "action": action, "status": status, "code": code,
        "message": error.message, "request_id": error.request_id,
    })
    del st.session_state[ERRORS_KEY][MAX_RECORDED_ERRORS:]
    where = f"HTTP {status} · `{code}`" if status is not None else "No answer from the API"
    st.error(f"{error.message}\n\n{where} · request id `{error.request_id}`", title=f"{action} failed",
             icon=":material/error:")
