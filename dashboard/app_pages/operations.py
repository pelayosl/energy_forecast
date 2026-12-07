"""Operations view: is the service healthy, how wrong are the forecasts in production, what did the pipeline do,
which model is serving, and which calls failed (with the request id to find them in the API log).

Everything comes from the API through `dashboard.state`; data shaping lives in `dashboard.ops` (tested).
"""

from datetime import datetime, timezone

import streamlit as st

from dashboard import state
from dashboard.api_client import ApiClientError
from dashboard.charts import mae_by_hour_chart
from dashboard.ops import (
    CHECK_NAMES,
    Badge,
    age_label,
    drift_badge,
    errors_frame,
    mae_by_hour_frame,
    run_badge,
    runs_frame,
    status_badge,
)

WINDOWS = [7, 30, 90]  # days; the API accepts 1 to 90
RUN_KINDS = ["ingest", "train", "forecast"]


def _badge(badge: Badge) -> None:
    label, color, icon = badge
    st.badge(label, color=color, icon=icon)


def _load(action: str, read):
    """`read()` or `None` after showing the error (with its request id)."""
    try:
        return read()
    except ApiClientError as error:
        state.show_error(action, error)
        return None


now = datetime.now(timezone.utc)

# --- Health --------------------------------------------------------------------------------------------------------

with st.container(horizontal=True, vertical_alignment="center"):
    st.subheader("Service health", anchor=False)
    if st.button("Refresh", icon=":material/refresh:", type="tertiary", key="refresh_operations",
                 help="Reload everything from the API (health is otherwise cached for 10 s, the rest for 60 s)"):
        state.refresh()

health = _load("Load /health", state.health)
if health is not None:
    with st.container(horizontal=True, vertical_alignment="center"):
        _badge(status_badge(health.status))
        st.caption(f"API version {health.version} · checked {age_label(health.ts, now)} · `/health` only reports "
                   "known state: it never calls Open-Meteo or the AI provider")
    checks = health.checks.model_dump()
    for column, (name, label) in zip(st.columns(len(CHECK_NAMES), border=True), CHECK_NAMES.items()):
        with column:
            st.markdown(f"**{label}**")
            _badge(status_badge(checks[name]["status"]))
            st.caption(checks[name]["detail"])

# --- Live error and drift ------------------------------------------------------------------------------------------

st.subheader("Live forecast error", anchor=False)
days = st.segmented_control("Window", WINDOWS, default=WINDOWS[0], required=True, key="metrics_days",
                            format_func=lambda value: f"Last {value} days")
live = _load("Load /metrics", lambda: state.metrics(days))

model, model_loaded = None, False  # `None` after a successful call = the API has no trained model
try:
    model, model_loaded = state.model(), True
except ApiClientError as error:
    state.show_error("Load /model", error)

if live is not None:
    metrics = live.metrics
    with st.container(horizontal=True):
        st.metric("Verified hours", f"{live.verified_hours:,}", border=True,
                  help="Hours with a stored prediction and the real demand ingested afterwards")
        st.metric("Live MAE", "—" if metrics is None else f"{metrics.mae:,.0f} MW", border=True,
                  help="Mean absolute error of the verified hours")
        st.metric("Live / test MAE", "—" if live.mae_ratio is None else f"{live.mae_ratio:.2f}×", border=True,
                  help="Every verified hour of the window, whichever model predicted it, against the test MAE of the "
                       "saved model" + ("" if live.test_mae_mw is None else f" ({live.test_mae_mw:,.0f} MW)"))
        st.metric("RMSE", "—" if metrics is None else f"{metrics.rmse:,.0f} MW", border=True)
        st.metric("MAPE", "—" if metrics is None else f"{metrics.mape:.1f} %", border=True)
    with st.container(horizontal=True, vertical_alignment="center"):
        _badge(drift_badge(live.drift, live.test_mae_mw))
        current = live.current_model_mae_mw
        st.caption(f"Only the current model counts for drift: {live.current_model_verified_hours} verified hours"
                   + ("" if current is None or not live.test_mae_mw
                      else f", live MAE {current:,.0f} MW = {current / live.test_mae_mw:.2f}× test MAE"))
    st.echarts_chart(mae_by_hour_chart(mae_by_hour_frame(live, model)), height=300, key="mae_by_hour_chart",
                     alt="Live error by local hour next to the error the model had on the test set")
    st.caption("Bars: every verified hour of the window (all models); line: the saved model's test MAE.")

# --- Pipeline ------------------------------------------------------------------------------------------------------

st.subheader("Pipeline runs", anchor=False)
kind = st.segmented_control("Kind", RUN_KINDS, key="runs_kind", help="Empty = every kind")
pipeline = _load("Load /pipeline/status", lambda: state.pipeline_status(kind))
if pipeline is not None:
    for column, run_kind in zip(st.columns(len(RUN_KINDS), border=True), RUN_KINDS):
        with column:
            st.markdown(f"**Last {run_kind}**")
            run = pipeline.last.get(run_kind)
            if run is None:
                st.caption("Never ran")
            else:
                _badge(run_badge(run.status))
                st.caption(f"{age_label(run.started_at, now)} · {run.rows:,} rows"
                           + (f" · `{run.error}`" if run.error else ""))
    st.dataframe(runs_frame(pipeline.runs), hide_index=True, key="pipeline_runs",
                 column_config={"Duration (s)": st.column_config.NumberColumn(format="%.1f"),
                                "Rows": st.column_config.NumberColumn(format="%,d")},
                 alt="Latest pipeline runs, newest first, with status, duration, rows and error type")

# --- Model card ----------------------------------------------------------------------------------------------------

st.subheader("Model", anchor=False)
if model_loaded and model is None:
    st.info("No trained model is available: run `train` (or the pipeline).", icon=":material/info:")
elif model is not None:
    best = model.metrics.get(model.best_model)  # the API only checks types, not that this key exists
    with st.container(horizontal=True):
        st.metric("Model version", model.model_version, border=True)
        st.metric("Best model", model.best_model.upper(), border=True, help="Chosen on the validation set")
        st.metric("Test MAE", "—" if best is None else f"{best.mae:,.0f} MW", border=True)
        st.metric("Test RMSE", "—" if best is None else f"{best.rmse:,.0f} MW", border=True)
        st.metric("Test MAPE", "—" if best is None else f"{best.mape:.1f} %", border=True)
    st.caption(f"Trained on {model.train_start:%Y-%m-%d} to {model.train_end:%Y-%m-%d} · tested on "
               f"{model.test_start:%Y-%m-%d} to {model.test_end:%Y-%m-%d} · {len(model.features)} features")
    with st.expander("Features"):
        st.markdown(", ".join(f"`{feature}`" for feature in model.features))

# --- Failed calls --------------------------------------------------------------------------------------------------

st.subheader("Failed calls in this session", anchor=False)
records = st.session_state.get(state.ERRORS_KEY, [])
if records:
    st.dataframe(errors_frame(records), hide_index=True, key="session_errors",
                 alt="Failed API calls of this session, newest first, with their request ids")
    st.caption("Each request id is also in the API's access log (`request_id=…`), next to the cause of the error.")
else:
    st.caption("No failed calls in this session.")
