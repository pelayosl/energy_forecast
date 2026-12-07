"""Product view: the latest 24 h forecast, how it compares with last week, its AI explanation and the history.

Everything comes from the API through `dashboard.state`; data shaping lives in `dashboard.shaping` (tested).
"""

from datetime import datetime, timedelta, timezone

import streamlit as st

from dashboard import state
from dashboard.api_client import ApiClientError
from dashboard.charts import context_chart, history_chart, week_ago_chart
from dashboard.shaping import (
    LOCAL_TIMEZONE,
    PREDICTED,
    REAL,
    WEEK,
    HourValue,
    context_frame,
    forecast_summary,
    history_frame,
    history_mae,
    history_window,
    hour_label,
    provider_badge,
    week_ago_frame,
)

CHART_HEIGHT = 360
HORIZON = timedelta(hours=24)


def _metric(label: str, value: str, change_pct: float | None, help_text: str) -> None:
    st.metric(label, value, delta=None if change_pct is None else f"{change_pct:+.1f}%", delta_color="off",
              delta_description=None if change_pct is None else "vs a week earlier", help=help_text, border=True)


def _hour_metric(name: str, hour: HourValue) -> None:
    _metric(f"{name} · {hour.label}", f"{hour.mw:,.0f} MW", hour.change_pct,
            f"{name} hour of the forecast, compared with the real demand of the same hour one week earlier")


# --- Actions -------------------------------------------------------------------------------------------------------

with st.container(horizontal=True, vertical_alignment="center"):
    run_clicked = st.button("Run forecast", icon=":material/play_arrow:", type="primary", key="run_forecast",
                            help="POST /forecast: predicts the 24 hours after the last known demand and stores it")
    explain_clicked = st.button("Regenerate explanation", icon=":material/refresh:", key="regenerate_explanation",
                                help="POST /explain: asks the AI provider again; a provider failure is shown, "
                                     "not replaced by a mock text")

if run_clicked:
    try:
        with st.spinner("Running the forecast (weather forecast + model + AI explanation)…"):
            created = state.get_client().forecast()
        state.refresh()
        st.toast(f"Forecast from {hour_label(created.origin)} stored", icon=":material/check_circle:")
    except ApiClientError as error:
        state.show_error("Run forecast", error)

if explain_clicked:
    try:
        with st.spinner("Asking the AI provider…"):
            explained = state.get_client().explain()
        state.refresh()
        st.toast(f"New explanation from {explained.provider}", icon=":material/check_circle:")
    except ApiClientError as error:
        state.show_error("Regenerate explanation", error)

# --- Latest forecast -----------------------------------------------------------------------------------------------

forecast = context = None
loaded = False  # `forecast is None` alone can't tell "none stored yet" from "the API failed"
try:
    forecast = state.latest_forecast()
    loaded = True
except ApiClientError as error:
    state.show_error("Load the latest forecast", error)

if forecast is not None:
    try:
        context = state.history(forecast.origin - WEEK, forecast.origin + HORIZON)
    except ApiClientError as error:
        state.show_error("Load the demand of the last week", error)

if loaded and forecast is None:
    st.info("Nothing has been forecast yet. Run a forecast with the button above, or wait for the daily pipeline.",
            title="No forecast yet", icon=":material/info:")
elif forecast is not None:
    st.subheader(f"Next 24 hours from {hour_label(forecast.origin)}", anchor=False)
    st.caption(f"Model `{forecast.model_version}` · the origin was the last hour with known demand when it ran; "
               "real demand known since then is drawn over the forecast")

    if context is not None:
        summary = forecast_summary(forecast, context)
        with st.container(horizontal=True):
            _hour_metric("Peak", summary.peak)
            _hour_metric("Valley", summary.valley)
            _metric("Energy in 24 h", f"{summary.total_mwh:,.0f} MWh", summary.total_change_pct,
                    "Sum of the 24 hourly predictions, compared with the same 24 hours one week earlier")

        context_col, week_col = st.columns([3, 2])
        with context_col, st.container(border=True):
            st.markdown("**Last week and the forecast**")
            frame = context_frame(context, forecast)
            st.echarts_chart(
                context_chart(frame, len(forecast.predictions)),
                height=CHART_HEIGHT, key="context_chart",
                alt=f"{REAL} of the week before {hour_label(forecast.origin)} and the 24 hour forecast after it",
            )
        with week_col, st.container(border=True):
            st.markdown("**Forecast vs the same hours a week earlier**")
            st.echarts_chart(
                week_ago_chart(week_ago_frame(context, forecast)), height=CHART_HEIGHT, key="week_ago_chart",
                alt="Forecast for the next 24 hours next to the real demand of the same hours one week earlier",
            )

    with st.container(border=True):
        label, color, icon = provider_badge(forecast.provider, forecast.ai_model)
        with st.container(horizontal=True, vertical_alignment="center"):
            st.markdown("**AI explanation**")
            st.badge(label, color=color, icon=icon)
        if forecast.explanation:
            st.markdown(forecast.explanation)
        else:
            st.caption("This forecast was stored without an explanation. Use *Regenerate explanation*.")

# --- History explorer ----------------------------------------------------------------------------------------------

st.subheader("Demand history", anchor=False)
try:  # the API's default window ends at the last hour with known demand, even if no forecast ran since
    newest = state.history().end
except ApiClientError as error:
    newest = datetime.now(timezone.utc)
    st.caption(f"Could not read the newest day with data (request id `{error.request_id}`): the range ends today.")
last_day = newest.astimezone(LOCAL_TIMEZONE).date()
days = st.date_input("Days (Madrid time, up to 31)", value=(last_day - timedelta(days=6), last_day),
                     max_value=last_day + timedelta(days=1), key="history_days")

if len(days) == 2:
    try:
        start, end = history_window(*days)
    except ValueError as error:
        st.warning(str(error), icon=":material/warning:")
    else:
        try:
            explored = state.history(start, end)
        except ApiClientError as error:
            state.show_error("Load the history", error)
        else:
            mae = history_mae(explored)
            st.metric("Mean absolute error of the shown predictions", "—" if mae is None else f"{mae:,.0f} MW",
                      help="Only the hours with both a real value and a stored prediction")
            frame = history_frame(explored)
            st.echarts_chart(history_chart(frame), height=CHART_HEIGHT, key="history_chart",
                             alt=f"{REAL} and {PREDICTED.lower()} demand per hour from {days[0]} to {days[1]}")
            st.dataframe(frame, hide_index=True, height=240, key="history_table",
                         alt=f"Hourly {REAL.lower()} and {PREDICTED.lower()} demand, Madrid time",
                         column_config={column: st.column_config.NumberColumn(format="%,.0f MW")
                                        for column in (REAL, PREDICTED)})
elif days:
    st.caption("Pick the last day of the range.")
else:
    st.caption("Pick a range of days.")
