"""Entry point of the dashboard: `python -m streamlit run dashboard/app.py` from the repository root.

`python -m` puts the root on `sys.path`, so the pages can import `dashboard` and the API contracts. The
dashboard only talks HTTP to the API at `API_URL` (default: the local API).
"""

import streamlit as st

from dashboard import state

st.set_page_config(page_title="Spain electricity demand forecast", page_icon=":material/bolt:", layout="wide")
state.init_session()

page = st.navigation(
    [
        st.Page(
            "app_pages/product.py", title="Forecast", icon=":material/show_chart:", default=True,
            help="Next 24 hours of Spain's electricity demand, the AI explanation and the past demand.",
        ),
        st.Page(
            "app_pages/operations.py", title="Operations", icon=":material/monitor_heart:",
            help="Service health, live forecast error and drift, pipeline runs, the model card and failed calls.",
        ),
    ],
    position="top",
)

st.title("Spain electricity demand forecast", anchor=False)
try:
    api_url = state.get_client().base_url
except ValueError as error:  # a malformed API_URL: say so instead of a traceback on every page
    st.error(str(error), title="The dashboard is misconfigured", icon=":material/settings:")
    st.stop()
st.caption(f"Hourly demand in MW, Madrid time · data from the API at {api_url}")
state.ensure_awake()
page.run()
