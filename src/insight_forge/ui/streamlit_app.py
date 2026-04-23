"""insight_forge.ui.streamlit_app - Streamlit UI for the BI assistant.

Run with::

    streamlit run src/insight_forge/ui/streamlit_app.py

Layout
------
- **Sidebar**: data-source selectors, regenerate-charts button, status of
  the Chroma index, and a "clear chat" button.
- **Top strip**: headline KPIs (total sales, top product, etc.).
- **Tabs**: "Chat" and "Charts" so the user can flip between asking
  questions and exploring visualizations.

Why this shape and not e.g. ``st.dataframe``-everywhere?
--------------------------------------------------------
The capstone problem statement asks for an interface that lets users
"interact with the AI assistant **and** access visualizations and
insights." A two-tab layout makes both first-class without crowding the
single page.

Streamlit gotchas to know
-------------------------
- ``st.session_state`` is the only way to keep state across reruns. We
  cache the ``BIAgent`` and the loaded DataFrame here.
- Streamlit reruns the *entire* script top-to-bottom on every interaction.
  Anything expensive must live behind ``@st.cache_data`` /
  ``@st.cache_resource``.
- ``st.write_stream`` consumes a token iterator and renders incrementally;
  use it with the chain's ``.stream(...)`` for a typewriter effect.

Further reading
---------------
- Streamlit chat:
  https://docs.streamlit.io/library/api-reference/chat
- Caching:
  https://docs.streamlit.io/library/advanced-features/caching
- Session state:
  https://docs.streamlit.io/library/api-reference/session-state
- Streamlit + LangChain LCEL streaming:
  https://docs.streamlit.io/develop/api-reference/write-magic/st.write_stream
"""
from __future__ import annotations

from typing import Optional

import streamlit as st

from insight_forge.agents.bi_agent import BIAgent, build_default_agent
from insight_forge.config import get_settings
from insight_forge.data.sales_loader import SCHEMA, date_range, load_sales_data
from insight_forge.logging_setup import configure_logging
from insight_forge.retrieval import sales_metrics as M
from insight_forge.viz import sales_plots as SP
from insight_forge.viz import segmentation as SEG


# ---------------------------------------------------------------------------
# Page config + logging - must be the first Streamlit calls in the script.
# ---------------------------------------------------------------------------
st.set_page_config(page_title="InsightForge", layout="wide", page_icon=None)
configure_logging()


# ---------------------------------------------------------------------------
# Cached resources
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner="Loading sales data...")
def _load_df():
    return load_sales_data()


@st.cache_resource(show_spinner="Wiring up the agent...")
def _build_agent() -> BIAgent:
    # In stats-only mode if the Chroma store hasn't been built yet, so the
    # UI is usable even before `python scripts/ingest_pdfs.py` has been run.
    return build_default_agent(allow_missing_pdfs=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _render_sidebar(df) -> None:
    st.sidebar.header("InsightForge")
    st.sidebar.caption("Capstone BI assistant")

    settings = get_settings()
    if not settings.openai_api_key:
        st.sidebar.error("OPENAI_API_KEY is not set. Add it to .env and restart.")
    else:
        st.sidebar.success("OpenAI key loaded")

    if settings.chroma_dir.exists():
        st.sidebar.success(f"Chroma store: {settings.chroma_dir.name}")
    else:
        st.sidebar.warning(
            "No Chroma store yet. Run `python scripts/ingest_pdfs.py` "
            "to enable PDF RAG."
        )

    start, end = date_range(df)
    st.sidebar.caption(f"Data range: {start.date()} to {end.date()}")
    st.sidebar.caption(f"Rows: {len(df):,}")

    if st.sidebar.button("Clear chat history"):
        st.session_state["messages"] = []
        # Also reset the agent so its memory starts fresh.
        st.cache_resource.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Top strip - headline KPIs
# ---------------------------------------------------------------------------
def _render_kpis(df) -> None:
    # TODO(you): show the headline KPIs as st.metric tiles.
    # Hint:
    #   k = M.headline_kpis(df)
    #   c1, c2, c3, c4 = st.columns(4)
    #   c1.metric("Total sales", f"${k['total_sales']:,.0f}")
    #   c2.metric("Orders", f"{k['n_orders']:,}")
    #   c3.metric("Top product", k["top_product"])
    #   c4.metric("Top region", k["top_region"])
    st.info("KPIs will appear here once you implement headline_kpis + _render_kpis.")


# ---------------------------------------------------------------------------
# Charts tab
# ---------------------------------------------------------------------------
def _render_charts(df) -> None:
    # TODO(you): place each figure inside a column / expander.
    # Hint:
    #   st.subheader("Sales over time")
    #   st.plotly_chart(SP.sales_trend_figure(df), use_container_width=True)
    #
    #   c1, c2 = st.columns(2)
    #   with c1:
    #       st.plotly_chart(SP.product_comparison_figure(df), use_container_width=True)
    #   with c2:
    #       st.plotly_chart(SP.regional_figure(df), use_container_width=True)
    #
    #   st.plotly_chart(SP.product_region_heatmap(df), use_container_width=True)
    #   st.plotly_chart(SEG.age_gender_bar_figure(df), use_container_width=True)
    #   st.plotly_chart(SEG.satisfaction_by_gender_box(df), use_container_width=True)
    st.info("Charts will appear here once you implement the viz figure builders.")


# ---------------------------------------------------------------------------
# Chat tab
# ---------------------------------------------------------------------------
def _render_chat(agent: BIAgent) -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []

    # Replay history on each rerun.
    for msg in st.session_state["messages"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    user_input = st.chat_input("Ask InsightForge a question about the sales data...")
    if not user_input:
        return

    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        # TODO(you): call agent.ask and render the response.
        # Hint (non-streaming, simplest):
        #   answer = agent.ask(user_input)
        #   st.markdown(answer)
        #   st.session_state["messages"].append({"role": "assistant", "content": answer})
        #
        # Bonus (streaming) - swap agent.ask for a chain.stream(...) call
        # and render with st.write_stream(token_iter).
        st.warning("Wire BIAgent.ask -> st.markdown here.")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    df = _load_df()
    _render_sidebar(df)
    _render_kpis(df)

    chat_tab, charts_tab = st.tabs(["Chat", "Charts"])
    with charts_tab:
        _render_charts(df)
    with chat_tab:
        agent = _build_agent()
        _render_chat(agent)


# Streamlit runs the script top-to-bottom; calling main() here is the
# idiomatic shape (vs. an `if __name__ == "__main__"` guard, which Streamlit
# would still execute because it imports the script as `__main__`).
main()
