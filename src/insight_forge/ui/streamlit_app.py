"""Streamlit UI for the BI assistant.

Run with::

    streamlit run src/insight_forge/ui/streamlit_app.py

Layout
------
- **Sidebar**: data summary + Chroma index status + clear-chat button.
- **Top strip**: headline KPI tiles (total sales, orders, top product,
  top region).
- **Tabs**: ``Chat`` (chat with the assistant) and ``Charts`` (sales
  visualizations).
"""
from __future__ import annotations

import streamlit as st

from insight_forge.agents.bi_agent import BIAgent, build_default_agent
from insight_forge.config import get_settings, resolved_openai_api_key
from insight_forge.data.sales_loader import date_range, load_sales_data
from insight_forge.logging_setup import configure_logging
from insight_forge.retrieval import sales_metrics as M
from insight_forge.viz import sales_plots as SP
from insight_forge.viz import segmentation as SEG


# Page config + logging must run before any other Streamlit calls.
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
    # Stats-only mode if the Chroma store hasn't been built yet, so the UI
    # is usable even before `python scripts/ingest_pdfs.py` has been run.
    return build_default_agent(allow_missing_pdfs=True)


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def _render_sidebar(df) -> None:
    st.sidebar.header("InsightForge")
    st.sidebar.caption("AI-powered Business Intelligence assistant")

    settings = get_settings()
    if not resolved_openai_api_key():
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
        # Reset the agent so its memory starts fresh.
        st.cache_resource.clear()
        st.rerun()


# ---------------------------------------------------------------------------
# Top strip - headline KPIs
# ---------------------------------------------------------------------------
def _render_kpis(df) -> None:
    k = M.headline_kpis(df)
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Total sales", f"${k['total_sales']:,.0f}")
    c2.metric("Orders", f"{k['n_orders']:,}")
    c3.metric("Avg order", f"${k['avg_order_value']:,.2f}")
    c4.metric("Top product", str(k["top_product"]))
    c5.metric("Top region", str(k["top_region"]))


# ---------------------------------------------------------------------------
# Charts tab
# ---------------------------------------------------------------------------
def _render_charts(df) -> None:
    st.subheader("Sales over time")
    st.plotly_chart(SP.sales_trend_figure(df), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(SP.product_comparison_figure(df), use_container_width=True)
    with c2:
        st.plotly_chart(SP.regional_figure(df), use_container_width=True)

    st.subheader("Product x region")
    st.plotly_chart(SP.product_region_heatmap(df), use_container_width=True)

    st.subheader("Customer demographics")
    c3, c4 = st.columns(2)
    with c3:
        st.plotly_chart(SEG.age_gender_bar_figure(df), use_container_width=True)
    with c4:
        st.plotly_chart(SEG.satisfaction_by_gender_box(df), use_container_width=True)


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

    user_input = st.chat_input(
        "Ask InsightForge a question about the sales data..."
    )
    if not user_input:
        return

    st.session_state["messages"].append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            answer = agent.ask(user_input)
        st.markdown(answer)
        st.session_state["messages"].append(
            {"role": "assistant", "content": answer}
        )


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


# Streamlit imports the script as ``__main__`` and runs it top-to-bottom.
main()
