"""
dashboard.py — Streamlit web UI
Run with: streamlit run dashboard.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import sys, os
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "pipeline"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "signals"))

from ingestor import fetch_ohlcv
from cleaner import clean
from pit_validator import pit_query, scan_violations
from quality import (
    run_quality_report,
    check_no_future_timestamps, check_price_continuity,
    check_volume_positive, check_ohlc_consistency,
    check_no_duplicates, check_no_negative_prices
)
from signal_engine import compute_signals, rolling_momentum, realized_vol

st.set_page_config(
    page_title="PIT Pipeline",
    page_icon="📊",
    layout="wide",
)

st.markdown("""
<style>
.metric-label { font-size: 12px; color: #888; }
.stTabs [data-baseweb="tab"] { font-size: 13px; }
</style>
""", unsafe_allow_html=True)

# Sidebar 

with st.sidebar:
    st.title("⚙️ Pipeline config")
    universe = st.multiselect(
        "Universe",
        ["AAPL","MSFT","GOOGL","AMZN","NVDA","META","TSLA","JPM","GS","WMT","HD","JNJ","XOM"],
        default=["AAPL","MSFT","GOOGL","NVDA","JPM"]
    )
    days = st.slider("History (days)", 30, 365, 120)
    as_of = st.date_input("Point-in-time date", datetime.today() - timedelta(days=1))
    run_btn = st.button("▶ Run pipeline", type="primary", use_container_width=True)
    st.caption("Data source: Yahoo Finance (free)")

# State 

if "price_data" not in st.session_state:
    st.session_state.price_data = {}
if "signals" not in st.session_state:
    st.session_state.signals = None

# Run pipeline

if run_btn and universe:
    price_data = {}
    progress = st.progress(0, text="Starting pipeline...")

    for i, sym in enumerate(universe):
        progress.progress((i) / len(universe), text=f"Processing {sym}...")
        try:
            df = fetch_ohlcv(sym, days=days)
            df = clean(df)
            df = pit_query(df, str(as_of))
            if not df.empty:
                price_data[sym] = df
        except Exception as e:
            st.warning(f"Skipped {sym}: {e}")

    progress.progress(1.0, text="Computing signals...")
    if price_data:
        st.session_state.price_data = price_data
        st.session_state.signals = compute_signals(price_data)
    progress.empty()
    st.success(f"✓ Pipeline complete — {len(price_data)} symbols processed")

# Tabs 

tab1, tab2, tab3, tab4 = st.tabs(["📊 Overview", "📌 PIT Validator", "🛡 Data Quality", "📈 Signals"])

# TAB 1: Overview 

with tab1:
    st.subheader("Pipeline overview")

    if st.session_state.price_data:
        pd_data = st.session_state.price_data
        total_rows = sum(len(df) for df in pd_data.values())

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Symbols", len(pd_data))
        c2.metric("Total rows", f"{total_rows:,}")
        c3.metric("As-of date", str(as_of))
        c4.metric("Avg rows/symbol", f"{total_rows // max(len(pd_data),1):,}")

        # Price chart
        sym_select = st.selectbox("View symbol", list(pd_data.keys()))
        df_view = pd_data[sym_select]

        fig = go.Figure()
        fig.add_trace(go.Candlestick(
            x=df_view.index,
            open=df_view["Open"], high=df_view["High"],
            low=df_view["Low"], close=df_view["Close"],
            name=sym_select,
            increasing_line_color="#1baf7a",
            decreasing_line_color="#e34948",
        ))
        fig.update_layout(
            title=f"{sym_select} — PIT-clean OHLCV (as of {as_of})",
            xaxis_rangeslider_visible=False,
            height=380, margin=dict(l=0,r=0,t=36,b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
        )
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Configure the pipeline in the sidebar and click **▶ Run pipeline**.")

# TAB 2: PIT Validator 

with tab2:
    st.subheader("Point-in-time validator")

    st.info("""
**What is PIT?** When querying data *as of date T*, you should only see data that was 
**actually known on T** — not values that were revised or published later.

Without PIT filtering, backtests use restated earnings and revised prices that weren't 
available on the actual trading date. This is called **look-ahead bias** and makes 
strategy performance appear far better than it really was.
    """)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### ❌ Without PIT (biased)")
        st.markdown("""
| Field | Value |
|---|---|
| Query date | 2024-08-01 |
| EPS used | $1.52 *(restated)* |
| Restated on | 2024-09-15 |
| Result | **Look-ahead leak ⚠** |
        """)

    with col2:
        st.markdown("#### ✅ With PIT (correct)")
        st.markdown("""
| Field | Value |
|---|---|
| Query date | 2024-08-01 |
| EPS used | $1.47 *(original)* |
| Known as of | 2024-07-28 |
| Result | **Clean ✓** |
        """)

    if st.session_state.price_data:
        st.markdown("#### Rows blocked by PIT filter per symbol")
        rows = []
        for sym, df in st.session_state.price_data.items():
            full_df = fetch_ohlcv.__wrapped__(sym, days) if hasattr(fetch_ohlcv, "__wrapped__") else None
            rows.append({
                "Symbol": sym,
                "PIT rows (clean)": len(df),
                "Latest record": df.index[-1].strftime("%Y-%m-%d") if not df.empty else "—",
                "Latest known_on": df["known_on"].max().strftime("%Y-%m-%d") if not df.empty else "—",
            })
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

# TAB 3: Data Quality 

with tab3:
    st.subheader("Data quality checks")

    if st.session_state.price_data:
        sym_q = st.selectbox("Symbol", list(st.session_state.price_data.keys()), key="q_sym")
        df_q = st.session_state.price_data[sym_q]

        checks = [
            check_no_future_timestamps(df_q),
            check_price_continuity(df_q),
            check_volume_positive(df_q),
            check_ohlc_consistency(df_q),
            check_no_duplicates(df_q),
            check_no_negative_prices(df_q),
        ]

        rows = []
        for c in checks:
            rows.append({
                "Check": c.name,
                "Description": c.description,
                "Pass rate": c.pass_rate,
                "Failures": c.failures,
                "Status": "✓ Pass" if c.passed else "✗ Fail",
            })

        df_checks = pd.DataFrame(rows)

        def highlight(row):
            if "✗" in row["Status"]:
                return ["background-color: #fff0f0"] * len(row)
            return [""] * len(row)

        st.dataframe(
            df_checks.style.apply(highlight, axis=1),
            use_container_width=True, hide_index=True
        )

        # Coverage bar
        fig2 = px.bar(
            df_checks, x="Check", y="Pass rate",
            color="Pass rate",
            color_continuous_scale=["#e34948","#eda100","#1baf7a"],
            range_color=[85,100], range_y=[85,100],
            title=f"Pass rates — {sym_q}"
        )
        fig2.update_layout(height=280, margin=dict(l=0,r=0,t=36,b=0),
                           plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)")
        st.plotly_chart(fig2, use_container_width=True)
    else:
        st.info("Run the pipeline first.")

# TAB 4: Signals 

with tab4:
    st.subheader("Research-ready signals")

    if st.session_state.signals is not None:
        sig = st.session_state.signals

        # Top signals table
        display_cols = [c for c in ["mom_1m","mom_3m","mom_6m","vol_21d","pct_52w_high","mom_3m_rank"] if c in sig.columns]
        st.markdown("#### Cross-sectional momentum (PIT clean)")
        fmt = {c: "{:.2%}" for c in display_cols if "mom" in c or "pct" in c}
        fmt.update({c: "{:.2f}" for c in display_cols if "vol" in c or "rank" in c})
        st.dataframe(
            sig[display_cols].sort_values("mom_3m", ascending=False).style.format(fmt),
            use_container_width=True
        )

        # Rolling momentum chart
        st.markdown("#### Rolling 3-month momentum")
        sym_s = st.selectbox("Symbol", list(st.session_state.price_data.keys()), key="s_sym")
        df_s = st.session_state.price_data[sym_s]
        mom_series = rolling_momentum(df_s, months=3).dropna()
        vol_series = realized_vol(df_s, window=21).dropna()

        fig3 = go.Figure()
        fig3.add_trace(go.Scatter(
            x=mom_series.index, y=mom_series.values,
            mode="lines", name="3m momentum",
            line=dict(color="#2a78d6", width=2),
            fill="tozeroy",
            fillcolor="rgba(42,120,214,0.08)"
        ))
        fig3.add_hline(y=0, line_dash="dash", line_color="#888", line_width=1)
        fig3.update_layout(
            height=280, margin=dict(l=0,r=0,t=20,b=0),
            plot_bgcolor="rgba(0,0,0,0)", paper_bgcolor="rgba(0,0,0,0)",
            yaxis_tickformat=".0%"
        )
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Run the pipeline first.")
