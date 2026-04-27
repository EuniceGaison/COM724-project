import streamlit as st
import pandas as pd
from PIL import Image

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Intelligent Equity Analytics Platform",
    page_icon="📈",
    layout="wide"
)

# ── Sidebar navigation ──────────────────────────────────────────────────────
st.sidebar.title("📊 IEAP Navigation")
page = st.sidebar.radio(
    "Go to",
    [
        "🏠 Overview",
        "🔗 Clustering",
        "📉 Correlation & EDA",
        "🤖 ML Forecasting",
        "📡 Trading Signals",
        "🔍 SHAP Explainability"
    ]
)

stocks = ['AMZN', 'MSFT', 'ASML', 'NVDA']

# ── Helper ──────────────────────────────────────────────────────────────────
def show_image(path, caption=""):
    try:
        img = Image.open(path)
        st.image(img, caption=caption, width='stretch')
    except FileNotFoundError:
        st.warning(f"Image not found: {path}")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 1 — Overview
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠 Overview":
    st.title("Intelligent Equity Analytics Platform (IEAP)")
    st.markdown("""
    This platform implements a full AI-driven equity analysis pipeline across
    **four NASDAQ-100 stocks** selected via PCA and K-Means clustering.
    """)

    st.subheader("Selected Stocks")
    overview_data = {
        "Ticker": ["AMZN", "MSFT", "ASML", "NVDA"],
        "Company": ["Amazon", "Microsoft", "ASML Holding", "NVIDIA"],
        "Cluster": [0, 1, 2, 3],
        "Sector": ["Consumer Discretionary", "Technology", "Semiconductors", "Semiconductors"]
    }
    st.dataframe(pd.DataFrame(overview_data), width='stretch')

    st.subheader("Pipeline Overview")
    st.markdown("""
    | Task | Description |
    |------|-------------|
    | 1 | Data Acquisition — 30 NASDAQ-100 stocks, 251 trading days |
    | 2 | PCA + K-Means Clustering — 4 clusters, 1 stock selected per cluster |
    | 3 | Correlation Analysis — pairwise price correlations |
    | 4 | Exploratory Data Analysis — price trends, volatility, distributions |
    | 5 | ML Forecasting — Random Forest, XGBoost, LSTM (next-day close price) |
    | 6 | Trading Signals + SHAP — majority vote signals, feature explainability |
    | 7 | Streamlit GUI — this dashboard |
    """)

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 2 — Clustering
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔗 Clustering":
    st.title("PCA + K-Means Clustering")
    st.markdown("""
    30 NASDAQ-100 stocks were reduced to 2 principal components using **PCA**,
    then grouped into **4 clusters** using K-Means. One representative stock
    was selected from each cluster.
    """)
    show_image("task2_clusters.png", "K-Means Clusters (PCA-reduced)")

    st.subheader("Cluster Assignments")
    cluster_data = {
        "Cluster": [0, 1, 2, 3],
        "Representative Stock": ["AMZN", "MSFT", "ASML", "NVDA"],
        "Selection Rationale": [
            "Closest to cluster centroid",
            "Closest to cluster centroid",
            "Closest to cluster centroid",
            "Closest to cluster centroid"
        ]
    }
    st.dataframe(pd.DataFrame(cluster_data), width='stretch')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 3 — Correlation & EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📉 Correlation & EDA":
    st.title("Correlation Analysis & EDA")

    tab1, tab2 = st.tabs(["Correlation Heatmap", "EDA"])

    with tab1:
        st.markdown("""
        Pairwise Pearson correlations between the closing prices of the
        4 selected stocks over the full 251-day period.
        """)
        show_image("task3_correlation_heatmap.png", "Correlation Heatmap")

    with tab2:
        st.markdown("""
        Exploratory analysis of price trends, rolling volatility,
        and return distributions across the 4 stocks.
        """)
        show_image("eda_closing_prices.png", "EDA Summary")

    # Summary stats from CSV if available
    st.subheader("Descriptive Statistics")
    try:
        df = pd.read_csv("nasdaq100_close_prices.csv", index_col="Date", parse_dates=True)
        st.dataframe(df[stocks].describe().round(2), width='stretch')
    except FileNotFoundError:
        st.info("nasdaq100_close_prices.csv not found — skipping stats table.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 4 — ML Forecasting
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🤖 ML Forecasting":
    st.title("ML Forecasting — Predicted vs Actual")
    st.markdown("All three models predict the **next-day closing price** for each stock.")

    ticker = st.selectbox("Select Stock", stocks)
    show_image(f"{ticker}_task5_predictions.png", f"{ticker} — Predicted vs Actual")

    st.subheader("Model Performance Metrics")
    try:
        metrics_df = pd.read_csv("task5_model_metrics.csv")
        filtered = metrics_df[metrics_df["Stock"] == ticker] if "Stock" in metrics_df.columns else metrics_df
        st.dataframe(filtered.reset_index(drop=True), width='stretch')
    except FileNotFoundError:
        st.warning("task5_model_metrics.csv not found.")

    st.subheader("All Stocks — Full Metrics Table")
    try:
        metrics_df = pd.read_csv("task5_model_metrics.csv")
        st.dataframe(metrics_df, width='stretch')
    except FileNotFoundError:
        st.info("Metrics file not available.")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 5 — Trading Signals
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📡 Trading Signals":
    st.title("Trading Signals — Majority Vote Ensemble")
    st.markdown("""
    Buy/Sell signals are generated by **majority vote** across Random Forest,
    XGBoost, and LSTM predictions. A BUY signal is issued when the predicted
    next-day price exceeds the current price.
    """)

    ticker = st.selectbox("Select Stock", stocks)
    show_image(f"{ticker}_task6_signals.png", f"{ticker} — Trading Signals")

    st.subheader("Signal Summary")
    signal_summary = {
        "Stock": ["AMZN", "MSFT", "ASML", "NVDA"],
        "Total Signals": [49, 49, 49, 49],
        "BUY": [26, 47, 24, 21],
        "SELL": [23, 2, 25, 28],
        "Dominant Signal": ["BUY", "BUY", "SELL", "SELL"]
    }
    st.dataframe(pd.DataFrame(signal_summary), width='stretch')

# ══════════════════════════════════════════════════════════════════════════════
# PAGE 6 — SHAP Explainability
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍 SHAP Explainability":
    st.title("SHAP Feature Explainability")
    st.markdown("""
    SHAP (SHapley Additive exPlanations) values show which lag features
    drive each model's predictions. **lag_1** (yesterday's price) is
    typically the dominant feature, indicating momentum-driven behaviour.
    """)

    ticker = st.selectbox("Select Stock", stocks)
    show_image(f"{ticker}_shap.png", f"{ticker} — SHAP Feature Importance")

    st.info(
        "SHAP values are computed on the Random Forest model. "
        "High lag_1 importance suggests models rely primarily on price momentum."
    )