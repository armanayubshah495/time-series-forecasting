"""Interactive seven-model time-series forecasting dashboard.
Run with: python -m streamlit run app.py
"""
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import forecast as fc

st.set_page_config(page_title="Time-Series Forecasting Lab", page_icon="📈", layout="wide")

# ---------- visual theme ----------
st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2.5rem; max-width: 1500px;}
[data-testid="stMetric"] {background: rgba(120,130,150,.08); padding: 14px 16px; border: 1px solid rgba(120,130,150,.16); border-radius: 12px;}
[data-testid="stMetricLabel"] {font-size: .82rem;}
section[data-testid="stSidebar"] {border-right: 1px solid rgba(120,130,150,.18);}
.small-muted {color: #8b929e; font-size: .88rem;}
</style>
""", unsafe_allow_html=True)

st.title("📈 Time-Series Forecasting Lab")
st.caption("Explore historical patterns, benchmark seven forecasting models, inspect prediction errors and generate future forecasts.")

# ---------- sidebar: data ----------
with st.sidebar:
    st.header("Data source")
    source = st.radio("Choose data", ["Sample dataset", "Upload CSV"], horizontal=False)
    if source == "Sample dataset":
        dataset = st.selectbox("Dataset", ["Monthly airline passengers (synthetic)", "Daily retail sales (synthetic)"])
        series = fc.sample_data(dataset)
    else:
        uploaded = st.file_uploader("Upload CSV", type=["csv"], help="Your CSV needs one date column and one numeric value column.")
        if uploaded is None:
            st.info("Upload a CSV to configure the dashboard.")
            st.stop()
        raw = pd.read_csv(uploaded)
        if len(raw.columns) < 2:
            st.error("The CSV must contain at least two columns.")
            st.stop()
        date_col = st.selectbox("Date column", list(raw.columns))
        value_options = [c for c in raw.columns if c != date_col]
        value_col = st.selectbox("Numeric value column", value_options)
        try:
            series = fc.load_csv(raw, date_col, value_col)
        except Exception as exc:
            st.error(f"Could not read this time series: {exc}")
            st.stop()

    season = fc.season_length(series.index.freqstr)
    st.divider()
    st.header("Forecast settings")
    default_horizon = 12 if season == 12 else 30
    max_horizon = max(3, min(120, len(series) // 3))
    horizon = st.slider("Forecast horizon (steps)", 3, max_horizon, min(default_horizon, max_horizon))
    interval_level = st.select_slider("Uncertainty interval", options=[80, 90, 95], value=95)
    st.divider()
    st.caption("Seven models are attempted. Optional libraries are required for Prophet and LSTM.")

if len(series) < max(16, 4 * max(season, 3)):
    st.error(f"This series is too short for reliable comparison. Provide at least {max(16, 4 * max(season, 3))} observations.")
    st.stop()

# ---------- overview ----------
metric_cols = st.columns(5)
metric_cols[0].metric("Observations", f"{len(series):,}")
metric_cols[1].metric("Frequency", series.index.freqstr or "Inferred")
metric_cols[2].metric("Mean", f"{series.mean():,.2f}")
metric_cols[3].metric("Latest value", f"{series.iloc[-1]:,.2f}")
metric_cols[4].metric("Season length", str(season))

explore_tab, compare_tab, forecast_tab, about_tab = st.tabs(["① Explore", "② Model comparison", "③ Forecast", "④ About"])

# ---------- explore ----------
with explore_tab:
    st.subheader("Historical time series")
    rolling_window = min(max(season, 3), len(series))
    rolling = series.rolling(rolling_window).mean()
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=series.index, y=series, name="Actual", line=dict(color="#4f8fdb", width=2)))
    fig.add_trace(go.Scatter(x=rolling.index, y=rolling, name=f"Rolling mean ({rolling_window})", line=dict(color="#e0a52b", width=2, dash="dot")))
    fig.update_layout(height=470, template="plotly_white", hovermode="x unified", margin=dict(l=20, r=20, t=30, b=20), legend=dict(orientation="h", y=1.08))
    st.plotly_chart(fig, use_container_width=True)
    left, right = st.columns(2)
    with left:
        st.markdown("**Recent observations**")
        st.dataframe(series.tail(12).rename("Value").to_frame(), use_container_width=True)
    with right:
        st.markdown("**Descriptive statistics**")
        st.dataframe(series.describe().rename("Value").to_frame(), use_container_width=True)

# ---------- benchmark all seven models once, cached for this session ----------
@st.cache_data(show_spinner=False)
def run_benchmark(values: pd.Series, steps: int, seasonal_period: int):
    updates = []
    def note(model_name):
        updates.append(model_name)
    return fc.backtest(values, steps, seasonal_period, progress=note)

with compare_tab:
    st.subheader("All models comparison")
    st.write(f"Chronological holdout: the last **{horizon}** observations are reserved for testing; models train on earlier observations.")
    run = st.button("Run / refresh model comparison", type="primary")
    cache_key = (tuple(series.to_numpy().round(8)), str(series.index[0]), str(series.index.freqstr), horizon, season)
    if "benchmark_key" not in st.session_state or st.session_state.benchmark_key != cache_key or run:
        progress = st.progress(0, text="Preparing model benchmark…")
        status = st.empty()
        names = fc.MODEL_NAMES
        def update_progress(name):
            status.write(f"Running {name}…")
            progress.progress(min(0.95, (names.index(name) + 1) / len(names)), text=f"Evaluating {name}")
        table, predictions, failures = fc.backtest(series, horizon, season, progress=update_progress)
        st.session_state.benchmark_key = cache_key
        st.session_state.benchmark_table = table
        st.session_state.benchmark_predictions = predictions
        st.session_state.benchmark_failures = failures
        progress.progress(1.0, text="Benchmark complete")
        status.empty()
    table = st.session_state.benchmark_table
    predictions = st.session_state.benchmark_predictions
    failures = st.session_state.benchmark_failures

    if not table.empty:
        best = table.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric("Best model (by RMSE)", best["Model"])
        c2.metric("Best RMSE", f"{best['RMSE']:,.3f}")
        c3.metric("Models evaluated", f"{len(table)} / 7")
        st.markdown("#### Model performance metrics")
        st.dataframe(table.style.format({"MAE": "{:.3f}", "RMSE": "{:.3f}", "MAPE %": "{:.2f}%"}).highlight_min(subset=["MAE", "RMSE", "MAPE %"], color="#d9f0df"), use_container_width=True, hide_index=True)

        # Four-panel diagnostic dashboard in the style of the reference.
        fig = make_subplots(rows=2, cols=2,
            subplot_titles=("All Models Comparison", "Prediction Errors", "Model Performance Metrics", "Error Distribution"),
            vertical_spacing=0.14, horizontal_spacing=0.10,
            specs=[[{"type": "xy"}, {"type": "xy"}], [{"type": "xy"}, {"type": "xy"}]])
        test = series.iloc[-horizon:]
        fig.add_trace(go.Scatter(x=series.index[:-horizon], y=series.iloc[:-horizon], name="Training Data", line=dict(color="#7777cc", width=1.5)), row=1, col=1)
        fig.add_trace(go.Scatter(x=test.index, y=test, name="Actual", line=dict(color="#222222", width=2.5)), row=1, col=1)
        errors_by_model = {}
        for model_name in predictions.columns:
            pred = predictions[model_name]
            error = test - pred
            errors_by_model[model_name] = error
            fig.add_trace(go.Scatter(x=pred.index, y=pred, name=model_name, mode="lines", line=dict(width=1.8)), row=1, col=1)
            fig.add_trace(go.Scatter(x=error.index, y=error, name=f"{model_name} errors", mode="lines", showlegend=False, line=dict(width=1.6)), row=1, col=2)
        fig.add_hline(y=0, line_dash="dash", line_color="gray", row=1, col=2)
        for metric in ["MAE", "RMSE", "MAPE %"]:
            fig.add_trace(go.Bar(x=table["Model"], y=table[metric], name=metric), row=2, col=1)
        for model_name, err in errors_by_model.items():
            fig.add_trace(go.Histogram(x=err, name=model_name, opacity=0.55, nbinsx=18), row=2, col=2)
        fig.update_layout(height=850, template="plotly_white", barmode="group", hovermode="x unified",
                          legend=dict(orientation="h", y=-0.12), margin=dict(l=35, r=25, t=70, b=100))
        fig.update_xaxes(title_text="Date", row=1, col=1)
        fig.update_xaxes(title_text="Date", row=1, col=2)
        fig.update_xaxes(title_text="Model", tickangle=-25, row=2, col=1)
        fig.update_xaxes(title_text="Prediction error (actual − predicted)", row=2, col=2)
        fig.update_yaxes(title_text="Value", row=1, col=1)
        fig.update_yaxes(title_text="Error", row=1, col=2)
        fig.update_yaxes(title_text="Metric value", row=2, col=1)
        fig.update_yaxes(title_text="Frequency", row=2, col=2)
        st.plotly_chart(fig, use_container_width=True)
        csv = table.to_csv(index=False).encode("utf-8")
        st.download_button("Download model metrics CSV", csv, "model_comparison.csv", "text/csv")
    else:
        st.error("No model completed successfully. Check the optional dependency messages below.")
    if failures:
        with st.expander(f"Models not available / failed ({len(failures)})", expanded=True):
            for name, reason in failures.items():
                st.warning(f"**{name}:** {reason}")

# ---------- future forecast ----------
with forecast_tab:
    st.subheader("Generate future forecast")
    if "benchmark_table" not in st.session_state or st.session_state.get("benchmark_key") != cache_key:
        st.info("Open Model comparison first to run the benchmark and populate the model selector.")
    elif st.session_state.benchmark_table.empty:
        st.warning("No model is currently available for forecasting.")
    else:
        available = st.session_state.benchmark_table["Model"].tolist()
        selected_model = st.selectbox("Forecasting model", available, index=0)
        if st.button("Generate forecast", type="primary"):
            with st.spinner(f"Fitting {selected_model} and generating forecast…"):
                try:
                    output = fc.forecast_with_intervals(series, selected_model, horizon, season, interval_level)
                    st.session_state.latest_forecast = output
                    st.session_state.latest_forecast_model = selected_model
                except Exception as exc:
                    st.error(f"Forecast failed: {exc}")
        if "latest_forecast" in st.session_state and st.session_state.get("latest_forecast_model") == selected_model:
            output = st.session_state.latest_forecast
            chart = go.Figure()
            history = series.tail(max(horizon * 4, 30))
            chart.add_trace(go.Scatter(x=history.index, y=history, name="History", line=dict(color="#4f8fdb", width=2)))
            chart.add_trace(go.Scatter(x=output.index, y=output.upper, name="Upper interval", line=dict(width=0), showlegend=False, hoverinfo="skip"))
            chart.add_trace(go.Scatter(x=output.index, y=output.lower, name=f"{interval_level}% interval", fill="tonexty", fillcolor="rgba(224,165,43,.20)", line=dict(width=0)))
            chart.add_trace(go.Scatter(x=output.index, y=output.forecast, name="Forecast", line=dict(color="#d18b16", width=3)))
            chart.update_layout(height=500, template="plotly_white", hovermode="x unified", legend=dict(orientation="h", y=1.08))
            st.plotly_chart(chart, use_container_width=True)
            st.dataframe(output.style.format("{:.3f}"), use_container_width=True)
            st.download_button("Download forecast CSV", output.round(3).to_csv().encode("utf-8"), "forecast.csv", "text/csv")
            st.caption("Intervals are approximate residual-based ranges, not guaranteed coverage probabilities.")

with about_tab:
    st.subheader("Models included")
    st.markdown("""
    | Model | Approach |
    |---|---|
    | Seasonal Naive | Repeats the last observed seasonal pattern; baseline |
    | Ridge Regression | Linear regression using lag, rolling and calendar features |
    | Random Forest | Ensemble of decision trees trained on lag features |
    | Gradient Boosting | Sequential tree boosting on lag features |
    | ARIMA | Statistical autoregressive integrated moving-average model |
    | Prophet | Additive trend and seasonality forecasting model |
    | LSTM | Recurrent neural network that learns sequence patterns |

    **Metrics:** MAE and RMSE are measured in the original value units. MAPE is a percentage and is undefined for zero-valued actual observations.

    **Evaluation note:** This dashboard uses one chronological holdout window. For production decisions, also use rolling-origin cross-validation and compare against a simple baseline.
    """)
    st.info("Prophet and LSTM are optional dependencies. If unavailable, the other models still run and their installation instructions appear in the model comparison tab.")
