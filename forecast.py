"""Forecasting engine for the Time-Series Forecasting Dashboard.

Models: Seasonal Naive, Ridge, Random Forest, Gradient Boosting, ARIMA,
Prophet and LSTM. Prophet and TensorFlow are optional runtime dependencies;
the dashboard reports a clear availability message if they are not installed.
"""
from __future__ import annotations

import warnings
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEASON = {"H": 24, "D": 7, "W": 52, "M": 12, "MS": 12, "Q": 4, "QS": 4}
Z = {80: 1.2816, 90: 1.6449, 95: 1.96}
MODEL_NAMES = [
    "Seasonal Naive", "Ridge Regression", "Random Forest",
    "Gradient Boosting", "ARIMA", "Prophet", "LSTM",
]


def sample_data(name: str) -> pd.Series:
    rng = np.random.default_rng(42)
    if name == "Monthly airline passengers (synthetic)":
        idx = pd.date_range("2012-01-01", periods=120, freq="MS")
        t = np.arange(120)
        y = (200 + 2.2 * t) * (1 + 0.28 * np.sin(2 * np.pi * (t % 12) / 12 - 1.2))
        y += rng.normal(0, 12, 120)
    else:
        idx = pd.date_range("2022-01-01", periods=730, freq="D")
        t = np.arange(730)
        y = 500 + 0.35 * t + 80 * np.sin(2 * np.pi * t / 365 - 1.5)
        y += 60 * (idx.dayofweek >= 5) + rng.normal(0, 25, 730)
    return pd.Series(y, index=idx, name="value", dtype=float).asfreq(idx.freq)


def load_csv(df: pd.DataFrame, date_col: str, value_col: str) -> pd.Series:
    data = df[[date_col, value_col]].dropna().copy()
    data[date_col] = pd.to_datetime(data[date_col], errors="coerce")
    data[value_col] = pd.to_numeric(data[value_col], errors="coerce")
    data = data.dropna().sort_values(date_col)
    if data.empty:
        raise ValueError("The selected columns contain no valid date/numeric rows.")
    data = data.groupby(date_col, as_index=False)[value_col].mean()
    series = data.set_index(date_col)[value_col].astype(float)
    if len(series) < 4:
        raise ValueError("Please upload at least four valid observations.")
    freq = pd.infer_freq(series.index)
    if freq is None:
        deltas = series.index.to_series().diff().dropna()
        if deltas.empty:
            raise ValueError("Could not infer the date frequency.")
        freq = pd.tseries.frequencies.to_offset(deltas.mode().iloc[0]).freqstr
    series = series.asfreq(freq).interpolate(method="time").ffill().bfill()
    series.name = value_col
    return series


def season_length(freq: str | None) -> int:
    if not freq:
        return 1
    base = str(freq).split("-")[0].lstrip("0123456789")
    return SEASON.get(base, 1)


def _lags(season: int) -> list[int]:
    return sorted({1, 2, 3, season}) if season > 1 else [1, 2, 3]


def _row(hist: np.ndarray, date: pd.Timestamp, t: int, lags: list[int], season: int) -> list[float]:
    row = [float(hist[-k]) for k in lags]
    row.append(float(hist[-season:].mean()) if season > 1 else float(hist[-min(3, len(hist)):].mean()))
    row += [float(t), float(date.month), float(date.dayofweek), float(date.hour)]
    return row


def _design(values: np.ndarray, index: pd.DatetimeIndex, lags: list[int], season: int):
    start = max(lags)
    X = [_row(values[:i], index[i], i, lags, season) for i in range(start, len(values))]
    return np.asarray(X, dtype=float), values[start:]


def _make_sklearn_model(name: str):
    if name == "Ridge Regression":
        return make_pipeline(StandardScaler(), Ridge(alpha=1.0))
    if name == "Random Forest":
        return RandomForestRegressor(n_estimators=180, min_samples_leaf=2, random_state=42, n_jobs=-1)
    if name == "Gradient Boosting":
        return GradientBoostingRegressor(n_estimators=160, max_depth=2, learning_rate=0.04, random_state=42)
    raise ValueError(f"Unknown sklearn model: {name}")


def _future_index(s: pd.Series, steps: int) -> pd.DatetimeIndex:
    freq = s.index.freqstr or pd.infer_freq(s.index)
    if not freq:
        raise ValueError("A regular date frequency is required for forecasting.")
    return pd.date_range(s.index[-1], periods=steps + 1, freq=freq)[1:]


def _predict_sklearn(name: str, s: pd.Series, steps: int, season: int) -> pd.Series:
    lags = _lags(season)
    values = s.to_numpy(dtype=float)
    X, y = _design(values, s.index, lags, season)
    model = _make_sklearn_model(name)
    model.fit(X, y)
    hist = list(values)
    future = _future_index(s, steps)
    for d in future:
        x = np.asarray([_row(np.asarray(hist), d, len(hist), lags, season)])
        hist.append(float(model.predict(x)[0]))
    return pd.Series(hist[-steps:], index=future, name=name)


def _predict_arima(s: pd.Series, steps: int, season: int) -> pd.Series:
    try:
        from statsmodels.tsa.arima.model import ARIMA
    except ImportError as exc:
        raise RuntimeError("ARIMA requires statsmodels. Install it with: pip install statsmodels") from exc
    values = s.astype(float)
    # A compact, stable order-selection strategy suitable for this demo.
    seasonal_order = (1, 0, 1, season) if season > 1 and len(s) >= 3 * season else (0, 0, 0, 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fitted = ARIMA(values, order=(1, 1, 1), seasonal_order=seasonal_order,
                       enforce_stationarity=False, enforce_invertibility=False).fit()
        forecast = np.asarray(fitted.forecast(steps=steps), dtype=float)
    return pd.Series(forecast, index=_future_index(s, steps), name="ARIMA")


def _predict_prophet(s: pd.Series, steps: int) -> pd.Series:
    try:
        from prophet import Prophet
    except ImportError as exc:
        raise RuntimeError("Prophet is not installed. Install it with: pip install prophet") from exc
    frame = pd.DataFrame({"ds": s.index, "y": s.values})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = Prophet(yearly_seasonality="auto", weekly_seasonality="auto", daily_seasonality=False)
        model.fit(frame)
        future = model.make_future_dataframe(periods=steps, freq=s.index.freqstr)
        predicted = model.predict(future).tail(steps)["yhat"].to_numpy()
    return pd.Series(predicted, index=_future_index(s, steps), name="Prophet")


def _predict_lstm(s: pd.Series, steps: int, season: int) -> pd.Series:
    try:
        import tensorflow as tf
        from sklearn.preprocessing import MinMaxScaler
    except ImportError as exc:
        raise RuntimeError("LSTM requires TensorFlow. Use Python 3.11/3.12, then install tensorflow.") from exc
    tf.get_logger().setLevel("ERROR")
    tf.keras.utils.set_random_seed(42)
    values = s.to_numpy(dtype=float).reshape(-1, 1)
    window = max(3, min(max(season, 3), len(values) // 3, 24))
    if len(values) <= window + 3:
        raise RuntimeError("LSTM needs more historical observations for its sequence window.")
    scaler = MinMaxScaler()
    scaled = scaler.fit_transform(values).astype(np.float32)
    X, y = [], []
    for i in range(window, len(scaled)):
        X.append(scaled[i-window:i, 0])
        y.append(scaled[i, 0])
    X = np.asarray(X, dtype=np.float32).reshape(-1, window, 1)
    y = np.asarray(y, dtype=np.float32)
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(window, 1)),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dense(16, activation="relu"),
        tf.keras.layers.Dense(1),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.01), loss="mse")
    model.fit(X, y, epochs=35, batch_size=min(32, len(X)), verbose=0)
    sequence = scaled[-window:, 0].tolist()
    predictions = []
    for _ in range(steps):
        x = np.asarray(sequence[-window:], dtype=np.float32).reshape(1, window, 1)
        pred = float(model.predict(x, verbose=0)[0, 0])
        predictions.append(pred)
        sequence.append(pred)
    inverse = scaler.inverse_transform(np.asarray(predictions).reshape(-1, 1)).ravel()
    return pd.Series(inverse, index=_future_index(s, steps), name="LSTM")


def predict_model(name: str, s: pd.Series, steps: int, season: int) -> pd.Series:
    if steps < 1:
        raise ValueError("Forecast horizon must be at least one step.")
    if name == "Seasonal Naive":
        history = list(s.to_numpy(dtype=float))
        for _ in range(steps):
            history.append(history[-season] if season > 1 and len(history) >= season else history[-1])
        return pd.Series(history[-steps:], index=_future_index(s, steps), name=name)
    if name in {"Ridge Regression", "Random Forest", "Gradient Boosting"}:
        return _predict_sklearn(name, s, steps, season)
    if name == "ARIMA":
        return _predict_arima(s, steps, season)
    if name == "Prophet":
        return _predict_prophet(s, steps)
    if name == "LSTM":
        return _predict_lstm(s, steps, season)
    raise ValueError(f"Unknown model: {name}")


def metrics(y_true: pd.Series, y_pred: pd.Series) -> dict:
    actual = np.asarray(y_true, dtype=float)
    predicted = np.asarray(y_pred, dtype=float)
    errors = actual - predicted
    denominator = np.where(np.abs(actual) < 1e-8, np.nan, np.abs(actual))
    return {
        "MAE": float(np.nanmean(np.abs(errors))),
        "RMSE": float(np.sqrt(np.nanmean(errors ** 2))),
        "MAPE %": float(np.nanmean(np.abs(errors) / denominator) * 100),
    }


def backtest(s: pd.Series, horizon: int, season: int,
             model_names: list[str] | None = None,
             progress: Callable[[str], None] | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """One chronological holdout backtest; returns scores, predictions, failures."""
    if horizon >= len(s) - 3:
        raise ValueError("Forecast horizon leaves too little training history. Reduce the horizon.")
    train, test = s.iloc[:-horizon], s.iloc[-horizon:]
    rows, predictions, failures = [], {}, {}
    for name in model_names or MODEL_NAMES:
        try:
            if progress:
                progress(name)
            pred = predict_model(name, train, horizon, season)
            pred.index = test.index
            predictions[name] = pred
            rows.append({"Model": name, **metrics(test, pred)})
        except Exception as exc:
            failures[name] = str(exc)
    table = pd.DataFrame(rows)
    if not table.empty:
        table = table.sort_values("RMSE", na_position="last").reset_index(drop=True)
    return table, pd.DataFrame(predictions, index=test.index), failures


def forecast_with_intervals(s: pd.Series, name: str, horizon: int, season: int,
                            level: int = 95) -> pd.DataFrame:
    """Forecast with approximate, expanding-horizon residual intervals."""
    forecast = predict_model(name, s, horizon, season)
    # Estimate one-step residual scale on a chronological validation tail.
    cut = max(max(8, int(len(s) * 0.8)), min(len(s) - 2, 10))
    residuals = []
    if cut < len(s):
        history = s.iloc[:cut]
        for i in range(cut, len(s)):
            try:
                one = predict_model(name, history, 1, season).iloc[0]
                residuals.append(float(s.iloc[i] - one))
            except Exception:
                break
            history = s.iloc[:i + 1]
    sigma = float(np.std(residuals, ddof=1)) if len(residuals) > 1 else float(s.diff().dropna().std())
    if not np.isfinite(sigma):
        sigma = 0.0
    z = Z.get(level, Z[95])
    width = z * sigma * np.sqrt(np.arange(1, horizon + 1))
    return pd.DataFrame({"forecast": forecast, "lower": forecast.to_numpy() - width,
                         "upper": forecast.to_numpy() + width})
