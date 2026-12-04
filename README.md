# Time-Series Forecasting Lab

An interactive Streamlit dashboard for exploring historical time-series data, benchmarking seven forecasting models, inspecting residual diagnostics and generating future forecasts.

## Models

- Seasonal Naive
- Ridge Regression
- Random Forest
- Gradient Boosting
- ARIMA (statsmodels)
- Prophet
- LSTM (TensorFlow; Python 3.11/3.12 recommended on Windows)

Prophet and TensorFlow are optional at runtime. If an optional package is unavailable, the dashboard reports the reason and continues with models that can run.

## Features

- Built-in synthetic monthly airline-passenger and daily retail-sales datasets
- CSV upload with date and numeric value column selection
- Automatic date-frequency inference and interpolation of missing periods
- Chronological holdout comparison using MAE, RMSE and MAPE
- Four-panel model diagnostic dashboard: predictions, residuals, metric comparison and error distributions
- Future forecast with approximate residual-based uncertainty intervals
- CSV downloads for metrics and forecast results

## Setup (Windows PowerShell)

Python 3.11 or 3.12 is recommended, particularly for TensorFlow/LSTM compatibility.

```powershell
py -3.12 -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open the local URL printed by Streamlit, usually `http://localhost:8501`.

If PowerShell blocks activation, run the activation script from Command Prompt instead:

```cmd
venv\Scripts\activate.bat
```

## Notes

- Sample datasets are synthetic and intended for demonstration, not business decisions.
- The comparison uses one chronological holdout split; rolling-origin cross-validation is recommended for rigorous evaluation.
- Forecast intervals are approximate and should not be interpreted as guaranteed coverage.
- LSTM training is slower than the other models. TensorFlow is only included for Python versions below 3.13 in the requirements file.
