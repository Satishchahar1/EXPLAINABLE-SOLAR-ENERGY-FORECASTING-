"""Independent validation fixtures; no source data or fitted PVOD artefacts read."""
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

EXTENSION = Path(__file__).resolve().parents[1]
THESIS = EXTENSION.parents[1]
sys.path.insert(0, str(EXTENSION / "src"))
sys.path.insert(1, str(THESIS / "research"))


@pytest.fixture
def synthetic_observations():
    """Distinctive legal observations make any one-step temporal shift visible."""
    n = 96 * 14
    index = pd.date_range("2018-08-01", periods=n, freq="15min", tz="Asia/Shanghai")
    q = np.arange(n, dtype=float)
    return pd.DataFrame({
        "power": 5 + 2 * np.sin(q / 19) + q / 10000,
        "lmd_totalirrad": 300 + q / 3,
        "lmd_diffuseirrad": 100 + q / 5,
        "lmd_temperature": 10 + q / 100,
        "lmd_pressure": 1000 + q / 1000,
        "lmd_winddirection": q % 360,
        "lmd_windspeed": 3 + q / 500,
    }, index=index)


def native_prefix_sarima(values, candidate, params, cutoff_positions, steps):
    """Public native API reference, re-filtered independently at each cutoff."""
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    outputs = []
    for position in cutoff_positions:
        model = SARIMAX(
            np.asarray(values[:int(position) + 1], dtype=float),
            order=tuple(candidate[0]), seasonal_order=tuple(candidate[1]),
            trend="n", enforce_stationarity=True, enforce_invertibility=True,
            simple_differencing=False,
        )
        result = model.filter(np.asarray(params), cov_type="none")
        outputs.append(float(result.get_forecast(steps).predicted_mean[-1]))
    return np.asarray(outputs)


def explicit_error_metrics(y, predictions):
    """Scalar arithmetic oracle independent of vectorised implementation."""
    errors = [float(p) - float(actual) for actual, p in zip(y, predictions, strict=True)]
    n = len(errors)
    mae = sum(abs(error) for error in errors) / n
    return {
        "n": n,
        "mae_mw": mae,
        "rmse_mw": (sum(error ** 2 for error in errors) / n) ** .5,
        "mbe_mw": sum(errors) / n,
        "nmae_percent_capacity": mae / 20 * 100,
    }
