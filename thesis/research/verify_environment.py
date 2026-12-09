"""Verify the isolated scientific runtime using synthetic data only."""
from __future__ import annotations

import importlib.metadata
import json
import os
from datetime import datetime, timezone
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
import pandas as pd
import pvlib
import shap
from catboost import CatBoostRegressor
from lightgbm import LGBMRegressor
from sklearn.ensemble import ExtraTreesRegressor
from sklearn.linear_model import Ridge
from statsmodels.tsa.statespace.sarimax import SARIMAX


def main() -> None:
    output = Path(__file__).resolve().parents[1] / "evidence" / "environment_verification.json"
    rng = np.random.default_rng(20261012)
    x = rng.normal(size=(120, 4))
    y = 4 + 0.8 * x[:, 0] - 0.3 * x[:, 1] + rng.normal(0, 0.1, 120)
    train_x, test_x = x[:96], x[96:]
    train_y = y[:96]
    models = {
        "ExtraTrees": ExtraTreesRegressor(n_estimators=12, max_depth=3, n_jobs=2, random_state=17),
        "LightGBM": LGBMRegressor(n_estimators=12, max_depth=3, num_leaves=7, verbosity=-1, n_jobs=2, random_state=17),
        "CatBoost": CatBoostRegressor(iterations=12, depth=3, thread_count=2, verbose=False, random_seed=17, allow_writing_files=False),
        "Ridge": Ridge(alpha=1.0),
    }
    checks = []
    for name, model in models.items():
        model.fit(train_x, train_y)
        prediction = model.predict(test_x)
        assert prediction.shape == (24,) and np.isfinite(prediction).all(), name
        checks.append({"name": name + " fit and predict", "passed": True})

    # This is an installation check, not the study's daily-seasonal specification.
    result = SARIMAX(train_y, order=(1, 0, 0), trend="c").fit(disp=False, maxiter=100)
    prediction = result.forecast(4)
    assert prediction.shape == (4,) and np.isfinite(prediction).all()
    assert result.mle_retvals.get("converged", False)
    checks.append({"name": "statsmodels fit and forecast", "passed": True})

    tree = models["ExtraTrees"]
    explanation = shap.TreeExplainer(tree)(test_x[:5])
    reconstructed = explanation.base_values + explanation.values.sum(axis=1)
    assert np.allclose(reconstructed, tree.predict(test_x[:5]), atol=1e-7)
    checks.append({"name": "TreeSHAP additive reconstruction", "passed": True})

    # Generic test coordinates, not a claim about Station01 metadata.
    times = pd.date_range("2018-08-01", periods=96, freq="15min", tz="Asia/Shanghai")
    solar = pvlib.solarposition.get_solarposition(times, latitude=35.0, longitude=115.0)
    assert len(solar) == 96 and np.isfinite(solar["elevation"]).all()
    assert times.tz_convert("UTC")[0] == pd.Timestamp("2018-07-31T16:00:00Z")
    checks.append({"name": "pvlib and timezone conversion", "passed": True})

    packages = ["numpy", "pandas", "scipy", "scikit-learn", "statsmodels", "lightgbm", "catboost", "shap", "pvlib", "pytest"]
    report = {
        "verified_at_utc": datetime.now(timezone.utc).isoformat(),
        "data": "synthetic installation checks only; no PVOD targets accessed",
        "not_research_evidence": True,
        "packages": {p: importlib.metadata.version(p) for p in packages},
        "checks": checks,
        "all_passed": all(c["passed"] for c in checks),
        "cpu_threads_used": 2,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
