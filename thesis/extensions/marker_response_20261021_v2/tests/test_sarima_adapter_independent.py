"""Check delayed baseline adapter against native per-prefix SARIMAX calls."""
import json
from pathlib import Path

import joblib
import numpy as np
import pytest

import neural_extension as ne
from conftest import native_prefix_sarima


@pytest.fixture
def fake_saved_baselines(tmp_path, monkeypatch):
    """Synthetic files let the real adapter run without opening PVOD models."""
    class FakeTree:
        def predict(self, features, **kwargs):
            return features["power_lag_1"].to_numpy() * .9
    class FakeRidge:
        def predict(self, features):
            return features.to_numpy().mean(axis=1)
    model_dir = tmp_path / "evidence/development_models/models"
    model_dir.mkdir(parents=True)
    stack_dir = tmp_path / "evidence/development_stacking"
    stack_dir.mkdir(parents=True)
    sarima_dir = tmp_path / "evidence/sarima"
    sarima_dir.mkdir(parents=True)
    candidate = [[1, 0, 0], [0, 0, 0, 0]]
    features = ne.F1_COLUMNS + [f"power_lag_{k}" for k in ne.POWER_LAGS] + [
        f"power_roll_{stat}_{window}" for window in ne.POWER_WINDOWS for stat in ("mean", "std")]
    coefficients = []
    for horizon in ne.HORIZONS:
        for family in ne.FAMILIES:
            path = model_dir / f"{family}_h{horizon}_final.joblib"
            path.write_bytes(b"synthetic tree")
            path.with_suffix(".json").write_text(json.dumps({
                "model_sha256": ne.file_hash(path), "fit_label_max_time": "2018-07-31T00:00:00+08:00",
                "group": "F2", "features": features,
            }))
        (stack_dir / f"Ridge_h{horizon}_final.joblib").write_bytes(b"synthetic ridge")
        coefficients.append({"horizon_steps": horizon, "fold": "final_pre_December",
                             "fit_label_max_time": "2018-07-31T00:00:00+08:00",
                             "raw_mw_coefficients": [1 / 3] * 3, "raw_mw_intercept": 0.})
        (sarima_dir / f"final_selection_h{horizon}.json").write_text(json.dumps({
            "selection_label_max_time": "2018-07-31T00:00:00+08:00",
            "fitted": {"max_training_label": "2018-07-31T00:00:00+08:00", "cache_key": "synthetic",
                       "signature": {"candidate": candidate}, "params": [.4, 1.]},
        }))
    (stack_dir / "coefficients.json").write_text(json.dumps(coefficients))
    monkeypatch.setattr(ne, "THESIS", tmp_path)
    monkeypatch.setattr(joblib, "load", lambda path: FakeRidge() if Path(path).name.startswith("Ridge") else FakeTree())
    return candidate


@pytest.mark.parametrize("horizon", (4, 12, 96))
def test_real_delayed_adapter_matches_public_native_prefix_forecast(synthetic_observations, fake_saved_baselines, horizon):
    frame = synthetic_observations.copy()
    frame.iloc[230, frame.columns.get_loc("power")] = np.nan
    target = frame.index[500]
    stop = frame.index[503]
    result, provenance = ne.frozen_baseline_predict(frame, horizon, target, stop)
    positions = frame.index.get_indexer(result.index - horizon * ne.STEP - ne.STEP)
    expected = native_prefix_sarima(frame.power.to_numpy(), fake_saved_baselines, [.4, 1.], positions, horizon + 1)
    np.testing.assert_allclose(result.SARIMA_raw, expected, atol=1e-10, rtol=1e-10)
    meta = next(item for item in provenance if item["model"] == "SARIMA")
    assert meta["latest_observation"] == "origin-15min" and meta["forecast_steps"] == horizon + 1
    changed = frame.copy()
    changed.loc[changed.index >= target - horizon * ne.STEP, :] = np.nan
    perturbed, _ = ne.frozen_baseline_predict(changed, horizon, target, target + ne.STEP)
    assert perturbed.SARIMA_raw.iloc[0] == pytest.approx(result.SARIMA_raw.iloc[0], abs=1e-12)


def test_adapter_refuses_future_sarima_selection_labels(synthetic_observations, fake_saved_baselines):
    target = synthetic_observations.index[500]
    path = ne.THESIS / "evidence/sarima/final_selection_h4.json"
    record = json.loads(path.read_text())
    record["selection_label_max_time"] = target.isoformat()
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="selection|leak"):
        ne.frozen_baseline_predict(synthetic_observations, 4, target, target + ne.STEP)
