"""Actual inference-stage cohort and calibration plumbing on fake issued models."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import neural_extension as ne
import run_extension as re


def fake_inference_runner(tmp_path, synthetic_observations, monkeypatch, missing_prediction=False):
    index = pd.date_range("2018-11-28", "2019-01-01", freq="15min", inclusive="left", tz="Asia/Shanghai")
    raw = np.tile(synthetic_observations.to_numpy(), (3, 1))[:len(index)]
    history = pd.DataFrame(raw, index=index, columns=synthetic_observations.columns)
    missing_target = ne.stamp("2018-12-15 12:00")
    history.loc[missing_target, "power"] = np.nan
    runner = re.Runner.__new__(re.Runner)
    protocol = tmp_path / "protocol.json"
    protocol.write_text("{}")
    freeze = tmp_path / "freeze.json"
    freeze.write_text("{}")
    runner.args = SimpleNamespace(freeze=str(freeze), allow_later_data=True, period="calibration",
                                  archive=str(tmp_path / "synthetic.zip"), horizons=[4], families=["LSTM"])
    runner.protocol_path = protocol
    runner.output = tmp_path
    runner.signature = "synthetic-run"
    runner.run_id = "synthetic-only"
    runner.device = "cpu"
    runner.verify_stage = lambda stage: {}
    final_manifest = tmp_path / "final_manifest.json"
    final_manifest.write_text("{}")
    monkeypatch.setattr(ne, "verify_later_freeze", lambda *args, **kw: {
        "archive_sha256": "synthetic", "artifact_hashes": {str(final_manifest): ne.file_hash(final_manifest)}})
    monkeypatch.setattr(ne, "load_later_history", lambda *args, **kw: (history, {"synthetic": True}))
    monkeypatch.setattr(ne, "configure_runtime", lambda *args, **kw: None)
    monkeypatch.setattr(ne, "resource_snapshot", lambda: {"rss_mb": 1, "cpu_threads": 1, "pid": 0})
    monkeypatch.setattr(ne, "_torch", lambda: SimpleNamespace(load=lambda *args, **kw: {}))
    class FakeModel:
        def to(self, device): return self
        def load_state_dict(self, values): pass
    monkeypatch.setattr(ne, "make_model", lambda *args: FakeModel())
    def baseline(history, horizon, begin, end):
        selected = history.loc[(history.index >= begin) & (history.index < end)]
        result = pd.DataFrame({"y": selected.power, "daylight": True, "realised_ramp_mw": .2,
                               "baseline_inputs_valid": True}, index=selected.index)
        result.loc[result.index[10], "baseline_inputs_valid"] = False
        for name in ["persistence", "seasonal_naive", "SARIMA"] + list(ne.FAMILIES) + ["Ridge"]:
            result[name] = result[name + "_raw"] = 5.
        return result, [{"synthetic": True}]
    monkeypatch.setattr(ne, "frozen_baseline_predict", baseline)
    def predict(model, samples, scaler, device):
        values = np.full(len(samples.y), np.nan)
        values[samples.input_valid] = 6.
        if missing_prediction: values[20] = np.nan
        return values
    monkeypatch.setattr(ne, "predict_model", predict)
    folder = tmp_path / "final"
    folder.mkdir()
    for seed in ne.SEEDS:
        stem = f"LSTM_h4_seed{seed}"
        model = folder / (stem + ".pt")
        model.write_bytes(b"synthetic model")
        ne.atomic_json(folder / (stem + ".json"), {
            "run_signature": runner.signature, "model_sha256": ne.file_hash(model),
            "fit_label_max_time": "2018-11-29T00:00:00+08:00", "config": ne.candidate_grid()[0],
            "scaler": {"mean": [0.], "scale": [20.], "unique_training_observations": 100,
                       "max_source_time": "2018-11-28T00:00:00+08:00"},
        })
    return runner, missing_target


def test_december_common_pool_has_horizon_purge_identical_counts_and_no_target_issuance_leak(tmp_path, synthetic_observations, monkeypatch):
    runner, missing_target = fake_inference_runner(tmp_path, synthetic_observations, monkeypatch)
    runner.infer()
    table = pd.read_csv(tmp_path / "calibration/h4_predictions.csv", float_precision="round_trip")
    table.index = pd.DatetimeIndex(pd.to_datetime(table.target_time, utc=True)).tz_convert(ne.ZONE)
    assert bool(table.loc[missing_target, "issued_common"])
    assert not bool(table.loc[missing_target, "score_common"])
    assert np.isfinite(table.loc[missing_target, "LSTM"])
    quantiles = ne.read_json(tmp_path / "calibration/quantiles.json")
    assert len(quantiles) == 10
    assert len({record["n"] for record in quantiles}) == 1
    cutoff = ne.stamp("2019-01-01") - 4 * ne.STEP
    pool = table.loc[table.score_common & (table.index < cutoff)]
    assert all(ne.stamp(record["maximum_label"]) < cutoff for record in quantiles)
    assert all(record["n"] == len(pool) and record["rank"] == ne.conformal_rank(len(pool)) for record in quantiles)
    for record in quantiles:
        errors = sorted(abs(pool.y - pool[record["model"]]).to_list())
        assert record["radius_mw"] == errors[record["rank"] - 1]
    assert (tmp_path / "calibration/access_started.json").exists()
    assert ne.read_json(tmp_path / "calibration_manifest.json")["models_refitted"] == 0


def test_missing_declared_common_prediction_fails_without_publishing_calibration(tmp_path, synthetic_observations, monkeypatch):
    runner, _ = fake_inference_runner(tmp_path, synthetic_observations, monkeypatch, missing_prediction=True)
    with pytest.raises(ValueError, match="Prediction failures"):
        runner.infer()
    assert (tmp_path / "calibration/access_started.json").exists()
    assert not (tmp_path / "calibration_manifest.json").exists()
