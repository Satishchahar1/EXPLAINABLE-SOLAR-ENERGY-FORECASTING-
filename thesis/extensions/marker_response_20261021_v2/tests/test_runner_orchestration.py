"""Exercise actual orchestration with a recording fake fitter; no optimization."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import neural_extension as ne
import run_extension as re
from conftest import EXTENSION


@pytest.fixture
def synthetic_development(synthetic_observations):
    index = pd.date_range("2018-08-01", "2018-12-01", freq="15min", inclusive="left", tz="Asia/Shanghai")
    values = np.tile(synthetic_observations.to_numpy(), (10, 1))[:len(index)]
    return pd.DataFrame(values, index=index, columns=synthetic_observations.columns)


def recording_runner(tmp_path, frame, monkeypatch, candidates=None):
    runner = re.Runner.__new__(re.Runner)
    runner.args = SimpleNamespace(families=["LSTM"], horizons=[4], candidates=candidates, max_evaluations=0)
    runner.output = tmp_path
    runner.signature = "synthetic-run"
    runner.run_id = "synthetic-only"
    runner.device = "cpu"
    runner.development = lambda: frame
    calls = []
    predictions = []
    def fit(train, config, family, seed, device, stopping=None, fixed_epochs=None, **kwargs):
        calls.append({"train": train, "stopping": stopping, "fixed_epochs": fixed_epochs, "config": config})
        selected = {8: 31, 9: 21, 10: 41}[stopping.target_times[0].month] if stopping is not None else fixed_epochs
        return object(), object(), {"best_epoch": selected, "parameters": 100, "fit_rows": len(train.y)}
    def predict(model, samples, scaler, device):
        predictions.append(samples)
        return samples.y.astype(float)
    monkeypatch.setattr(ne, "fit_model", fit)
    monkeypatch.setattr(ne, "predict_model", predict)
    return runner, calls, predictions


def test_actual_tuning_masks_preserve_three_temporal_partitions_and_median_epoch(tmp_path, synthetic_development, monkeypatch):
    runner, calls, predictions = recording_runner(tmp_path, synthetic_development, monkeypatch)
    runner.tune()
    assert len(calls) == 48 and len(predictions) == 24
    for optimization, refit in zip(calls[::2], calls[1::2], strict=True):
        train = optimization["train"]
        stop = optimization["stopping"]
        outer_start = ne.stamp("2018-" + str(stop.target_times[-1].month + 1).zfill(2) + "-01")
        cutoff = outer_start - 4 * ne.STEP
        assert stop.target_times.min() == cutoff - pd.Timedelta(days=7)
        assert stop.target_times.max() < cutoff
        assert train.target_times.max() < stop.origin_times.min()
        assert refit["train"].target_times.max() < cutoff
        assert refit["fixed_epochs"] == {8: 31, 9: 21, 10: 41}[stop.target_times[0].month]
    november = [samples for samples in predictions if samples.target_times[0].month == 11]
    assert len(november) == 8
    assert all(samples.target_times.max() < ne.stamp("2018-12-01") - 4 * ne.STEP for samples in november)
    selected = ne.read_json(tmp_path / "selection_LSTM_h4.json")
    assert selected["final_epochs"] == 31
    assert selected["winner_metrics_optimistically_selected"] is True
    assert ne.read_json(tmp_path / "tuning_manifest.json")["status"] == "complete"


def test_tuning_feature_candidates_are_scored_on_one_common_cohort(tmp_path, synthetic_development, monkeypatch):
    frame = synthetic_development.copy()
    frame.loc[ne.stamp("2018-09-10 12:00"), "lmd_temperature"] = np.nan
    configs = ne.candidate_grid()
    ids = [configs[0]["candidate_id"], configs[4]["candidate_id"]]
    runner, _, predictions = recording_runner(tmp_path, frame, monkeypatch, ids)
    runner.tune()
    assert len(predictions) == 6
    for first, second in zip(predictions[:3], predictions[3:], strict=True):
        assert first.target_times.equals(second.target_times)


def test_missing_outer_prediction_fails_instead_of_changing_cohort(tmp_path, synthetic_development, monkeypatch):
    runner, _, _ = recording_runner(tmp_path, synthetic_development, monkeypatch, [ne.candidate_grid()[0]["candidate_id"]])
    def broken(model, samples, scaler, device):
        values = samples.y.astype(float)
        values[0] = np.nan
        return values
    monkeypatch.setattr(ne, "predict_model", broken)
    with pytest.raises(ValueError, match="finite|prediction"):
        runner.tune()
    assert not (tmp_path / "tuning_manifest.json").exists()


def test_run_identity_rejects_protocol_changed_resume_before_development_read(tmp_path, monkeypatch):
    protocol = tmp_path / "protocol.json"
    value = ne.read_json(EXTENSION / "protocol.json")
    value["device"] = "cpu"
    ne.atomic_json(protocol, value)
    args = SimpleNamespace(protocol=str(protocol), output=str(tmp_path / "run"), device="cpu")
    monkeypatch.setattr(re, "environment", lambda device: {"device": device, "synthetic": True})
    one = re.Runner(args)
    assert re.Runner(args).signature == one.signature
    value["run_id"] = "synthetic changed identity"
    ne.atomic_json(protocol, value)
    with pytest.raises(ValueError, match="changed"):
        re.Runner(args)
