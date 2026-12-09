"""Adversarial temporal checks against explicit timestamps and observations."""
import copy

import numpy as np
import pandas as pd
import pytest

import neural_extension as ne


@pytest.mark.parametrize("horizon", (4, 12, 96))
@pytest.mark.parametrize("group", ("F2", "F3"))
def test_exact_96_history_stops_one_interval_before_origin(synthetic_observations, horizon, group):
    frame = synthetic_observations
    target = frame.index[500]
    samples = ne.make_samples(frame, horizon, group, target, target + ne.STEP)
    expected_index = pd.date_range(target - (horizon + 96) * ne.STEP,
                                   target - (horizon + 1) * ne.STEP, freq=ne.STEP)
    assert len(expected_index) == 96
    assert samples.origin_times[0] == target - horizon * ne.STEP
    assert frame.index[samples.source_positions[0]].equals(expected_index)
    assert samples.sequences.shape == (1, 96, 1 if group == "F2" else 8)
    np.testing.assert_allclose(samples.sequences[0, :, 0], frame.loc[expected_index, "power"], atol=1e-6)
    assert samples.known.shape == (1, 7)
    assert samples.input_valid.tolist() == [True]


@pytest.mark.parametrize("horizon", (4, 12, 96))
@pytest.mark.parametrize("group", ("F2", "F3"))
def test_all_observations_from_origin_onward_cannot_change_issued_inputs(synthetic_observations, horizon, group):
    frame = synthetic_observations
    target = frame.index[550]
    origin = target - horizon * ne.STEP
    changed = frame.copy()
    changed.loc[changed.index >= origin, :] = np.nan
    before = ne.make_samples(frame, horizon, group, target, target + ne.STEP)
    after = ne.make_samples(changed, horizon, group, target, target + ne.STEP)
    np.testing.assert_array_equal(before.sequences, after.sequences)
    np.testing.assert_array_equal(before.known, after.known)
    assert before.input_valid.tolist() == after.input_valid.tolist() == [True]
    assert before.target_valid.tolist() == [True]
    assert after.target_valid.tolist() == [False]
    assert ne.eligible_origins(before).equals(ne.eligible_origins(after))


@pytest.mark.parametrize("damage", ("naive", "utc", "duplicate", "reversed", "gap"))
def test_malformed_time_grids_rejected(synthetic_observations, damage):
    frame = synthetic_observations.iloc[:200].copy()
    if damage == "naive": frame.index = frame.index.tz_localize(None)
    elif damage == "utc": frame.index = frame.index.tz_convert("UTC")
    elif damage == "duplicate": frame.index = frame.index[:100].append(frame.index[99:199])
    elif damage == "reversed": frame = frame.iloc[::-1]
    else: frame = frame.drop(frame.index[30])
    with pytest.raises(ValueError): ne.make_samples(frame, 4, "F2")


def test_weather_cleaning_circular_direction_and_no_nwp(synthetic_observations):
    frame = synthetic_observations.copy()
    frame["nwp_future_perfect"] = np.arange(len(frame)) * 1e9
    frame.loc[frame.index[:4], "lmd_winddirection"] = [0, 90, 360, 361]
    result = ne.clean_observations(frame)
    assert result.columns.tolist() == ["power"] + ne.WEATHER_CHANNELS
    np.testing.assert_allclose(result.iloc[:3].lmd_winddirection_sin, [0, 1, 0], atol=1e-12)
    np.testing.assert_allclose(result.iloc[:3].lmd_winddirection_cos, [1, 0, 1], atol=1e-12)
    assert result.iloc[3][["lmd_winddirection_sin", "lmd_winddirection_cos"]].isna().all()


@pytest.mark.parametrize("column", ("power", "lmd_totalirrad"))
def test_missing_history_is_never_imputed(synthetic_observations, column):
    frame = synthetic_observations.copy()
    target = frame.index[500]
    frame.loc[frame.index[480], column] = np.nan
    samples = ne.make_samples(frame, 4, "F3", target, target + ne.STEP)
    assert not samples.input_valid[0]
    assert np.isnan(samples.sequences).any()
    if column != "power":
        assert ne.make_samples(frame, 4, "F2", target, target + ne.STEP).input_valid[0]


@pytest.mark.parametrize("horizon", (4, 12, 96))
def test_delayed_naive_sources_are_explicit(synthetic_observations, horizon):
    frame = synthetic_observations
    result = ne.baseline_features(frame, horizon)
    target = frame.index[500]
    assert result.loc[target, "persistence"] == frame.loc[target - (horizon + 1) * ne.STEP, "power"]
    seasonal_steps = 192 if horizon == 96 else 96
    assert result.loc[target, "seasonal_naive"] == frame.loc[target - seasonal_steps * ne.STEP, "power"]
    assert result.loc[target, "power_lag_1"] == frame.loc[target - (horizon + 1) * ne.STEP, "power"]
    if horizon == 96: assert result.loc[target, "seasonal_naive"] != result.loc[target, "persistence"]


@pytest.mark.parametrize("month", (9, 10, 11))
@pytest.mark.parametrize("horizon", (4, 12, 96))
def test_fold_cutoffs_hold_optimizer_stop_refit_and_outer_apart(month, horizon):
    outer = pd.Timestamp(year=2018, month=month, day=1, tz="Asia/Shanghai")
    cuts = ne.training_cutoffs(outer, horizon)
    cutoff = outer - pd.Timedelta(minutes=15 * horizon)
    stopping = cutoff - pd.Timedelta(days=7)
    assert cuts["refit_end"] == cuts["stop_end"] == cutoff
    assert cuts["stop_start"] == stopping
    assert cuts["optimization_end"] == stopping - pd.Timedelta(minutes=15 * horizon)
    assert cuts["optimization_end"] - ne.STEP < stopping - horizon * ne.STEP
    assert cuts["refit_end"] - ne.STEP == outer - horizon * ne.STEP - ne.STEP


def test_standardizer_uses_unique_training_source_observations(synthetic_observations):
    samples = ne.make_samples(synthetic_observations, 4, "F3")
    training = samples.take(samples.eligible & (samples.target_times < samples.target_times[500]))
    scaler = ne.Standardizer.fit(training)
    positions = np.unique(training.source_positions)
    clean = ne.clean_observations(synthetic_observations).to_numpy()[positions]
    assert scaler.unique_training_observations == len(positions)
    assert scaler.max_source_time == synthetic_observations.index[positions[-1]].isoformat()
    assert scaler.mean[0] == 0 and scaler.scale[0] == 20
    np.testing.assert_allclose(scaler.mean[1:], clean[:, 1:].mean(axis=0), atol=1e-4)
    np.testing.assert_allclose(scaler.scale[1:], clean[:, 1:].std(axis=0), atol=1e-4)
    # Repeating one sample changes flattened-window weighting but cannot change unique-observation fitting.
    duplicate = training.take(np.r_[np.arange(len(training.y)), np.repeat(0, 40)])
    repeated = ne.Standardizer.fit(duplicate)
    np.testing.assert_array_equal(scaler.mean, repeated.mean)
    np.testing.assert_array_equal(scaler.scale, repeated.scale)
    transformed = ne.Standardizer.from_dict(scaler.to_dict()).transform(training.sequences)
    np.testing.assert_array_equal(transformed, scaler.transform(training.sequences))


def test_future_and_stopping_changes_do_not_change_training_scaler(synthetic_observations):
    frame = synthetic_observations
    boundary = frame.index[600]
    changed = frame.copy()
    changed.loc[changed.index >= boundary, :] = 999999
    one = ne.make_samples(frame, 4, "F3", end=boundary)
    two = ne.make_samples(changed, 4, "F3", end=boundary)
    a = ne.Standardizer.fit(one.take(one.eligible)).to_dict()
    b = ne.Standardizer.fit(two.take(two.eligible)).to_dict()
    assert a == b


def test_exact_prespecified_candidate_grid():
    grid = ne.candidate_grid()
    expected = {(group, width, rate) for group in ("F2", "F3") for width in (32, 64) for rate in (.0003, .001)}
    assert len(grid) == len({item["candidate_id"] for item in grid}) == 8
    assert {(item["feature_set"], item["width"], item["lr"]) for item in grid} == expected


@pytest.mark.parametrize("damage", ("incomplete_fold", "nonfinite", "missing_candidate"))
def test_candidate_selection_requires_complete_finite_evidence(damage):
    records = [{**candidate, "status": "complete", "folds": [{}, {}, {}], "mean_mae": 1.,
                "parameters": 100, "median_epochs": 20} for candidate in ne.candidate_grid()]
    if damage == "incomplete_fold": records[0]["folds"].pop()
    elif damage == "nonfinite": records[0]["mean_mae"] = np.nan
    else: records.pop()
    with pytest.raises(ValueError): ne.choose_candidate(records)


def test_tied_selection_prefers_smaller_then_fewer_epochs_then_name():
    records = [{**candidate, "status": "complete", "folds": [{}, {}, {}], "mean_mae": 1.,
                "parameters": 100 + i, "median_epochs": 20} for i, candidate in enumerate(ne.candidate_grid())]
    records[1]["mean_mae"] = 1. - 5e-7
    assert ne.choose_candidate(records)["candidate_id"] == records[0]["candidate_id"]
