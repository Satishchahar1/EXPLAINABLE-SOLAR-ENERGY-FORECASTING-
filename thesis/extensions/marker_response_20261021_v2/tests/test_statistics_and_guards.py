"""Independent arithmetic, paired-resampling and data access guard checks."""
from decimal import Decimal, ROUND_CEILING
from io import BytesIO
import json

import numpy as np
import pandas as pd
import pytest

import neural_extension as ne
from conftest import EXTENSION, THESIS, explicit_error_metrics


def test_point_metrics_match_explicit_scalar_arithmetic():
    y = [0., 1., 10., 20.]
    prediction = [-1., 3., 8., 19.]
    assert ne.point_metrics(y, prediction) == pytest.approx(explicit_error_metrics(y, prediction))


@pytest.mark.parametrize("damage", ("missing_prediction", "infinity", "shape", "empty"))
def test_metrics_never_silently_drop_failed_prediction(damage):
    y = [1., 2.]
    prediction = [1., 3.]
    if damage == "missing_prediction": prediction[1] = np.nan
    elif damage == "infinity": prediction[1] = np.inf
    elif damage == "shape": prediction.pop()
    else: y, prediction = [], []
    with pytest.raises(ValueError): ne.point_metrics(y, prediction)


@pytest.mark.parametrize("n,alpha", ((9, .1), (19, .1), (29, .1), (99, .1), (19, .7), (24, .72)))
def test_conformal_is_exact_order_statistic_without_interpolation(n, alpha):
    values = np.arange(1, n + 1, dtype=float)[::-1]
    rank = int(((Decimal(n) + 1) * (Decimal(1) - Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    assert ne.conformal_radius(values, alpha) == rank


def test_small_calibration_pool_has_no_finite_ninety_percent_radius():
    # Infinite radius is the exact split-conformal answer; an explicit small-pool
    # failure is also scientifically safe, whereas clamping to max would not be.
    try: radius = ne.conformal_radius([1., 2., 3.], .1)
    except ValueError: return
    assert np.isposinf(radius)


@pytest.mark.parametrize("scores", ([], [1., np.nan], [-1., 2.], [1., np.inf]))
def test_invalid_calibration_scores_rejected(scores):
    with pytest.raises(ValueError): ne.conformal_radius(scores)


def test_interval_clipping_preserves_raw_point_and_exact_score():
    raw = np.array([-3., 8., 23.])
    lower, upper = ne.interval_bounds(raw, 2.)
    np.testing.assert_array_equal(raw, [-3., 8., 23.])
    np.testing.assert_array_equal(lower, [0., 6., 18.])
    np.testing.assert_array_equal(upper, [2., 10., 20.])
    result = ne.interval_metrics([0., 5., 20.], lower, upper)
    assert result["picp"] == 2 / 3
    assert result["mpiw_mw"] == 8 / 3
    assert result["interval_score_mw"] == 28 / 3


@pytest.mark.parametrize("prediction", ([1., np.nan], [1., np.inf], [1., -np.inf]))
def test_invalid_interval_centres_fail_before_clipping(prediction):
    with pytest.raises(ValueError): ne.interval_bounds(prediction, 1.)


@pytest.mark.parametrize("alpha", (0., 1., -1., np.nan))
def test_interval_metric_invalid_alpha_rejected(alpha):
    with pytest.raises(ValueError): ne.interval_metrics([1.], [0.], [2.], alpha)


@pytest.mark.parametrize("block_days", (1, 3, 7))
def test_paired_bootstrap_matches_explicit_shared_row_resampling(block_days):
    day_starts = pd.date_range("2019-02-01", periods=20, freq="D", tz="Asia/Shanghai")
    # Unequal row counts expose an erroneous average of daily averages.
    times = pd.DatetimeIndex([day + quarter * ne.STEP for i, day in enumerate(day_starts)
                              for quarter in range(1 + i % 3)])
    n = len(times)
    y = np.linspace(0, 19, n)
    candidate = y + np.sin(np.arange(n))
    comparator = y + np.cos(np.arange(n)) * 2
    report = ne.paired_block_bootstrap(times, y, candidate, comparator, block_days, seed=7)
    starts = np.arange(20 - block_days + 1)
    rng = np.random.default_rng(7)
    selected = rng.choice(starts, size=(2000, int(np.ceil(20 / block_days))), replace=True)
    sampled_days = (selected[:, :, None] + np.arange(block_days)).reshape(2000, -1)[:, :20]
    day_rows = [np.flatnonzero(times.normalize() == day) for day in day_starts]
    mae = []
    rmse = []
    for draw in sampled_days:
        rows = np.concatenate([day_rows[int(day)] for day in draw])
        a = explicit_error_metrics(y[rows], candidate[rows])
        b = explicit_error_metrics(y[rows], comparator[rows])
        mae.append(a["mae_mw"] - b["mae_mw"])
        rmse.append(a["rmse_mw"] - b["rmse_mw"])
    np.testing.assert_allclose(report["mae_ci95_mw"], np.quantile(mae, [.025, .975]), atol=1e-12)
    np.testing.assert_allclose(report["rmse_ci95_mw"], np.quantile(rmse, [.025, .975]), atol=1e-12)
    a = explicit_error_metrics(y, candidate)
    b = explicit_error_metrics(y, comparator)
    assert report["mae_difference_mw"] == pytest.approx(a["mae_mw"] - b["mae_mw"])
    assert report["rmse_difference_mw"] == pytest.approx(a["rmse_mw"] - b["rmse_mw"])


def test_bootstrap_identical_pair_has_exact_zero_interval():
    times = pd.date_range("2019-02-01", periods=96 * 12, freq="15min", tz="Asia/Shanghai")
    y = np.arange(len(times)) % 20
    report = ne.paired_block_bootstrap(times, y, y + 1., y + 1.)
    assert report["mae_ci95_mw"] == [0., 0.]
    assert report["rmse_ci95_mw"] == [0., 0.]


def test_archive_window_gate_skips_outside_numeric_payload_and_nwp():
    columns = ["date_time", "power"] + ne.LMD_COLUMNS + ["nwp_future"]
    header = ",".join(columns)
    rows = [
        "2018-11-30 15:45:00," + ",".join(["DO_NOT_PARSE"] * 8),
        "2018-11-30 16:00:00,4,100,30,15,1000,90,2,DO_NOT_PARSE",
        "2018-11-30 16:15:00,5,110,35,16,1001,180,3,DO_NOT_PARSE",
        "2018-12-01 16:00:00," + ",".join(["DO_NOT_PARSE"] * 8),
    ]
    frame, qc = ne.parse_archive_window(BytesIO((header + "\n" + "\n".join(rows)).encode()),
                                         "2018-12-01", "2018-12-02")
    assert len(frame) == 96 and frame.power.notna().sum() == 2
    assert frame.iloc[0].power == 4. and frame.iloc[1].power == 5.
    assert "nwp_future" not in frame
    assert qc["nwp_numeric_values_parsed"] is False and qc["imputation"] is False


def test_archive_conflicts_become_missing_without_repair():
    header = ",".join(["date_time", "power"] + ne.LMD_COLUMNS)
    a = "2018-11-30 16:00:00,4,100,30,15,1000,90,2"
    b = "2018-11-30 16:00:00,5,100,30,15,1000,90,2"
    payload = (header + "\n" + a + "\n" + a + "\n" + b + "\n").encode()
    frame, qc = ne.parse_archive_window(BytesIO(payload), "2018-12-01", "2018-12-02")
    assert frame.iloc[0].isna().all()
    assert qc["identical_duplicates_collapsed"] == 1
    assert len(qc["conflicting_timestamps"]) == 1


def test_hash_guard_checks_before_development_csv_parse(tmp_path, monkeypatch):
    path = tmp_path / "untrusted.csv"
    path.write_text("UNTRUSTED", encoding="utf-8")
    monkeypatch.setattr(ne.pd, "read_csv", lambda *a, **kw: pytest.fail("Untrusted bytes parsed"))
    with pytest.raises(ValueError, match="source changed"): ne.read_development(path)


def test_later_access_requires_explicit_flag_and_unchanged_freeze(tmp_path):
    protocol = tmp_path / "protocol.json"
    artifact = tmp_path / "model.bin"
    freeze = tmp_path / "freeze.json"
    protocol.write_text('{"protocol":"synthetic"}')
    artifact.write_bytes(b"synthetic artifact")
    value = {"status": "frozen_before_later_outcomes", "protocol_sha256": ne.file_hash(protocol),
             "artifact_hashes": {str(artifact): ne.file_hash(artifact)}}
    freeze.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="allow-later-data"): ne.verify_later_freeze(freeze, protocol)
    assert ne.verify_later_freeze(freeze, protocol, allow_later_data=True) == value
    artifact.write_bytes(b"altered")
    with pytest.raises(ValueError, match="changed"): ne.verify_later_freeze(freeze, protocol, allow_later_data=True)


def test_original_artifacts_match_baseline_preservation_manifest():
    snapshot = json.loads((EXTENSION / "evidence/baseline_preservation.json").read_text(encoding="utf-8-sig"))
    assert len(snapshot["artifact_hashes"]) >= 236
    ne.verify_artifact_hashes(snapshot["artifact_hashes"], root=THESIS)
