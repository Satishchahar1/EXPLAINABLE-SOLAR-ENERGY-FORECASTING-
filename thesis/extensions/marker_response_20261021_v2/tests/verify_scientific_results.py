"""Independent, read-only result verification; no fitting or model inference.

Run a requested stage only after its parent-produced complete manifest exists.
This checker reads saved predictions and recalculates arithmetic independently.
It never calls the experiment's metric, quantile, sampling, or inference code.
"""
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np
import pandas as pd

EXTENSION = Path(__file__).resolve().parents[1]
THESIS = EXTENSION.parents[1]
ZONE = "Asia/Shanghai"
STEP = pd.Timedelta(minutes=15)
HORIZONS = (4, 12, 96)
FAMILIES = ("LSTM", "TSMixer")
SEEDS = (1229674, 1229675, 1229676)
BASELINES = ("persistence", "seasonal_naive", "SARIMA", "ExtraTrees", "LightGBM", "CatBoost", "Ridge")


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def digest(path):
    h = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4 * 1024 * 1024), b""): h.update(chunk)
    return h.hexdigest()


def stamp(value):
    value = pd.Timestamp(value)
    assert value.tz is not None, f"Naive timestamp: {value}"
    return value.tz_convert(ZONE)


def close(actual, expected, message="Numeric discrepancy"):
    assert math.isclose(float(actual), float(expected), rel_tol=1e-10, abs_tol=1e-10), (message, actual, expected)


def point(y, predicted):
    y, predicted = np.asarray(y, float), np.asarray(predicted, float)
    assert y.shape == predicted.shape and y.size and np.isfinite(y).all() and np.isfinite(predicted).all()
    errors = predicted - y
    mae = sum(abs(float(error)) for error in errors) / len(errors)
    return {"n": len(errors), "mae_mw": mae,
            "rmse_mw": math.sqrt(sum(float(error) ** 2 for error in errors) / len(errors)),
            "mbe_mw": sum(float(error) for error in errors) / len(errors), "nmae_percent_capacity": mae * 5}


def intervals(y, lower, upper):
    y, lower, upper = np.asarray(y, float), np.asarray(lower, float), np.asarray(upper, float)
    assert y.shape == lower.shape == upper.shape and len(y) and np.isfinite([y, lower, upper]).all()
    assert (lower <= upper).all() and (lower >= 0).all() and (upper <= 20).all()
    coverage = sum(float(lo <= actual <= hi) for actual, lo, hi in zip(y, lower, upper, strict=True)) / len(y)
    width = sum(float(hi - lo) for lo, hi in zip(lower, upper, strict=True)) / len(y)
    score = sum(float(hi - lo) + 20 * max(float(lo - actual), 0) + 20 * max(float(actual - hi), 0)
                for actual, lo, hi in zip(y, lower, upper, strict=True)) / len(y)
    return {"n": len(y), "picp": coverage, "coverage_gap": coverage - .9, "mpiw_mw": width, "interval_score_mw": score}


class Checker:
    def __init__(self, run):
        self.run = run
        self.manifest = read(run / "run_manifest.json")
        self.signature = self.manifest["signature"]
        self.coverage = {}
        self.checked_files = {}
        self.training_sources = {}

    def expected_final_scaler(self, horizon, group):
        if horizon not in self.training_sources:
            path = THESIS / "data/development/station01_aug_nov2018_grid.csv"
            columns = ["power", "lmd_totalirrad", "lmd_diffuseirrad", "lmd_temperature", "lmd_pressure", "lmd_winddirection", "lmd_windspeed"]
            raw = pd.read_csv(path, usecols=["date_time_local"] + columns, float_precision="round_trip")
            times = pd.DatetimeIndex(pd.to_datetime(raw.pop("date_time_local"), utc=True)).tz_convert(ZONE)
            assert times.equals(pd.date_range("2018-08-01", "2018-12-01", freq="15min", inclusive="left", tz=ZONE))
            numeric = raw[columns].to_numpy(dtype=float)
            numeric[~np.isfinite(numeric)] = np.nan
            power = numeric[:, 0].copy()
            power[(power < 0) | (power > 20)] = np.nan
            for column in (1, 2, 6): numeric[numeric[:, column] < 0, column] = np.nan
            numeric[numeric[:, 4] <= 0, 4] = np.nan
            direction = numeric[:, 5].copy()
            direction[(direction < 0) | (direction > 360)] = np.nan
            values = np.column_stack((power, numeric[:, 1:5], numeric[:, 6], np.sin(np.deg2rad(direction)), np.cos(np.deg2rad(direction))))
            positions = np.arange(len(times))
            begin, end = positions - horizon - 96, positions - horizon - 1
            invalid = (~np.isfinite(values).all(axis=1)).astype(int)
            cumulative = np.r_[0, invalid.cumsum()]
            bad = cumulative[np.maximum(end + 1, 0)] - cumulative[np.maximum(begin, 0)]
            labels = (begin >= 0) & (bad == 0) & np.isfinite(power) & (positions < len(times) - horizon)
            coverage = np.zeros(len(times) + 1, dtype=int)
            np.add.at(coverage, begin[labels], 1)
            np.add.at(coverage, end[labels] + 1, -1)
            sources = np.flatnonzero(coverage[:-1].cumsum() > 0)
            self.training_sources[horizon] = {"values": values[sources].astype(np.float32).astype(np.float64),
                "unique_count": len(sources), "max_source": times[sources[-1]],
                "fit_rows": int(labels.sum()), "max_label": times[np.flatnonzero(labels)[-1]]}
        data = self.training_sources[horizon]
        values = data["values"] if group == "F3" else data["values"][:, :1]
        mean, scale = np.zeros(values.shape[1]), np.ones(values.shape[1])
        scale[0] = 20
        if group == "F3":
            mean[1:] = values[:, 1:].mean(axis=0)
            scale[1:] = values[:, 1:].std(axis=0)
            scale[scale == 0] = 1
        return data, mean, scale

    def hash_file(self, path, expected):
        actual = digest(path)
        assert actual == expected, f"Hash differs: {path}"
        self.checked_files[str(Path(path).resolve())] = actual

    def stage(self, stage):
        manifest_path = self.run / (stage + "_manifest.json")
        value = read(manifest_path)
        self.checked_files[str(manifest_path.resolve())] = digest(manifest_path)
        assert value["status"] == "complete" and value["run_signature"] == self.signature
        assert value["artifact_hashes"]
        for path, expected in value["artifact_hashes"].items():
            self.hash_file(Path(path) if Path(path).is_absolute() else THESIS / path, expected)
        if "freeze_path" in value:
            self.hash_file(value["freeze_path"], value["freeze_sha256"])
            frozen = read(value["freeze_path"])
            assert frozen["status"] == "frozen_before_later_outcomes" and frozen["run_signature"] == self.signature
            for path, expected in frozen["artifact_hashes"].items():
                self.hash_file(Path(path) if Path(path).is_absolute() else THESIS / path, expected)
        return value

    def base(self):
        self.checked_files[str(Path(__file__).resolve())] = digest(Path(__file__))
        self.checked_files[str((self.run / "run_manifest.json").resolve())] = digest(self.run / "run_manifest.json")
        preservation_copy = EXTENSION / "evidence/baseline_preservation.json"
        self.checked_files[str(preservation_copy)] = digest(preservation_copy)
        migration = read(EXTENSION / "evidence/migration/migration_provenance.json")
        assert migration["historical_receipts_do_not_validate_v2"] is True
        for path in sorted((EXTENSION / "evidence/migration").iterdir()):
            if path.is_file(): self.checked_files[str(path)] = digest(path)
        for relative, expected in migration["v1_reference_hashes"].items(): self.hash_file(EXTENSION / relative, expected)
        for name in ("independent_preflight_receipt.json", "independent_cuda_resume_validation.json", "independent_v2_repair_provenance.json"):
            path = EXTENSION / "evidence" / name
            assert read(path)["status"] == "PASS"
            self.checked_files[str(path)] = digest(path)
        cuda = read(EXTENSION / "evidence/independent_cuda_resume_validation.json")
        assert cuda["source_sha256"] == digest(EXTENSION / "src/neural_extension.py")
        assert {case["family"] for case in cuda["cases"]} == set(FAMILIES)
        assert all(case["resumed_vs_uninterrupted_max_abs_error_mw"] == case["reload_max_abs_error_mw"] == 0 for case in cuda["cases"])
        comparison_path = EXTENSION / "evidence/independent_v1_v2_tuning_comparison.json"
        if getattr(self, "target_stage", "tuning") != "tuning" or comparison_path.exists():
            comparison = read(comparison_path)
            assert comparison["status"] == "PASS" and comparison["v2_run_signature"] == self.signature
            assert comparison["fold_prediction_arrays_compared"] == 144 and comparison["all_predictions_bit_exact"] is True
            for path, expected in comparison["artifact_hashes"].items(): self.hash_file(path, expected)
            self.checked_files[str(comparison_path)] = digest(comparison_path)
        utility = EXTENSION / "documents/freeze_completed_training.py"
        utility_review = EXTENSION / "evidence/independent_freeze_utility_validation.json"
        reviewed = read(utility_review)
        assert reviewed["status"] == "PASS" and reviewed["utility_sha256"] == digest(utility)
        self.checked_files[str(utility)] = digest(utility)
        self.checked_files[str(utility_review)] = digest(utility_review)
        obj = {key: self.manifest[key] for key in ("sources", "device", "environment")}
        assert sha256(json.dumps(obj, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest() == self.signature
        assert self.manifest["comparison_status"] == "SUPPLEMENTARY"
        assert self.manifest["prior_February_May_exposure"] == "UNKNOWN"
        assert self.manifest["unseen_test_claim_permitted"] is False
        for path, expected in self.manifest["sources"].items(): self.hash_file(path, expected)
        preservation = read(EXTENSION / "evidence/baseline_preservation.json")
        base = Path(preservation["path_base"])
        assert len(preservation["artifact_hashes"]) == 236
        for path, expected in preservation["artifact_hashes"].items(): self.hash_file(base / path, expected)
        self.coverage["original_artifacts_preserved"] = 236

    def table(self, period, horizon):
        frame = pd.read_csv(self.run / period / f"h{horizon}_predictions.csv", float_precision="round_trip")
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.target_time, utc=True)).tz_convert(ZONE)
        assert frame.index.is_unique and frame.index.is_monotonic_increasing
        begin, end = (("2018-12-01", "2019-01-01") if period == "calibration" else ("2019-02-01", "2019-06-01"))
        expected = pd.date_range(begin, end, freq="15min", inclusive="left", tz=ZONE)
        assert frame.index.equals(expected), (period, horizon, "Target grid")
        origin = pd.DatetimeIndex(pd.to_datetime(frame.origin_time, utc=True)).tz_convert(ZONE)
        latest = pd.DatetimeIndex(pd.to_datetime(frame.latest_source_time, utc=True)).tz_convert(ZONE)
        assert origin.equals(frame.index - horizon * STEP)
        assert latest.equals(frame.index - (horizon + 1) * STEP)
        for name in ("issued_common", "score_common", "daylight"):
            if frame[name].dtype == object:
                assert frame[name].isin(("True", "False")).all()
                frame[name] = frame[name].map({"True": True, "False": False})
            assert frame[name].dtype == bool
        assert np.array_equal(frame.score_common, frame.issued_common & np.isfinite(frame.y))
        assert frame.loc[np.isfinite(frame.y), "y"].between(0, 20).all()
        qc = read(self.run / period / f"h{horizon}_qc.json")
        assert qc["run_signature"] == self.signature
        self.hash_file(self.run / period / f"h{horizon}_predictions.csv", qc["predictions_sha256"])
        expected_models = set(BASELINES) | {family if seed == SEEDS[0] else f"{family}_seed{seed}"
                                           for family in FAMILIES for seed in SEEDS}
        assert set(qc["models"]) == expected_models
        assert qc["comparison_status"] == "SUPPLEMENTARY" and qc["prior_February_May_exposure"] == "UNKNOWN"
        assert qc["no_NWP"] is True and qc["imputation"] is False
        assert qc["common_issued"] == int(frame.issued_common.sum())
        assert qc["common_scored"] == int(frame.score_common.sum())
        assert qc["common_input_exclusions"] == int((~frame.issued_common).sum())
        assert qc["planned_rows"] == len(frame) and qc["invalid_target_rows"] == int((~np.isfinite(frame.y)).sum())
        for model in expected_models:
            raw, clipped = frame[model + "_raw"].to_numpy(), frame[model].to_numpy()
            assert not np.isinf(raw).any() and not np.isinf(clipped).any()
            assert np.isfinite(raw[frame.issued_common]).all() and np.isfinite(clipped[frame.issued_common]).all()
            np.testing.assert_allclose(clipped, np.clip(raw, 0, 20), atol=0, rtol=0, equal_nan=True)
            assert qc["prediction_failures_on_common"][model] == 0
            assert qc["clipped_counts"][model] == int(((raw != clipped) & np.isfinite(raw)).sum())
        return frame, qc

    def tuning(self):
        self.stage("tuning")
        cohorts = {}
        folds_checked = 0
        for family in FAMILIES:
            for horizon in HORIZONS:
                selection = read(self.run / f"selection_{family}_h{horizon}.json")
                assert selection["signature"] == self.signature and selection["winner_metrics_optimistically_selected"] is True
                candidates = selection["candidates"]
                assert len(candidates) == len({c["candidate_id"] for c in candidates}) == 8
                assert {(c["config"]["feature_set"], c["config"]["width"], c["config"]["lr"]) for c in candidates} == {
                    (group, width, rate) for group in ("F2", "F3") for width in (32, 64) for rate in (.0003, .001)}
                for candidate in candidates:
                    assert candidate["status"] == "complete" and len(candidate["folds"]) == 3
                    maes, epochs = [], []
                    for fold, month in zip(candidate["folds"], (9, 10, 11), strict=True):
                        record_path = self.run / "tuning" / f'{family}_h{horizon}_{candidate["candidate_id"]}_2018-{month:02}' / "result.json"
                        assert read(record_path) == fold
                        self.checked_files[str(record_path.resolve())] = digest(record_path)
                        assert fold["status"] == "complete" and fold["outer_month"] == f"2018-{month:02}"
                        outer = pd.Timestamp(year=2018, month=month, day=1, tz=ZONE)
                        cutoff = outer - horizon * STEP
                        stopping = cutoff - pd.Timedelta(days=7)
                        expected_cutoffs = {"outer_start": outer, "refit_end": cutoff,
                                            "stop_start": stopping, "stop_end": cutoff,
                                            "optimization_end": stopping - horizon * STEP}
                        assert set(fold["cutoffs"]) == set(expected_cutoffs)
                        for name, expected in expected_cutoffs.items():
                            assert stamp(fold["cutoffs"][name]) == expected
                        job = {"run_signature": self.signature, "kind": "tune", "family": family, "horizon": horizon,
                               "config": candidate["config"], "month": f"2018-{month:02}-01"}
                        assert fold["signature"] == sha256(json.dumps(job, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()
                        for path, expected in fold["artifact_hashes"].items(): self.hash_file(path, expected)
                        optim, refit = fold["optimization"], fold["refit"]
                        assert optim["seed"] == refit["seed"] == SEEDS[0]
                        assert stamp(optim["fit_label_max_time"]) < stopping - horizon * STEP
                        assert stamp(refit["fit_label_max_time"]) < cutoff
                        assert 20 <= optim["epochs_run"] <= 100
                        assert 1 <= optim["best_epoch"] <= optim["epochs_run"]
                        assert refit["epochs_run"] == optim["best_epoch"] == fold["best_epoch"]
                        assert optim["rss_mb"] < 16 * 1024 and refit["rss_mb"] < 16 * 1024
                        assert [row["epoch"] for row in optim["history"]] == list(range(1, optim["epochs_run"] + 1))
                        best, epoch = float("inf"), None
                        for row in optim["history"]:
                            score = row["stopping_mae_mw_raw"]
                            assert math.isfinite(score) and math.isfinite(row["train_mse_normalized"])
                            assert score >= 0 and row["train_mse_normalized"] >= 0
                            if score < best - 1e-5: best, epoch = score, row["epoch"]
                        assert epoch == optim["best_epoch"]
                        if optim["epochs_run"] < 100:
                            assert optim["epochs_run"] - optim["best_epoch"] >= 10
                        prediction_path = next(Path(path) for path in fold["artifact_hashes"] if path.endswith("outer_predictions.csv"))
                        frame = pd.read_csv(prediction_path, float_precision="round_trip")
                        targets = pd.DatetimeIndex(pd.to_datetime(frame.target_time, utc=True)).tz_convert(ZONE)
                        origins = pd.DatetimeIndex(pd.to_datetime(frame.origin_time, utc=True)).tz_convert(ZONE)
                        latest = pd.DatetimeIndex(pd.to_datetime(frame.latest_source_time, utc=True)).tz_convert(ZONE)
                        assert origins.equals(targets - horizon * STEP)
                        assert latest.equals(origins - STEP)
                        assert np.isfinite(frame[["y", "raw", "prediction"]].to_numpy()).all()
                        assert frame.y.between(0, 20).all()
                        np.testing.assert_array_equal(frame.prediction, np.clip(frame.raw, 0, 20))
                        assert targets.min() >= outer
                        end = min(outer + pd.offsets.MonthBegin(1), pd.Timestamp("2018-12-01", tz=ZONE) - horizon * STEP)
                        assert targets.max() < end
                        assert targets.is_unique and targets.is_monotonic_increasing
                        key = (horizon, month)
                        if key in cohorts: assert targets.equals(cohorts[key])
                        else: cohorts[key] = targets
                        values = point(frame.y, frame.prediction)
                        for metric, value in values.items(): close(fold["metrics"][metric], value)
                        maes.append(values["mae_mw"])
                        epochs.append(optim["best_epoch"])
                        folds_checked += 1
                    close(candidate["mean_mae"], sum(maes) / 3)
                    close(candidate["median_epochs"], sorted(epochs)[1])
                best = min(candidate["mean_mae"] for candidate in candidates)
                tied = [candidate for candidate in candidates if candidate["mean_mae"] <= best + 1e-6]
                winner = min(tied, key=lambda c: (c["parameters"], c["median_epochs"], c["candidate_id"]))
                assert winner["candidate_id"] == selection["winner"]["candidate_id"]
                assert selection["final_epochs"] == int(math.floor(winner["median_epochs"] + .5))
        assert folds_checked == 144
        self.coverage["candidate_month_folds_recalculated"] = folds_checked

    def final(self):
        stage = self.stage("final")
        assert stage["later_outcomes_read"] is False and stage["final_seeds"] == list(SEEDS)
        expected_paths = {self.run / "final" / f"{family}_h{horizon}_seed{seed}{suffix}"
                          for family in FAMILIES for horizon in HORIZONS for seed in SEEDS for suffix in (".json", ".pt")}
        assert {Path(path).resolve() for path in stage["artifact_hashes"]} == {path.resolve() for path in expected_paths}
        assert set((self.run / "final").glob("*.json")) == {path for path in expected_paths if path.suffix == ".json"}
        if getattr(self, "target_stage", None) == "finaltraining":
            assert not any((self.run / period / "access_started.json").exists() for period in ("calibration", "evaluation"))
            observation_path = EXTENSION / "evidence/final_boundary_observation.json"
            observation = read(observation_path)
            assert observation["status"] == "FIT_FREE_BOUNDARY" and observation["stage"] == "final"
            assert observation["completed_records"] == 18 and observation["stage_manifest_complete"] is True
            assert observation["matching_original_worker_still_live"] is False and observation["original_worker_command_verified"] is True
            self.checked_files[str(observation_path)] = digest(observation_path)
            identity_path = Path(observation["worker_identity_receipt"])
            self.checked_files[str(identity_path)] = digest(identity_path)
        checked = 0
        for family in FAMILIES:
            for horizon in HORIZONS:
                selection = read(self.run / f"selection_{family}_h{horizon}.json")
                for seed in SEEDS:
                    path = self.run / "final" / f"{family}_h{horizon}_seed{seed}.json"
                    record = read(path)
                    self.hash_file(path.with_suffix(".pt"), record["model_sha256"])
                    assert record["run_signature"] == self.signature and record["seed"] == seed
                    assert record["family"] == family and record["horizon"] == horizon
                    assert record["config"] == selection["winner"]["config"]
                    job = {"run_signature": self.signature, "kind": "final", "family": family, "horizon": horizon,
                           "config": selection["winner"]["config"], "seed": seed, "epochs": selection["final_epochs"]}
                    assert record["signature"] == sha256(json.dumps(job, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()
                    assert record["epochs"] == record["epochs_run"] == selection["final_epochs"]
                    assert record["best_epoch"] == record["epochs"]
                    assert [row["epoch"] for row in record["history"]] == list(range(1, record["epochs"] + 1))
                    assert all(row["stopping_mae_mw_raw"] is None and math.isfinite(row["train_mse_normalized"])
                               and row["train_mse_normalized"] >= 0 for row in record["history"])
                    cutoff = pd.Timestamp("2018-12-01", tz=ZONE) - horizon * STEP
                    assert stamp(record["fit_label_cutoff_exclusive"]) == cutoff
                    assert stamp(record["fit_label_max_time"]) < cutoff
                    assert record["primary_seed"] == (seed == SEEDS[0])
                    assert record["later_outcomes_read"] is False and record["rss_mb"] < 16 * 1024
                    assert record["scaler"]["mean"][0] == 0 and record["scaler"]["scale"][0] == 20
                    assert stamp(record["scaler"]["max_source_time"]) < stamp(record["fit_label_max_time"]) - horizon * STEP
                    expected, mean, scale = self.expected_final_scaler(horizon, record["config"]["feature_set"])
                    assert record["fit_rows"] == expected["fit_rows"]
                    assert stamp(record["fit_label_max_time"]) == expected["max_label"]
                    assert record["scaler"]["unique_training_observations"] == expected["unique_count"]
                    assert stamp(record["scaler"]["max_source_time"]) == expected["max_source"]
                    np.testing.assert_allclose(record["scaler"]["mean"], mean, atol=1e-8, rtol=1e-10)
                    np.testing.assert_allclose(record["scaler"]["scale"], scale, atol=1e-8, rtol=1e-10)
                    self.hash_file(self.run / f"selection_{family}_h{horizon}.json", record["selection_sha256"])
                    checked += 1
        self.coverage["final_model_seed_artifacts"] = checked
        self.coverage["train_only_unique_observation_scalers_reconstructed"] = checked
        self.coverage["fixed_epoch_training_histories_verified"] = checked

    def calibration(self):
        stage = self.stage("calibration")
        assert stage["models_refitted"] == 0
        records = read(self.run / "calibration/quantiles.json")
        assert len(records) == 39
        for horizon in HORIZONS:
            frame, qc = self.table("calibration", horizon)
            cutoff = pd.Timestamp("2019-01-01", tz=ZONE) - horizon * STEP
            pool = frame.loc[frame.score_common & (frame.index < cutoff)]
            local = [record for record in records if record["horizon"] == horizon]
            assert len(local) == 13 and len({record["n"] for record in local}) == 1
            for record in local:
                assert record["n"] == len(pool) and stamp(record["maximum_label"]) == pool.index.max()
                assert pool.index.max() < cutoff
                rank = int((Decimal(len(pool) + 1) * Decimal("0.9")).to_integral_value(rounding=ROUND_CEILING))
                assert record["rank"] == rank
                residuals = sorted(abs(float(y) - float(p)) for y, p in zip(pool.y, pool[record["model"]], strict=True))
                close(record["radius_mw"], residuals[rank - 1])
        self.coverage["december_quantiles_recalculated"] = len(records)

    def evaluation(self):
        stage = self.stage("evaluation")
        assert stage["models_refitted"] == 0
        quantiles = read(self.run / "calibration/quantiles.json")
        for horizon in HORIZONS:
            frame, qc = self.table("evaluation", horizon)
            for model in qc["models"]:
                q = next(record for record in quantiles if record["horizon"] == horizon and record["model"] == model)
                valid = np.isfinite(frame[model])
                np.testing.assert_allclose(frame.loc[valid, model + "_lower"], np.maximum(0, frame.loc[valid, model] - q["radius_mw"]), atol=0, rtol=0)
                np.testing.assert_allclose(frame.loc[valid, model + "_upper"], np.minimum(20, frame.loc[valid, model] + q["radius_mw"]), atol=0, rtol=0)
        self.coverage["supplementary_prediction_grids"] = 3

    def summary(self):
        self.stage("evaluation_summary")
        metrics = read(self.run / "metrics.json")
        thresholds = read(THESIS / "evidence/development_comparison/ramp_thresholds.json")
        choices = read(THESIS / "evidence/development_comparison/model_choices.json")
        frames = {}
        masks = {}
        for horizon in HORIZONS:
            frame, _ = self.table("evaluation", horizon)
            frame = frame.loc[frame.score_common]
            threshold = thresholds[str(horizon)]["final"]
            day = frame.daylight.to_numpy()
            ramp = frame.realised_ramp_mw.to_numpy()
            strata = {"all_hours": np.ones(len(frame), bool), "daylight": day, "night": ~day,
                      "ramp_low": ramp <= threshold["low_upper_mw"],
                      "ramp_medium": (ramp > threshold["low_upper_mw"]) & (ramp <= threshold["medium_upper_mw"]),
                      "ramp_high": ramp > threshold["medium_upper_mw"]}
            for name in ("ramp_low", "ramp_medium", "ramp_high"): strata[name + "_daylight"] = strata[name] & day
            frames[horizon], masks[horizon] = frame, strata
        keys = set()
        for record in metrics:
            key = (record["horizon"], record["period"], record["stratum"], record["model"])
            assert key not in keys
            keys.add(key)
            frame = frames[record["horizon"]]
            mask = masks[record["horizon"]][record["stratum"]].copy()
            if record["period"] != "pooled": mask &= frame.index.strftime("%Y-%m") == record["period"]
            part = frame.loc[mask]
            assert record["n"] == len(part)
            if not len(part): continue
            for name, value in point(part.y, part[record["model"]]).items(): close(record[name], value)
            for name, value in point(part.y, part[record["model"] + "_raw"]).items(): close(record["raw_metrics"][name], value)
            for name, value in intervals(part.y, part[record["model"] + "_lower"], part[record["model"] + "_upper"]).items(): close(record["interval"][name], value)
        assert len(keys) == 3 * 5 * 9 * 13
        self.coverage["point_raw_interval_metric_rows_recalculated"] = len(keys)
        bootstrap = read(self.run / "paired_bootstrap.json")
        assert len(bootstrap) == 72
        for record in bootstrap:
            horizon = record["horizon"]
            part = frames[horizon].loc[masks[horizon][record["stratum"]]]
            strongest = next(choice["strongest_tree"] for choice in choices if choice["horizon_steps"] == horizon)
            assert record["candidate"] in FAMILIES and record["comparator"] in ("Ridge", strongest)
            observed = point(part.y, part[record["candidate"]])
            comparison = point(part.y, part[record["comparator"]])
            close(record["mae_difference_mw"], observed["mae_mw"] - comparison["mae_mw"])
            close(record["rmse_difference_mw"], observed["rmse_mw"] - comparison["rmse_mw"])
            assert record["replicates"] == 2000 and record["seed"] == 1229674
            # Independent paired day weights; compute every reported interval.
            days = part.index.normalize().unique()
            groups = [part.loc[part.index.normalize() == day] for day in days]
            block = record["block_days"]
            starts = [i for i in range(len(days) - block + 1)
                      if all(days[j + 1] - days[j] == pd.Timedelta(days=1) for j in range(i, i + block - 1))]
            rng = np.random.default_rng(1229674)
            draws = rng.choice(starts, size=(2000, math.ceil(len(days) / block)), replace=True)
            day_draws = (draws[:, :, None] + np.arange(block)).reshape(2000, -1)[:, :len(days)]
            statistics = []
            for group in groups:
                a, b, y = group[record["candidate"]].to_numpy(), group[record["comparator"]].to_numpy(), group.y.to_numpy()
                statistics.append([len(group), abs(a - y).sum(), abs(b - y).sum(), ((a - y) ** 2).sum(), ((b - y) ** 2).sum()])
            sampled = np.asarray(statistics)[day_draws].sum(axis=1)
            mae = (sampled[:, 1] - sampled[:, 2]) / sampled[:, 0]
            rmse = np.sqrt(sampled[:, 3] / sampled[:, 0]) - np.sqrt(sampled[:, 4] / sampled[:, 0])
            np.testing.assert_allclose(record["mae_ci95_mw"], np.quantile(mae, [.025, .975]), atol=1e-10, rtol=1e-10)
            np.testing.assert_allclose(record["rmse_ci95_mw"], np.quantile(rmse, [.025, .975]), atol=1e-10, rtol=1e-10)
        self.coverage["paired_confidence_intervals_recalculated"] = len(bootstrap)
        sensitivity = read(self.run / "seed_sensitivity.json")
        assert len(sensitivity) == 6
        for record in sensitivity:
            frame = frames[record["horizon"]]
            assert record["seeds"] == list(SEEDS) and record["primary_seed"] == SEEDS[0]
            for seed, saved in zip(SEEDS, record["metrics"], strict=True):
                model = record["family"] if seed == SEEDS[0] else f'{record["family"]}_seed{seed}'
                for key, value in point(frame.y, frame[model]).items(): close(saved[key], value)
        self.coverage["seed_sensitivity_groups_recalculated"] = len(sensitivity)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=EXTENSION / "evidence/neural_run_v2")
    parser.add_argument("--stage", choices=("tuning", "final", "finaltraining", "calibration", "evaluation", "summary", "all"), default="all")
    args = parser.parse_args()
    checker = Checker(args.run_dir.resolve())
    checker.target_stage = args.stage
    stages = (["tuning", "final", "calibration", "evaluation", "summary"] if args.stage == "all" else
              ["tuning", "final"] if args.stage == "finaltraining" else [args.stage])
    groups = ["base"] + stages
    results = []
    for group in groups:
        try:
            getattr(checker, group)()
            results.append({"group": group, "status": "PASS"})
        except Exception as error:
            results.append({"group": group, "status": "FAIL", "error": f"{type(error).__name__}: {error}"})
            break
    passed = all(result["status"] == "PASS" for result in results) and len(results) == len(groups)
    report = {"status": "PASS" if passed else "FAIL", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "finaltraining" if args.stage == "finaltraining" else "completedresearch" if args.stage == "all" else args.stage,
              "method": "Independent recalculation of saved outputs; no fitting or inference", "stage": args.stage,
              "run_directory": str(checker.run), "run_signature": checker.signature, "groups": results,
              "coverage": checker.coverage, "verified_artifact_hashes": checker.checked_files, "artifact_hashes": checker.checked_files,
              "validator_sha256": digest(__file__), "prior_exposure": "UNKNOWN", "claim": "SUPPLEMENTARY"}
    filename = "independent_scientific_results.json" if args.stage == "all" else f"independent_scientific_validation_{args.stage}.json"
    destination = EXTENSION / "evidence" / filename
    if args.stage == "finaltraining" and not passed:
        destination = EXTENSION / "evidence" / ("independent_finaltraining_failed_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f") + ".json")
    elif args.stage == "finaltraining" and destination.exists():
        previous = read(destination)
        assert previous["status"] == report["status"] == "PASS" and previous["run_signature"] == report["run_signature"]
        assert previous["artifact_hashes"] == report["artifact_hashes"], "Immutable finaltraining review changed; use a new run"
        print(json.dumps({"status": "PASS", "stage": args.stage, "receipt": str(destination), "immutable_existing_receipt_preserved": True}))
        return 0
    destination.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "stage", "groups", "coverage")}))
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
