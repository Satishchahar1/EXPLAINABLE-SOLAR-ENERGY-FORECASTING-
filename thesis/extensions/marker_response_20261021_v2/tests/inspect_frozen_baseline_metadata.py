"""Check actual frozen JSON provenance without model or observation reads."""
from datetime import datetime, timedelta, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

EXTENSION = Path(__file__).resolve().parents[1]
THESIS = EXTENSION.parents[1]
ZONE = timezone(timedelta(hours=8))
STEP = timedelta(minutes=15)
FAMILIES = ("ExtraTrees", "LightGBM", "CatBoost")


def digest(path): return sha256(path.read_bytes()).hexdigest()
def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))


def stamp(value):
    result = datetime.fromisoformat(value)
    assert result.tzinfo is not None
    return result.astimezone(ZONE)


def main():
    forbidden = []
    def audit(event, args):
        if event == "open" and isinstance(args[0], (str, bytes)):
            if Path(args[0]).suffix.lower() in (".csv", ".zip", ".joblib", ".pt"):
                forbidden.append(str(args[0]))
                raise AssertionError("Metadata check attempted non-JSON payload read")
    sys.addaudithook(audit)
    preservation_path = EXTENSION / "evidence/baseline_preservation.json"
    frozen = read(preservation_path)
    frozen_base = Path(frozen["path_base"])
    frozen_hashes = {str((frozen_base / key).resolve()): value for key, value in frozen["artifact_hashes"].items()}
    hashes = {str(preservation_path): digest(preservation_path)}
    def metadata(path):
        actual = digest(path)
        assert frozen_hashes[str(path.resolve())] == actual
        hashes[str(path)] = actual
        return read(path)
    geometry = ["time_of_day_sin", "time_of_day_cos", "fractional_day_of_year_sin",
                "fractional_day_of_year_cos", "solar_elevation_geometric", "solar_azimuth_sin", "solar_azimuth_cos"]
    power = [f"power_lag_{k}" for k in (1, 2, 4, 8, 12, 24, 48, 96)]
    power += [f"power_roll_{stat}_{window}" for window in (4, 12, 96) for stat in ("mean", "std")]
    weather = []
    for channel in ("lmd_totalirrad", "lmd_diffuseirrad", "lmd_temperature", "lmd_pressure", "lmd_windspeed",
                    "lmd_winddirection_sin", "lmd_winddirection_cos"):
        weather += [f"{channel}_lag_{k}" for k in (1, 4, 12, 96)]
        weather += [f"{channel}_roll_mean_{window}" for window in (4, 12)]
    schemas = {"F1": geometry, "F2": geometry + power, "F3": geometry + power + weather}
    coefficients = metadata(THESIS / "evidence/development_stacking/coefficients.json")
    tree_checks, sarima_checks, ridge_checks = [], [], []
    for horizon in (4, 12, 96):
        cutoff = datetime(2018, 12, 1, tzinfo=ZONE) - horizon * STEP
        for family in FAMILIES:
            path = THESIS / f"evidence/development_models/models/{family}_h{horizon}_final.json"
            meta = metadata(path)
            assert meta["family"] == family and meta["h"] == horizon and meta["status"] == "ok"
            assert stamp(meta["fit_cutoff_exclusive"]) == cutoff
            assert stamp(meta["fit_label_max_time"]) == cutoff - STEP
            assert meta["features"] == schemas[meta["group"]]
            assert meta["train_rows"] > 0
            artifact = path.with_suffix(".joblib")
            assert frozen_hashes[str(artifact.resolve())] == meta["model_sha256"]
            tree_checks.append({"family": family, "horizon": horizon, "feature_group": meta["group"],
                                "feature_count": len(meta["features"]), "label_max": meta["fit_label_max_time"],
                                "cutoff": cutoff.isoformat(), "pinned_model_digest_consistent": True})
        path = THESIS / f"evidence/sarima/final_selection_h{horizon}.json"
        meta = metadata(path)
        fitted = meta["fitted"]
        assert stamp(meta["fit_cutoff_exclusive"]) == cutoff
        assert stamp(fitted["signature"]["fit_cutoff_exclusive"]) == cutoff
        assert stamp(meta["selection_label_max_time"]) == cutoff - STEP
        assert stamp(fitted["max_training_label"]) == cutoff - STEP
        assert fitted["status"] == "converged" and all(math.isfinite(x) for x in fitted["params"])
        assert fitted["signature"]["candidate"] == meta["winner"]["candidate"]
        assert fitted["candidate_id"] == meta["winner"]["candidate_id"]
        for candidate in meta["selection"]:
            for block in candidate["blocks"]:
                assert stamp(block["start"]) < stamp(block["end"]) <= cutoff
        sarima_checks.append({"horizon": horizon, "selection_label_max": meta["selection_label_max_time"],
                              "fit_label_max": fitted["max_training_label"], "cutoff": cutoff.isoformat(),
                              "all_selection_blocks_end_before_or_at_exclusive_cutoff": True})
        selected = [x for x in coefficients if x["fold"] == "final_pre_December" and x["horizon_steps"] == horizon]
        assert len(selected) == 1
        row = selected[0]
        assert row["columns"] == list(FAMILIES)
        assert stamp(row["cutoff_exclusive"]) == cutoff and stamp(row["fit_label_max_time"]) == cutoff - STEP
        assert row["train_rows"] > 0 and row["alpha"] == 1.0
        for key in ("standardized_coefficients", "raw_mw_coefficients", "scaler_means", "scaler_scales"):
            assert len(row[key]) == 3 and all(math.isfinite(x) for x in row[key])
        assert all(scale > 0 for scale in row["scaler_scales"])
        raw = [coef / scale for coef, scale in zip(row["standardized_coefficients"], row["scaler_scales"], strict=True)]
        assert all(math.isclose(a, b, abs_tol=1e-12, rel_tol=1e-12) for a, b in zip(raw, row["raw_mw_coefficients"], strict=True))
        intercept = row["standardized_intercept"] - sum(a * b for a, b in zip(raw, row["scaler_means"], strict=True))
        assert math.isclose(intercept, row["raw_mw_intercept"], abs_tol=1e-12, rel_tol=1e-12)
        ridge_checks.append({"horizon": horizon, "label_max": row["fit_label_max_time"], "cutoff": cutoff.isoformat(),
                             "three_column_schema_equal": True, "coefficient_rescaling_identity_verified": True})
    assert not forbidden
    report = {"status": "PASS", "scope": "actual_frozen_baseline_JSON_metadata_only",
              "created_utc": datetime.now(timezone.utc).isoformat(), "trees_checked": len(tree_checks),
              "sarima_selections_and_fits_checked": len(sarima_checks), "ridge_horizon_records_checked": len(ridge_checks),
              "trees": tree_checks, "SARIMA": sarima_checks, "Ridge": ridge_checks, "artifact_hashes": hashes,
              "validator_sha256": digest(Path(__file__)), "forbidden_payload_read_attempts": forbidden,
              "models_deserialized": 0, "fits_executed": 0, "later_observations_read": False,
              "limits": "JSON cutoffs, schemas and pinned digest identities only; actual model predictions and Ridge-artifact equivalence await the authorized inference stage. T13 actual-inference acceptance remains pending."}
    destination = EXTENSION / "evidence/independent_frozen_baseline_metadata_validation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "trees_checked", "sarima_selections_and_fits_checked", "ridge_horizon_records_checked", "models_deserialized", "fits_executed")}))


if __name__ == "__main__": main()
