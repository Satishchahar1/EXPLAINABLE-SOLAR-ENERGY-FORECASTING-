"""Bounded read-only comparison after both independent tuning runs complete.

This verifies behavior of the uninterrupted training path. It never reuses,
rebinds, refits or infers with a model, and reads no later-period observations.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd

EXTENSION = Path(__file__).resolve().parents[1]
V1 = EXTENSION.parent / "marker_response_20261021"


def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))
def digest(path): return sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--v1-run", type=Path, default=V1 / "evidence/neural_run_v1")
    parser.add_argument("--v2-run", type=Path, default=EXTENSION / "evidence/neural_run_v2")
    args = parser.parse_args()
    runs = (args.v1_run.resolve(), args.v2_run.resolve())
    if any(not (run / "tuning_manifest.json").is_file() for run in runs):
        print(json.dumps({"status": "PENDING_TUNING_MANIFESTS", "numeric_predictions_read": False}))
        return 2
    manifests = [read(run / "run_manifest.json") for run in runs]
    assert manifests[0]["signature"] != manifests[1]["signature"], "Separate versions require separate identities"
    artifacts = {}
    for run, identity in zip(runs, manifests, strict=True):
        stage = read(run / "tuning_manifest.json")
        assert stage["status"] == "complete" and stage["run_signature"] == identity["signature"]
        assert stage["later_outcomes_read"] is False
        for name in ("run_manifest.json", "tuning_manifest.json"):
            artifacts[str(run / name)] = digest(run / name)
        for path, expected in stage["artifact_hashes"].items():
            path = Path(path)
            assert digest(path) == expected
            artifacts[str(path)] = expected
    checked = 0
    rows = 0
    max_abs = 0.
    differences = []
    selections = []
    starts = [Counter(), Counter()]
    for family in ("LSTM", "TSMixer"):
        for horizon in (4, 12, 96):
            selected = [read(run / f"selection_{family}_h{horizon}.json") for run in runs]
            chosen_equal = (selected[0]["winner"]["candidate_id"] == selected[1]["winner"]["candidate_id"] and
                            selected[0]["winner"]["config"] == selected[1]["winner"]["config"] and
                            selected[0]["final_epochs"] == selected[1]["final_epochs"])
            selections.append({"family": family, "horizon": horizon, "chosen_config_and_epochs_equal": chosen_equal,
                               "v1_candidate": selected[0]["winner"]["candidate_id"], "v2_candidate": selected[1]["winner"]["candidate_id"],
                               "v1_epochs": selected[0]["final_epochs"], "v2_epochs": selected[1]["final_epochs"]})
            if not chosen_equal: differences.append({"family": family, "horizon": horizon, "kind": "selection"})
            by_id = [{candidate["candidate_id"]: candidate for candidate in value["candidates"]} for value in selected]
            assert set(by_id[0]) == set(by_id[1]) and len(by_id[0]) == 8
            for candidate_id in sorted(by_id[0]):
                candidates = [value[candidate_id] for value in by_id]
                if candidates[0]["mean_mae"] != candidates[1]["mean_mae"]:
                    differences.append({"family": family, "horizon": horizon, "candidate": candidate_id, "kind": "mean monthly MAE"})
                fold_maps = [{fold["outer_month"]: fold for fold in candidate["folds"]} for candidate in candidates]
                assert set(fold_maps[0]) == set(fold_maps[1]) == {"2018-09", "2018-10", "2018-11"}
                for month in sorted(fold_maps[0]):
                    folds = [value[month] for value in fold_maps]
                    paths = [run / "tuning" / f"{family}_h{horizon}_{candidate_id}_{month}" for run in runs]
                    for i, (path, fold) in enumerate(zip(paths, folds, strict=True)):
                        assert read(path / "result.json") == fold
                        artifacts[str(path / "result.json")] = digest(path / "result.json")
                        for kind in ("optimization", "refit"):
                            starts[i][fold[kind]["resumed_from_epoch"]] += 1
                    if (folds[0]["best_epoch"] != folds[1]["best_epoch"] or
                        folds[0]["optimization"]["epochs_run"] != folds[1]["optimization"]["epochs_run"] or
                        folds[0]["refit"]["epochs_run"] != folds[1]["refit"]["epochs_run"]):
                        differences.append({"family": family, "horizon": horizon, "candidate": candidate_id,
                                            "month": month, "kind": "epoch counts"})
                    if folds[0]["metrics"] != folds[1]["metrics"]:
                        differences.append({"family": family, "horizon": horizon, "candidate": candidate_id,
                                            "month": month, "kind": "fold metrics"})
                    tables = [pd.read_csv(path / "outer_predictions.csv", float_precision="round_trip") for path in paths]
                    assert tables[0].columns.tolist() == tables[1].columns.tolist()
                    assert len(tables[0]) == len(tables[1])
                    for path in paths:
                        artifacts[str(path / "outer_predictions.csv")] = digest(path / "outer_predictions.csv")
                    for column in ("target_time", "origin_time", "latest_source_time"):
                        if not tables[0][column].equals(tables[1][column]):
                            differences.append({"family": family, "horizon": horizon, "candidate": candidate_id,
                                                "month": month, "kind": "timestamp grid", "column": column})
                    for column in ("y", "raw", "prediction"):
                        a, b = tables[0][column].to_numpy(), tables[1][column].to_numpy()
                        assert np.isfinite(a).all() and np.isfinite(b).all()
                        error = float(abs(a - b).max())
                        max_abs = max(max_abs, error)
                        if not np.array_equal(a, b):
                            differences.append({"family": family, "horizon": horizon, "candidate": candidate_id,
                                                "month": month, "kind": "prediction values", "column": column, "max_abs_mw": error})
                    checked += 1
                    rows += len(tables[0])
    assert checked == 144
    assert starts[0] == starts[1] == Counter({0: 288}), "Every research optimization/refit must be fresh"
    log = EXTENSION / "evidence/tuning_v2.log"
    payload = log.read_bytes()
    text = payload.decode("utf-16") if payload.startswith((b"\xff\xfe", b"\xfe\xff")) else payload.decode("utf-8-sig")
    first_epochs = Counter()
    completed = 0
    for line in text.splitlines():
        if not line.lstrip().startswith("{"): continue
        try: event = json.loads(line)
        except json.JSONDecodeError: continue
        if event.get("event") == "epoch" and event.get("epoch") == 1:
            first_epochs["refit" if event.get("stopping_mae_mw_raw") is None else "optimization"] += 1
        if event.get("event") == "candidate_fold_complete": completed += 1
    assert first_epochs == Counter({"optimization": 144, "refit": 144}) and completed == 144
    artifacts[str(log)] = digest(log)
    passed = not differences and max_abs == 0
    report = {"status": "PASS" if passed else "FAIL", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "uninterrupted v1/v2 tuning behavior comparison", "v1_run_signature": manifests[0]["signature"],
              "v2_run_signature": manifests[1]["signature"], "fold_prediction_arrays_compared": checked,
              "paired_prediction_rows": rows, "selected_configuration_groups": selections,
              "all_predictions_bit_exact": passed, "maximum_absolute_numeric_difference_mw": max_abs,
              "resumed_from_epoch_counts_v1": dict(starts[0]), "resumed_from_epoch_counts_v2": dict(starts[1]),
              "fresh_v2_first_epoch_log_events": dict(first_epochs), "v2_completed_fold_log_events": completed,
              "differences": differences, "artifact_hashes": artifacts, "validator_sha256": digest(Path(__file__)),
              "no_fit_reused_or_rebound": True, "models_fitted_by_comparison": 0, "later_observations_read": False,
              "limit": "Confirms the uninterrupted numerical path for this fixed environment; CUDA restart correctness has a separate synthetic regression receipt."}
    destination = EXTENSION / "evidence/independent_v1_v2_tuning_comparison.json"
    if destination.exists() and read(destination).get("status") == "PASS":
        previous = read(destination)
        assert previous["artifact_hashes"] == report["artifact_hashes"] and passed, "Preserve previously accepted comparison"
    else: destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "fold_prediction_arrays_compared", "paired_prediction_rows", "all_predictions_bit_exact", "maximum_absolute_numeric_difference_mw")}))
    return 0 if passed else 1


if __name__ == "__main__": raise SystemExit(main())
