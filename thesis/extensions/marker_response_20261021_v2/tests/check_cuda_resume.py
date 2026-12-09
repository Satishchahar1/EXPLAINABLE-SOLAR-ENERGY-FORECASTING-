"""Tiny synthetic CUDA resume check; execute only when no research fit is active."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import traceback

import numpy as np
import pandas as pd

EXTENSION = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXTENSION / "src"))
import neural_extension as ne


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Parent confirms no other fit is active")
    args = parser.parse_args()
    if not args.execute:
        print("NOT_EXECUTED: explicit --execute required at the parent-confirmed fit-free boundary")
        return 2
    index = pd.date_range("2018-08-01", periods=1344, freq="15min", tz=ne.ZONE)
    q = np.arange(len(index), dtype=float)
    frame = pd.DataFrame({"power": 6 + 3 * np.sin(q / 30), "lmd_totalirrad": q % 900,
                          "lmd_diffuseirrad": q % 300, "lmd_temperature": 20 + q / 10000,
                          "lmd_pressure": 1000 + q / 100000, "lmd_winddirection": q % 360,
                          "lmd_windspeed": q % 10}, index=index)
    samples = ne.make_samples(frame, 4, "F3")
    eligible = samples.take(samples.eligible)
    train = eligible.take(np.arange(672))
    test = eligible.take(np.arange(700, 710))
    config = next(candidate for candidate in ne.candidate_grid() if candidate["candidate_id"] == "F3_w64_lr0.001")
    source_hash = ne.file_hash(ne.__file__)
    output = EXTENSION / "evidence/cuda_resume_validation"
    output.mkdir(exist_ok=True)
    results = []
    for family in ne.NEURALS:
        signature = ne.object_hash({"scope": "synthetic-CUDA-only", "code": source_hash,
                                    "candidate": config, "seed": ne.SEEDS[0], "family": family,
                                    "synthetic_inputs_sha256": ne.sha256(frame.to_csv().encode()).hexdigest()})
        checkpoint = output / (family + "_resume.pt")
        if checkpoint.exists(): raise FileExistsError("Preserve previous attempt: " + str(checkpoint))
        ne.fit_model(train, config, family, ne.SEEDS[0], "cuda", fixed_epochs=1, checkpoint=checkpoint, signature=signature)
        model, scaler, resumed_record = ne.fit_model(train, config, family, ne.SEEDS[0], "cuda", fixed_epochs=2,
                                                    checkpoint=checkpoint, signature=signature)
        resumed = ne.predict_model(model, test, scaler, "cuda")
        del model
        model, fresh_scaler, fresh_record = ne.fit_model(train, config, family, ne.SEEDS[0], "cuda", fixed_epochs=2)
        uninterrupted = ne.predict_model(model, test, fresh_scaler, "cuda")
        del model
        np.testing.assert_array_equal(resumed, uninterrupted)
        model, again_scaler, reload_record = ne.fit_model(train, config, family, ne.SEEDS[0], "cuda", fixed_epochs=2,
                                                        checkpoint=checkpoint, signature=signature)
        reloaded = ne.predict_model(model, test, again_scaler, "cuda")
        del model
        np.testing.assert_array_equal(resumed, reloaded)
        try:
            ne.fit_model(train, config, family, ne.SEEDS[0], "cuda", fixed_epochs=2,
                         checkpoint=checkpoint, signature="changed-identity")
        except ValueError as error: assert "signature" in str(error)
        else: raise AssertionError("Changed checkpoint identity accepted")
        results.append({"family": family, "status": "PASS", "config": config, "fit_rows": len(train.y),
                        "prediction_rows": len(test.y), "resumed_vs_uninterrupted_max_abs_error_mw": float(abs(resumed - uninterrupted).max()),
                        "reload_max_abs_error_mw": float(abs(resumed - reloaded).max()), "signature_mismatch_refused": True,
                        "resumed_from_epoch": resumed_record["resumed_from_epoch"],
                        "resume_fit_seconds": resumed_record["fit_seconds"], "fresh_fit_seconds": fresh_record["fit_seconds"],
                        "checkpoint_sha256": ne.file_hash(checkpoint)})
        ne._torch().cuda.empty_cache()
    assert ne.file_hash(ne.__file__) == source_hash
    report = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(), "scope": "synthetic CUDA checkpoint validation",
              "PVOD_data_read": False, "later_outcomes_read": False, "source_sha256": source_hash,
              "validator_sha256": ne.file_hash(__file__), "torch_version": ne._torch().__version__,
              "gpu": ne._torch().cuda.get_device_name(0), "cases": results}
    ne.atomic_json(EXTENSION / "evidence/independent_cuda_resume_validation.json", report)
    print(json.dumps(report))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except Exception as error:
        folder = EXTENSION / "evidence/cuda_resume_validation"
        report = {"status": "FAIL", "created_utc": datetime.now(timezone.utc).isoformat(),
                  "scope": "synthetic CUDA checkpoint validation", "PVOD_data_read": False,
                  "later_outcomes_read": False, "error": f"{type(error).__name__}: {error}",
                  "traceback": traceback.format_exc(limit=8), "source_sha256": ne.file_hash(ne.__file__),
                  "validator_sha256": ne.file_hash(__file__),
                  "preserved_checkpoints": {str(path): ne.file_hash(path) for path in folder.glob("*.pt")} if folder.exists() else {},
                  "retry": "No automatic retry; preserve this attempt and investigate the bounded failure first"}
        ne.atomic_json(EXTENSION / "evidence/independent_cuda_resume_validation.json", report)
        print(json.dumps(report))
        raise SystemExit(1)
