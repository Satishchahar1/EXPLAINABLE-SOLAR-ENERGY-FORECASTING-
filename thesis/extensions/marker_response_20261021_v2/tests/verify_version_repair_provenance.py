"""Independently verify the one-line v2 repair and historical/fresh evidence roles."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

EXTENSION = Path(__file__).resolve().parents[1]
V1 = EXTENSION.parent / "marker_response_20261021"


def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))
def digest(path): return sha256(path.read_bytes()).hexdigest()


def main():
    old_ne = (V1 / "src/neural_extension.py").read_text(encoding="utf-8")
    new_ne = (EXTENSION / "src/neural_extension.py").read_text(encoding="utf-8")
    before = "torch.cuda.set_rng_state_all(saved['cuda_rng'])"
    after = "torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])"
    assert old_ne.count(before) == new_ne.count(after) == 1
    assert old_ne.replace(before, after) == new_ne, "Scientific source changed beyond the RNG CPU restoration"
    old_runner = (V1 / "src/run_extension.py").read_text(encoding="utf-8")
    new_runner = (EXTENSION / "src/run_extension.py").read_text(encoding="utf-8")
    assert old_runner.replace("'evidence'/'neural_run'", "'evidence'/'neural_run_v2'") == new_runner
    old_protocol, new_protocol = read(V1 / "protocol.json"), read(EXTENSION / "protocol.json")
    changed = {key for key in set(old_protocol) | set(new_protocol) if old_protocol.get(key) != new_protocol.get(key)}
    assert changed == {"protocol_id", "run_id", "status", "device_status"}
    scientific = ("study", "inputs", "models", "selection", "training", "benchmarks", "quality", "evaluation", "intervals", "resources")
    assert all(old_protocol[key] == new_protocol[key] for key in scientific)
    migration = read(EXTENSION / "evidence/migration/migration_provenance.json")
    assert migration["historical_receipts_do_not_validate_v2"] is True
    assert migration["no_old_fit_or_checkpoint_copied"] is True
    assert migration["scientific_source_patch_count"] == 1
    references = {}
    for relative, expected in migration["v1_reference_hashes"].items():
        path = EXTENSION / relative
        assert digest(path) == expected
        references[str(path)] = expected
    failure = read(EXTENSION / "evidence/prior_v1_reference/independent_cuda_resume_validation.json")
    assert failure["status"] == "FAIL" and "ByteTensor" in failure["error"]
    assert digest(V1 / "evidence/independent_cuda_resume_validation.json") == digest(EXTENSION / "evidence/prior_v1_reference/independent_cuda_resume_validation.json")
    historical_tuning = read(EXTENSION / "evidence/prior_v1_reference/independent_scientific_validation_tuning.json")
    assert historical_tuning["status"] == "PASS" and historical_tuning["scope"] == "tuning"
    assert historical_tuning["coverage"]["candidate_month_folds_recalculated"] == 144
    preflight = read(EXTENSION / "evidence/independent_preflight_receipt.json")
    assert preflight["status"] == "PASS" and preflight["counts"]["passed"] == 114
    assert preflight["counts"]["failures"] == preflight["counts"]["errors"] == preflight["counts"]["skipped"] == 0
    for path, expected in preflight["tested_source_sha256"].items(): assert digest(EXTENSION / path) == expected
    cuda = read(EXTENSION / "evidence/independent_cuda_resume_validation.json")
    assert cuda["status"] == "PASS" and cuda["source_sha256"] == digest(EXTENSION / "src/neural_extension.py")
    assert cuda["PVOD_data_read"] is False and cuda["later_outcomes_read"] is False
    assert {case["family"] for case in cuda["cases"]} == {"LSTM", "TSMixer"}
    for case in cuda["cases"]:
        assert case["status"] == "PASS" and case["resumed_from_epoch"] == 1 and case["signature_mismatch_refused"] is True
        assert case["resumed_vs_uninterrupted_max_abs_error_mw"] == case["reload_max_abs_error_mw"] == 0
    assert digest(EXTENSION / "evidence/baseline_preservation.json") == digest(V1 / "evidence/baseline_preservation.json")
    report = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
              "scope": "v2 repair provenance; not a scientific performance claim", "scientific_source_patch_count": 1,
              "scientific_source_change": "CUDA RNG state tensors restored on CPU after device-mapped checkpoint loading",
              "runner_change": "Default output locator only", "changed_protocol_metadata_keys": sorted(changed),
              "scientific_protocol_sections_exactly_unchanged": list(scientific), "historical_v1_CUDA_receipt_status": "FAIL",
              "historical_v1_tuning_status": "PASS", "fresh_v2_preflight_tests_passed": 114,
              "fresh_v2_CUDA_cases_bit_exact": 2, "copied_v1_references_verified": len(references),
              "reference_hashes": references, "new_models_reuse_v1_fits": False,
              "note": "V2 is a clean, separately bound 144-fold rerun; original v1 data, results, source and failed checkpoint are preserved.",
              "validator_sha256": digest(Path(__file__))}
    path = EXTENSION / "evidence/independent_v2_repair_provenance.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "scientific_source_patch_count", "fresh_v2_preflight_tests_passed", "fresh_v2_CUDA_cases_bit_exact", "copied_v1_references_verified")}))


if __name__ == "__main__": main()
