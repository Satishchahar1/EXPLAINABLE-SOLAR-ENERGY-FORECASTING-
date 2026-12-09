"""Verify inherited v1 timing evidence; never claims a fresh v2 pilot or runs a fit."""
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

EXTENSION = Path(__file__).resolve().parents[1]


def read(path): return json.loads(Path(path).read_text(encoding="utf-8-sig"))
def digest(path): return sha256(Path(path).read_bytes()).hexdigest()


def main():
    migration = read(EXTENSION / "evidence/migration/migration_provenance.json")
    prior = migration["pilot_reference"]
    assert digest(prior["original_independent_receipt"]) == prior["original_independent_receipt_sha256"]
    assert digest(prior["original_results"]) == prior["original_results_sha256"]
    receipt = read(prior["original_independent_receipt"])
    records = read(prior["original_results"])
    assert receipt["status"] == "PASS" and receipt["pilot_records_passed"] == len(records) == 8
    original_folder = Path(prior["original_results"]).parent
    identities = set()
    for record in records:
        assert record["status"] == "complete" and record["epochs_run"] == 5
        assert record["scope"] == "pilot_only_not_selection"
        identities.add((record["family"], record["device"], record["size"]))
        month = "2018-09" if record["size"] == "early" else "2018-12"
        checkpoint = original_folder / f'pilot_{record["family"]}_{record["device"]}_{month}.pt'
        assert digest(checkpoint) == record["checkpoint_sha256"]
    assert identities == {(family, device, size) for family in ("LSTM", "TSMixer")
                          for device in ("cpu", "cuda") for size in ("early", "late")}
    report = {"status": "PASS", "scope": "historical v1 timing inheritance only", "created_utc": datetime.now(timezone.utc).isoformat(),
              "historical_records_verified": 8, "original_pilot_receipt_sha256": digest(prior["original_independent_receipt"]),
              "original_pilot_results_sha256": digest(prior["original_results"]), "speedups": receipt["speedups"],
              "new_v2_pilot_executed": False, "models_fitted_by_verification": 0,
              "fresh_v2_resume_evidence": str(EXTENSION / "evidence/independent_cuda_resume_validation.json"),
              "limit": "These measured timings belong to v1. V2 separately passes fresh preflight and CUDA interruption/resume checks.",
              "validator_sha256": digest(Path(__file__))}
    output = EXTENSION / "evidence/independent_inherited_pilot_validation.json"
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "historical_records_verified": 8, "new_v2_pilot_executed": False}))


if __name__ == "__main__": main()
