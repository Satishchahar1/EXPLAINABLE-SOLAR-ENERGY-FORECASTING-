"""Synthetic freeze refusal/publication tests; never creates an actual run freeze."""
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import tempfile

EXTENSION = Path(__file__).resolve().parents[1]
UTILITY = EXTENSION / "documents/freeze_completed_training.py"


def main():
    compile(UTILITY.read_text(encoding="utf-8"), str(UTILITY), "exec")
    spec = importlib.util.spec_from_file_location("independent_freeze_utility", UTILITY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    checks = ["compilation"]
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory)
        protocol = run / "protocol.json"
        protocol.write_text("{}")
        review_path = run / "review.json"
        review_path.write_text('{"status":"FAIL","scope":"finaltraining"}')
        assert module.main(["--run", str(run), "--protocol", str(protocol), "--independent-review", str(review_path)]) == 1
        assert not (run / "later_access_freeze.json").exists()
        checks.append("actual CLI with synthetic FAIL review refuses without publication")
        def refusal(review, message):
            review_path.write_text(json.dumps(review))
            try: module.review_gate(run, review_path, protocol)
            except (ValueError, FileNotFoundError) as error:
                assert message.lower() in str(error).lower(), str(error)
            else: raise AssertionError("Review unexpectedly accepted")
        refusal({"status": "PASS", "scope": "completedresearch"}, "scope")
        checks.append("wrong independent scope refusal")
        refusal({"status": "PASS", "scope": "finaltraining", "artifact_hashes": {}}, "nonempty")
        checks.append("empty independent bindings refusal")
        artifact = run / "artifact.bin"
        artifact.write_bytes(b"synthetic")
        wrong = {str(artifact): "0" * 64}
        refusal({"status": "PASS", "scope": "finaltraining", "artifact_hashes": wrong}, "differs")
        checks.append("altered bound artifact refusal")
        identity = {"signature": "synthetic-signature", "comparison_status": "SUPPLEMENTARY",
                    "unseen_test_claim_permitted": False, "prior_February_May_exposure": "UNKNOWN"}
        (run / "run_manifest.json").write_text(json.dumps(identity))
        for stage in ("tuning", "final"): (run / (stage + "_manifest.json")).write_text("{}")
        required = [run / "run_manifest.json", run / "tuning_manifest.json", run / "final_manifest.json",
                    EXTENSION / "src/neural_extension.py", EXTENSION / "src/run_extension.py", protocol]
        bindings = {str(path): module.digest(path) for path in required}
        refusal({"status": "PASS", "scope": "finaltraining", "artifact_hashes": bindings,
                 "run_signature": "different-run"}, "signature")
        checks.append("wrong run identity refusal")
        accepted = {"status": "PASS", "scope": "finaltraining", "artifact_hashes": bindings, "run_signature": identity["signature"]}
        review_path.write_text(json.dumps(accepted))
        result = module.review_gate(run, review_path, protocol)
        assert result[1] == identity
        checks.append("correctly bound synthetic review schema accepted")
        try: module.verify_training(run, identity, {})
        except (KeyError, ValueError): pass
        else: raise AssertionError("Missing training inventory accepted")
        checks.append("incomplete training inventory refusal")
        published = run / "synthetic_publication.json"
        content = {"artifact_hashes": {str(artifact): module.digest(artifact)}, "scope": "synthetic-publication-test"}
        assert module.create_once(published, content) == "created"
        before = module.digest(published)
        assert module.create_once(published, content) == "existing_identical_fully_verified"
        assert module.digest(published) == before
        checks.append("atomic exclusive publication and identical retry")
        try: module.create_once(published, {**content, "scope": "changed"})
        except ValueError as error: assert "overwrite refused" in str(error)
        else: raise AssertionError("Changed publication overwritten")
        assert module.digest(published) == before
        checks.append("conflicting publication refusal and existing bytes preserved")
        (run / "calibration").mkdir()
        (run / "calibration/access_started.json").write_text("{}")
        assert module.main(["--run", str(run), "--protocol", str(protocol), "--independent-review", str(review_path)]) == 1
        assert not (run / "later_access_freeze.json").exists()
        checks.append("later-access journal refusal before any publication")
    report = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
              "utility_sha256": module.digest(UTILITY), "validator_sha256": module.digest(__file__),
              "checks_passed": len(checks), "checks": checks, "actual_training_freeze_created": False,
              "PVOD_numeric_data_read": False, "limits": "Actual publication requires completed training and an immutable independent PASS receipt."}
    destination = EXTENSION / "evidence/independent_freeze_utility_validation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({"status": "PASS", "checks_passed": len(checks), "actual_training_freeze_created": False}))


if __name__ == "__main__": main()
