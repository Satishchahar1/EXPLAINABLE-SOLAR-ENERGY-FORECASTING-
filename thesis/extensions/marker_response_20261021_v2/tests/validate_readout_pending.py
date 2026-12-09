"""Guard the actual pending readout command and its completion gate; no fits."""
from contextlib import redirect_stdout
from datetime import datetime, timezone
from hashlib import sha256
import importlib.util
import io
import json
from pathlib import Path
import runpy
import sys
import tempfile

EXTENSION = Path(__file__).resolve().parents[1]
BUILDER = EXTENSION / "documents/research_readout.py"


def digest(path): return sha256(Path(path).read_bytes()).hexdigest()


def main():
    compile(BUILDER.read_text(encoding="utf-8"), str(BUILDER), "exec")
    before = {path.name: digest(path) for path in BUILDER.parent.iterdir() if path.is_file()}
    attempts = []
    armed = [True]
    def audit(event, args):
        if armed[0] and event == "open" and isinstance(args[0], (str, bytes)):
            path = Path(args[0])
            if path.suffix.lower() in (".csv", ".zip") or path.name in ("metrics.json", "paired_bootstrap.json", "seed_sensitivity.json"):
                attempts.append(str(path))
                raise AssertionError("Pending readout attempted numeric result/archive read: " + str(path))
    sys.addaudithook(audit)
    sys.argv = [str(BUILDER)]
    printed = io.StringIO()
    with redirect_stdout(printed):
        try: runpy.run_path(str(BUILDER), run_name="__main__")
        except SystemExit as stopped: code = stopped.code
    armed[0] = False
    assert code == 2, (code, printed.getvalue())
    assert not attempts
    assert not any(package in sys.modules for package in ("numpy", "pandas", "matplotlib"))
    status = json.loads((BUILDER.parent / "research_status.json").read_text())
    assert status["status"] == "PENDING_MANIFESTS" and status["numeric_results_opened"] is False
    assert status["tables_or_plots_generated"] is False and status["independent_acceptance"] == "not_evaluated"
    after = {path.name: digest(path) for path in BUILDER.parent.iterdir() if path.is_file()}
    changed = sorted(name for name in set(before) | set(after) if before.get(name) != after.get(name))
    assert changed in (["research_status.json"], [])
    spec = importlib.util.spec_from_file_location("independently_loaded_readout", BUILDER)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    checked = []
    with tempfile.TemporaryDirectory() as directory:
        run = Path(directory) / "run"
        output = Path(directory) / "output"
        run.mkdir()
        output.mkdir()
        artifact = Path(directory) / "synthetic_artifact.bin"
        artifact.write_bytes(b"synthetic manifest-bound content")
        identity = {"signature": "synthetic-signature", "comparison_status": "SUPPLEMENTARY",
                    "unseen_test_claim_permitted": False, "sources": {str(artifact): digest(artifact)}}
        (run / "run_manifest.json").write_text(json.dumps(identity))
        for stage in builder.STAGES:
            (run / (stage + "_manifest.json")).write_text(json.dumps({
                "status": "complete", "run_signature": identity["signature"],
                "artifact_hashes": {str(artifact): digest(artifact)}}))
        successful = builder.completion_gate(run, output)
        assert successful[0] == identity and str(artifact) in successful[1]
        checked.append("complete verified synthetic manifest gate")
        artifact.write_bytes(b"tampered")
        try: builder.completion_gate(run, output)
        except ValueError as error: assert "hash mismatch" in str(error)
        else: raise AssertionError("Changed source accepted")
        checked.append("changed artifact refusal")
        artifact.write_bytes(b"synthetic manifest-bound content")
        identity["unseen_test_claim_permitted"] = True
        (run / "run_manifest.json").write_text(json.dumps(identity))
        try: builder.completion_gate(run, output)
        except ValueError as error: assert "unseen" in str(error)
        else: raise AssertionError("Unseen-test claim accepted")
        checked.append("unseen-test claim refusal")
    flattened = builder.flatten_bootstrap([{"mae_ci95_mw": [-2, -1], "rmse_ci95_mw": [-1, 1]}])[0]
    assert flattened["mae_ci_sign"] == "favors_neural" and flattened["rmse_ci_sign"] == "includes_zero"
    checked.append("paired interval direction labels")
    report = {"status": "PASS", "created_utc": datetime.now(timezone.utc).isoformat(),
              "builder_sha256": digest(BUILDER), "compile": "PASS", "actual_command_exit": code,
              "actual_command_status": status["status"], "numeric_csv_or_archive_read_attempts": attempts,
              "numeric_packages_imported": False, "changed_document_files": changed,
              "independent_contract_checks": checked, "pending_stage_statuses": status["stage_statuses"],
              "limits": "Completed-run table/figure rendering will be checked after actual scientific manifests exist; no premature numerical reads."}
    destination = EXTENSION / "evidence/independent_readout_pending_validation.json"
    destination.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("status", "compile", "actual_command_exit", "actual_command_status", "numeric_csv_or_archive_read_attempts", "changed_document_files")}))


if __name__ == "__main__": main()
