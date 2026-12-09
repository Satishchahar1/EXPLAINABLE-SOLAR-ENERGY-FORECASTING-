"""Observe an exact owned tuning/final worker without executing or terminating fits."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import psutil

EXTENSION = Path(__file__).resolve().parents[1]
RUN = EXTENSION / "evidence/neural_run_v2"
IDENTITY = EXTENSION / "evidence/tuning_worker_identity.json"


def read(path): return json.loads(path.read_text(encoding="utf-8-sig"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("tuning", "final"), default="tuning")
    parser.add_argument("--pid", type=int, required=True)
    parser.add_argument("--expected-created-utc", required=True)
    parser.add_argument("--wait-seconds", type=float, default=0)
    args = parser.parse_args()
    stage_command = "tune" if args.stage == "tuning" else "final"
    identity_path = EXTENSION / "evidence" / (args.stage + "_worker_identity.json")
    assert 0 <= args.wait_seconds <= 50
    expected = datetime.fromisoformat(args.expected_created_utc).timestamp()
    script = str((EXTENSION / "src/run_extension.py").resolve()).lower()
    output = str(RUN.resolve()).lower()
    saved = read(identity_path) if identity_path.exists() else None
    deadline = time.monotonic() + args.wait_seconds
    while True:
        live, matching = False, False
        current = None
        try:
            process = psutil.Process(args.pid)
            current = {"pid": process.pid, "creation_timestamp": process.create_time(),
                       "created_utc": datetime.fromtimestamp(process.create_time(), timezone.utc).isoformat(),
                       "command_line": process.cmdline(), "status": process.status()}
            live = abs(current["creation_timestamp"] - expected) < .01
            command = [value.lower() for value in current["command_line"]]
            matching = live and script in command and stage_command in command and output in command
            if live and not matching: raise RuntimeError("Expected worker birth time now has an unexpected command line")
            if matching:
                if saved:
                    assert abs(saved["creation_timestamp"] - current["creation_timestamp"]) < .01
                    assert saved["command_line"] == current["command_line"]
                else:
                    saved = {**current, "identity_verified_utc": datetime.now(timezone.utc).isoformat(),
                             "expected_root_start_utc": args.expected_created_utc, "run_directory": str(RUN)}
                    identity_path.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        except psutil.NoSuchProcess:
            pass
        manifest_path = RUN / (args.stage + "_manifest.json")
        manifest = read(manifest_path) if manifest_path.exists() else None
        complete = bool(manifest and manifest.get("status") == "complete")
        if complete:
            assert manifest["run_signature"] == read(RUN / "run_manifest.json")["signature"]
        ready = complete and not live and saved is not None
        observed = {"status": "FIT_FREE_BOUNDARY" if ready else "PENDING", "observed_utc": datetime.now(timezone.utc).isoformat(),
                    "stage": args.stage,
                    "completed_records": len(list((RUN / "tuning").glob("*/result.json"))) if args.stage == "tuning" else len(list((RUN / "final").glob("*.json"))),
                    "stage_manifest_complete": complete, "matching_original_worker_still_live": live,
                    "original_worker_command_verified": bool(saved), "worker_identity_receipt": str(identity_path),
                    "current_PID_observation": current, "no_fit_executed": True}
        (EXTENSION / "evidence" / (args.stage + "_boundary_observation.json")).write_text(json.dumps(observed, indent=2), encoding="utf-8")
        if ready or time.monotonic() >= deadline:
            print(json.dumps(observed))
            return 0 if ready else 2
        time.sleep(min(2, max(0, deadline - time.monotonic())))


if __name__ == "__main__": raise SystemExit(main())
