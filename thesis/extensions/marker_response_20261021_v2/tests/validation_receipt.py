"""Build a reproducible receipt, optionally rerunning the independent suite.

Use the extension's pinned Python environment. --run performs CPU-only synthetic
optimization, so schedule it while no other model fit is active.
"""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

EXTENSION = Path(__file__).resolve().parents[1]


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def snapshot():
    files = list((EXTENSION / "src").glob("*.py")) + [EXTENSION / "protocol.json"]
    return {str(path.relative_to(EXTENSION)).replace("\\", "/"): digest(path) for path in files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    evidence = EXTENSION / "evidence"
    junit = evidence / "independent_preflight_junit.xml"
    tested_manifest = evidence / "independent_preflight_tested_sources.json"
    before = snapshot()
    if args.run:
        result = subprocess.run([sys.executable, "-m", "pytest", str(EXTENSION / "tests"), "-q", "--tb=short",
                                 "--junitxml=" + str(junit)], capture_output=True, text=True)
        (evidence / "independent_preflight_output.txt").write_text(result.stdout + result.stderr, encoding="utf-8")
    after = snapshot()
    if args.run and before == after:
        tested_manifest.write_text(json.dumps(before, indent=2), encoding="utf-8")
    tested = json.loads(tested_manifest.read_text(encoding="utf-8"))
    code_matches = all(after.get(path) == value for path, value in tested.items() if path.startswith("src/"))
    protocol_matches = after.get("protocol.json") == tested.get("protocol.json")
    compatibility = evidence / "independent_pilot_validation.json"
    if not protocol_matches and compatibility.exists():
        compatibility_value = json.loads(compatibility.read_text(encoding="utf-8"))
        protocol_matches = (compatibility_value.get("status") == "PASS" and
                            compatibility_value.get("protocol_change_only_status_device_status") is True and
                            compatibility_value.get("tested_protocol_sha256") == tested.get("protocol.json") and
                            compatibility_value.get("current_protocol_sha256") == after.get("protocol.json"))
    root = ET.parse(junit).getroot()
    suites = [root] if root.tag == "testsuite" else root.findall("testsuite")
    counts = {key: sum(int(suite.attrib.get(key, 0)) for suite in suites)
              for key in ("tests", "failures", "errors", "skipped")}
    counts["passed"] = counts["tests"] - counts["failures"] - counts["errors"] - counts["skipped"]
    counts["elapsed_seconds"] = sum(float(suite.attrib.get("time", 0)) for suite in suites)
    cases = root.findall(".//testcase")
    preservation = json.loads((evidence / "baseline_preservation.json").read_text(encoding="utf-8-sig"))
    versions = {}
    for package in ("numpy", "pandas", "pytest", "torch", "statsmodels", "pvlib", "psutil"):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    passed = (before == after and code_matches and protocol_matches and counts["tests"] > 0 and
              counts["failures"] == counts["errors"] == counts["skipped"] == 0)
    receipt = {
        "status": "PASS" if passed else "FAIL",
        "scope": "Independent implementation preflight; synthetic evidence, not scientific PVOD results",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python_executable": sys.executable, "python_version": platform.python_version(), "packages": versions,
        "counts": counts, "tested_source_sha256": tested, "current_source_sha256_at_receipt": after,
        "source_code_matches_tested": code_matches, "protocol_matches_tested_or_administrative_change_audit": protocol_matches,
        "source_stable_during_receipt_or_rerun": before == after,
        "junit_sha256": digest(junit), "test_suite_sha256": {
            path.name: digest(path) for path in sorted((EXTENSION / "tests").glob("*.py"))},
        "original_preservation": {
            "manifest_sha256": digest(evidence / "baseline_preservation.json"),
            "pinned_paths": len(preservation["artifact_hashes"]),
            "passed_test": any(case.attrib["name"] == "test_original_artifacts_match_baseline_preservation_manifest"
                               and case.find("failure") is None and case.find("error") is None for case in cases),
        },
        "permissions_after_pass": {
            "development_only_pilot": passed,
            "bounded_development_training": "After parent pilot/device feasibility review and frozen run identity",
            "later_period_calibration_or_evaluation": "Requires final models, protocol/artifact freeze and existing explicit access gate",
        },
        "evidence_limits": [
            "No PVOD model fit, later numeric archive read, PVOD calibration or PVOD evaluation by validation role.",
            "Architecture forward/backward/reload tested on CPU for both models and F2/F3.",
            "TSMixer synthetic interrupted/resumed versus uninterrupted optimization tested bit-exactly on CPU.",
            "CUDA execution, 12 GB GPU allocation threshold, full-budget convergence and real data performance require parent-run evidence.",
            "Six fit-lock checks use synthetic later-access journals; calibration orchestration uses synthetic observations and issued-model fakes.",
            "February-May prior exposure stays UNKNOWN; no unseen-test claim is permitted.",
        ],
    }
    path = evidence / "independent_preflight_receipt.json"
    path.write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "counts": counts, "receipt": str(path)}))
    return 0 if passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
