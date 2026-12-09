"""Development-only naive benchmarks with exact timestamp lookups.

The input must contain only Aug-Nov 2018 in Asia/Shanghai, including NaNs
for absent observations. This program refuses calibration/test observations.
It is a preliminary baseline run, not the final common-feature comparison.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

LOCAL_ZONE = "Asia/Shanghai"
DEV_START = pd.Timestamp("2018-08-01", tz=LOCAL_ZONE)
DEV_END = pd.Timestamp("2018-12-01", tz=LOCAL_ZONE)
SCORE_START = pd.Timestamp("2018-09-01", tz=LOCAL_ZONE)
CAPACITY_MW = 20.0


def load_audited_development(path, audit_path):
    """Verify the approved development hash before parsing any numeric values."""
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8-sig"))
    expected = audit['development']['sha256']
    actual = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    if actual != expected:
        raise ValueError("Input hash is not the audited development-only file; no values parsed")
    if audit['development']['start_inclusive'] != '2018-08-01T00:00:00+08:00' or audit['development']['end_exclusive'] != '2018-12-01T00:00:00+08:00':
        raise ValueError("Audit does not describe the approved development period")
    return pd.read_csv(path)


def prepare_series(frame, timestamp_column, power_column, unit):
    times = pd.to_datetime(frame[timestamp_column], utc=True).dt.tz_convert(LOCAL_ZONE)
    if times.isna().any() or times.duplicated().any():
        raise ValueError("Missing or duplicate timestamps must be resolved in audited intake")
    if (times < DEV_START).any() or (times >= DEV_END).any():
        raise ValueError("Input contains observations outside Aug-Nov development")
    if not times.is_monotonic_increasing:
        raise ValueError("Input timestamps must be sorted")
    values = pd.to_numeric(frame[power_column], errors="raise").to_numpy(dtype=float)
    if unit == "kW":
        values = values / 1000.0
    series = pd.Series(values, index=pd.DatetimeIndex(times), name="actual_mw")
    if ((series.index.minute % 15) != 0).any() or (series.index.second != 0).any():
        raise ValueError("Timestamps do not lie on the 15-minute grid")
    return series


def forecast(series, horizon_steps):
    target_times = pd.date_range(SCORE_START, DEV_END, freq="15min", inclusive="left")
    target_times = target_times.tz_convert(LOCAL_ZONE)
    origins = target_times - pd.Timedelta(minutes=15 * horizon_steps)
    seasonal_sources = target_times - pd.Timedelta(days=1)
    if not (seasonal_sources <= origins).all():
        raise ValueError("Seasonal benchmark uses an observation after the forecast origin")
    frame = pd.DataFrame({
        "target_time": target_times,
        "origin_time": origins,
        "seasonal_source_time": seasonal_sources,
        "actual_mw": series.reindex(target_times).to_numpy(),
        "persistence_mw": series.reindex(origins).to_numpy(),
        "seasonal_naive_mw": series.reindex(seasonal_sources).to_numpy(),
    })
    value_columns = ["actual_mw", "persistence_mw", "seasonal_naive_mw"]
    validity = np.isfinite(frame[value_columns]).all(axis=1)
    # Impossible observations are excluded rather than silently repaired.
    validity &= frame[value_columns].ge(0).all(axis=1)
    validity &= frame[value_columns].le(CAPACITY_MW).all(axis=1)
    frame["eligible"] = validity
    frame["horizon_steps"] = horizon_steps
    for name in ["persistence_mw", "seasonal_naive_mw"]:
        frame[name] = frame[name].clip(0, CAPACITY_MW)
    return frame


def scores(frame):
    out = []
    for month, block in frame.groupby(frame.target_time.dt.strftime("%Y-%m")):
        valid = block[block.eligible]
        for name in ["persistence_mw", "seasonal_naive_mw"]:
            error = valid[name].to_numpy() - valid.actual_mw.to_numpy()
            out.append({
                "target_month": month,
                "model": name.removesuffix("_mw"),
                "horizon_steps": int(block.horizon_steps.iloc[0]),
                "expected_targets": len(block),
                "eligible_common_rows": len(valid),
                "excluded_rows": len(block)-len(valid),
                "mae_mw": float(np.abs(error).mean()) if len(error) else None,
                "rmse_mw": float(np.sqrt(np.square(error).mean())) if len(error) else None,
                "nmae_percent_capacity": float(np.abs(error).mean()/CAPACITY_MW*100) if len(error) else None,
                "mbe_predicted_minus_actual_mw": float(error.mean()) if len(error) else None,
            })
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--timestamp-column", required=True)
    parser.add_argument("--power-column", required=True)
    parser.add_argument("--power-unit", choices=["MW", "kW"], required=True)
    parser.add_argument("--intake-audit", type=Path, default=Path(__file__).resolve().parents[1]/'data_audit/intake_audit.json')
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    series = prepare_series(load_audited_development(args.input,args.intake_audit), args.timestamp_column, args.power_column, args.power_unit)
    all_frames = [forecast(series, h) for h in [4, 12, 96]]
    day = all_frames[-1].query("eligible")
    assert np.array_equal(day.persistence_mw.to_numpy(), day.seasonal_naive_mw.to_numpy())
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Preliminary development-only persistence and seasonal-naive evidence",
        "input": str(args.input.resolve()),
        "input_sha256": hashlib.sha256(args.input.read_bytes()).hexdigest(),
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "intake_hash_checked_before_numeric_parsing": True,
        "raw_power_unit": args.power_unit,
        "capacity_mw": CAPACITY_MW,
        "information_assumption": "Observation y_t is available immediately at origin t; zero telemetry delay is a simulation assumption, not measured operational availability.",
        "scope_limit": "Same valid rows for these two benchmarks per horizon/month only; not yet the final tree/SARIMA/stack common-feature cohort. No tuning or intervals performed.",
        "calibration_or_test_values_read": False,
        "twenty_four_hour_baselines_identical": True,
        "metrics": [row for frame in all_frames for row in scores(frame)],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    pd.concat(all_frames, ignore_index=True).to_csv(args.output_dir/'predictions.csv',index=False)
    (args.output_dir/'metrics.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps({"metrics_rows":len(report['metrics']),"eligible_rows_by_horizon":{str(int(f.horizon_steps.iloc[0])):int(f.eligible.sum()) for f in all_frames},"calibration_or_test_values_read":False},indent=2))


if __name__ == "__main__":
    main()
