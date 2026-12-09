"""Reproduce selected saved SARIMA rows using native get_forecast, without refitting."""
from __future__ import annotations
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import time

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/sarima'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def main():
    # This side audit shares CPU24 with explanations; it cannot add a 26th CPU.
    kernel = ctypes.WinDLL('kernel32', use_last_error=True)
    kernel.GetCurrentProcess.restype = wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes = [wintypes.HANDLE, ctypes.c_size_t]
    if not kernel.SetProcessAffinityMask(kernel.GetCurrentProcess(), 1 << 24):
        raise OSError(ctypes.get_last_error(), 'Cannot enforce audit CPU24 affinity')
    checkpoint = read(OUT / 'PAUSE_CHECKPOINT_20261012.json')
    for relative, digest in checkpoint['source_hashes'].items():
        if sha(ROOT / relative) != digest:
            raise ValueError('Frozen source changed')
    data_path = ROOT / 'data/development/station01_aug_nov2018_grid.csv'
    if sha(data_path) != checkpoint['development_sha256']:
        raise ValueError('Development source changed before parsing')
    frame = pd.read_csv(data_path)
    series = pd.Series(frame.power.to_numpy(), index=pd.to_datetime(frame.date_time_local))
    artifact_hashes = {}

    def bound_read(path):
        payload = Path(path).read_bytes()
        artifact_hashes[str(Path(path).relative_to(ROOT))] = hashlib.sha256(payload).hexdigest()
        return json.loads(payload)

    if not bound_read(OUT / 'honest_completed.json')['complete']:
        raise ValueError('All nine honest folds are required before real forecast reproduction')
    rows = []
    started = time.perf_counter()
    for horizon in (4, 12, 96):
        path = OUT / f'h{horizon}_honest_oof.csv'
        manifest = bound_read(OUT / f'h{horizon}_honest_manifest.json')
        digest = sha(path)
        artifact_hashes[str(path.relative_to(ROOT))] = digest
        if digest != manifest['prediction_sha256']:
            raise ValueError('OOF file changed after manifest')
        oof = pd.read_csv(path)
        for fold_name, fold in oof.groupby('fold', sort=True):
            for position in (0, len(fold) // 2, len(fold) - 1):
                row = fold.iloc[position]
                origin = pd.Timestamp(row.origin_time)
                fitted = bound_read(OUT / 'fit_cache' / f'{row.fit_cache_key}.json')
                order, seasonal = fitted['signature']['candidate']
                history = series.loc[series.index <= origin]
                if history.index[-1] != origin or pd.Timestamp(fitted['max_training_label']) >= origin:
                    raise ValueError('Causal history/fit provenance invalid')
                with threadpool_limits(limits=1):
                    model = SARIMAX(history.to_numpy(), order=tuple(order), seasonal_order=tuple(seasonal),
                        **fitted['signature']['model_kwargs'])
                    result = model.filter(np.asarray(fitted['params']), cov_type='none', low_memory=True)
                    prediction = float(result.get_forecast(horizon).predicted_mean[-1])
                error = abs(prediction - row.raw)
                passed = bool(np.isfinite(prediction) and np.isclose(prediction, row.raw, atol=1e-9, rtol=1e-10))
                rows.append(dict(horizon=horizon, fold=fold_name, target_time=row.target_time,
                    origin_time=row.origin_time, history_rows=len(history), max_history_time=history.index[-1].isoformat(),
                    frozen_fit_cache_key=row.fit_cache_key, native_get_forecast_raw_mw=prediction,
                    saved_batch_raw_mw=float(row.raw), absolute_error_mw=error, passed=passed))
    for relative, digest in artifact_hashes.items():
        if sha(ROOT / relative) != digest:
            raise ValueError('A tested prediction/parameter artifact changed during the independent check')
    report = dict(status='passed' if len(rows) == 27 and all(r['passed'] for r in rows) else 'failed',
        checked_at_utc=datetime.now(timezone.utc).isoformat(), checks=rows, expected_checks=27,
        max_absolute_error_mw=max(r['absolute_error_mw'] for r in rows),
        atol_mw=1e-9, rtol=1e-10, estimator_refits=0, method='native prefix filter + get_forecast(h), first/middle/last row of each fold',
        source_sha256=sha(__file__), development_sha256=sha(data_path), holdout_values_parsed=False,
        artifact_hashes=artifact_hashes,
        elapsed_seconds=time.perf_counter() - started, cpu_affinity_mask=1 << 24)
    (OUT / 'native_forecast_reproduction_20261013.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}))
    if report['status'] != 'passed':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
