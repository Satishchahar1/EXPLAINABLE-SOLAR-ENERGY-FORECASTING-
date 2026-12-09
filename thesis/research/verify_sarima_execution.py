"""Read-only verification of frozen SARIMA artifacts; never trains or opens holdouts."""
from __future__ import annotations
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from read_live_evidence import read_bytes, read_text

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'evidence/sarima'
SECONDARY = ROOT / 'evidence/sarima_parallel_h96'
ZONE = 'Asia/Shanghai'
DELTA = pd.Timedelta(minutes=15)


def sha(path):
    return hashlib.sha256(read_bytes(path)).hexdigest()


def read(path):
    return json.loads(read_text(path))


def verify(require_complete=False):
    checks = []
    pending = []

    def check(name, condition, detail=None):
        checks.append(dict(check=name, passed=bool(condition), detail=detail))

    checkpoint = read(OUT / 'PAUSE_CHECKPOINT_20261012.json')
    protocol_path = ROOT / 'protocol/protocol.json'
    data_path = ROOT / 'data/development/station01_aug_nov2018_grid.csv'
    sources = {name: sha(ROOT / name) for name in checkpoint['source_hashes']}
    check('frozen_sources_unchanged', sources == checkpoint['source_hashes'])
    check('frozen_protocol_unchanged', sha(protocol_path) == checkpoint['protocol_sha256'])
    check('audited_development_hash', sha(data_path) == checkpoint['development_sha256'])
    check('supplemental_helper_unchanged', sha(SECONDARY / 'parallel_h96_helper.py') == checkpoint['helper_sha256'])
    if not all(c['passed'] for c in checks):
        raise ValueError('Frozen source/data check failed before parsing development')
    protocol = read(protocol_path)
    grid = pd.date_range('2018-08-01', '2018-12-01', freq='15min', inclusive='left', tz=ZONE)
    development = pd.read_csv(data_path)
    actual = pd.Series(development.power.to_numpy(),
        index=pd.DatetimeIndex(pd.to_datetime(development.date_time_local)).tz_convert(ZONE))
    check('development_grid_exact', actual.index.equals(grid))
    identity = dict(protocol_sha256=sha(protocol_path), input_sha256=sha(data_path), implementation_sha256=sources)
    expected = {}
    for horizon in (4, 12, 96):
        cutoffs = set()
        for month in ('2018-09-01', '2018-10-01', '2018-11-01'):
            outer_cutoff = pd.Timestamp(month, tz=ZONE) - horizon * DELTA
            cutoffs.add(outer_cutoff)
            cutoffs.update(outer_cutoff - pd.Timedelta(days=6 * i) - horizon * DELTA for i in (3, 2, 1))
        for cutoff in cutoffs:
            for candidate_id, candidate in enumerate(protocol['sarima_candidates']):
                signature = dict(code_version='sarima-causal-v1', protocol_sha256=sha(protocol_path),
                    input_sha256=sha(data_path), implementation_sha256=sources, statsmodels='0.15.0',
                    candidate=candidate, fit_cutoff_exclusive=cutoff.isoformat(),
                    model_kwargs=dict(trend='n', enforce_stationarity=True, enforce_invertibility=True,
                                      simple_differencing=False), optimizer='lbfgs', attempt_maxiter=[200, 500],
                    train_start=grid[0].isoformat())
                key = hashlib.sha256(json.dumps(signature, sort_keys=True).encode()).hexdigest()[:24]
                expected[key] = (horizon, candidate_id, cutoff, signature)
    check('independent_planned_fit_count', len(expected) == 288)
    cache_counts = Counter()
    statuses = Counter()
    retry_count = 0
    caches = {}
    for key, (horizon, candidate_id, cutoff, signature) in expected.items():
        path = OUT / 'fit_cache' / f'{key}.json'
        if not path.exists():
            pending.append(f'precompute:{key}')
            continue
        record = read(path)
        caches[key] = record
        cache_counts[str(horizon)] += 1
        statuses[record['status']] += 1
        train = grid[grid < cutoff]
        check(f'fit:{key}:identity', record['signature'] == signature and record['cache_key'] == key
              and record['candidate_id'] == candidate_id)
        check(f'fit:{key}:training_provenance', record['train_rows'] == len(train)
              and record['finite_train_rows'] == len(train) and record['max_training_label'] == train[-1].isoformat())
        attempts = record['attempts']
        retry_count += len(attempts) > 1
        check(f'fit:{key}:optimizer_policy', [a['maxiter'] for a in attempts] in ([200], [200, 500]))
        if record['status'] == 'converged':
            check(f'fit:{key}:finite_converged', attempts[-1]['converged'] and attempts[-1]['finite']
                  and record['params'] is not None and np.isfinite(record['params']).all())
        else:
            check(f'fit:{key}:documented_rejection', record['status'] == 'rejected'
                  and record['params'] is None and len(attempts) == 2 and not attempts[-1]['converged'])

    bridge_count = 0
    distinct_payloads = 0
    for path in sorted((SECONDARY / 'fit_cache').glob('*.json')):
        source = read(path)
        key = path.stem
        destination = OUT / 'fit_cache' / path.name
        check(f'bridge:{key}:allowed_h96_identity', key in expected and expected[key][0] == 96
              and source['signature'] == expected[key][3])
        if not destination.exists():
            pending.append(f'bridge:{key}')
            continue
        primary = read(destination)
        fields = ('signature', 'cache_key', 'candidate_id', 'status', 'params', 'train_rows',
                  'finite_train_rows', 'max_training_label')
        check(f'bridge:{key}:exact_fit_equivalence', all(source[f] == primary[f] for f in fields))
        distinct_payloads += sha(path) != sha(destination)
        bridge_count += 1
    completed_helper = SECONDARY / 'completed.json'
    if completed_helper.exists():
        helper = read(completed_helper)
        check('helper_completion', helper['complete'] and helper['merged_fits'] == 96 and bridge_count == 96)
    else:
        pending.append('supplemental_h96_completion')
    ledger = read(SECONDARY / 'bridge_ledger.json')
    check('bridge_no_errors', not ledger['errors'])

    h12_directory = ROOT / 'evidence/sarima_parallel_h12'
    h12_bridge_count = 0
    h12_covered_count = 0
    if (h12_directory / 'run_guard.json').exists():
        h12_guard = read(h12_directory / 'run_guard.json')
        check('h12_scheduler_source_bound', h12_guard['helper_sha256'] == sha(h12_directory / 'parallel_h12_helper.py')
              and h12_guard['implementation_sha256'] == sources and h12_guard['holdout_values_parsed'] is False)
        for path in sorted((h12_directory / 'fit_cache').glob('*.json')):
            source = read(path)
            key = path.stem
            destination = OUT / 'fit_cache' / path.name
            check(f'h12_bridge:{key}:allowed_identity', key in expected and expected[key][0] == 12
                  and source['signature'] == expected[key][3])
            if not destination.exists():
                pending.append(f'h12_bridge:{key}')
                continue
            primary = read(destination)
            fields = ('signature', 'cache_key', 'candidate_id', 'status', 'params', 'train_rows',
                      'finite_train_rows', 'max_training_label')
            check(f'h12_bridge:{key}:exact_fit_equivalence', all(source[f] == primary[f] for f in fields))
            h12_bridge_count += 1
        if (h12_directory / 'completed.json').exists():
            h12_completed = read(h12_directory / 'completed.json')
            h12_covered_count = h12_completed['covered_h12_fits']
            expected_h12 = {k for k, v in expected.items() if v[0] == 12}
            check('h12_scheduler_completion', h12_completed['complete'] and h12_covered_count == 96
                  and set(h12_completed['coverage']) == expected_h12
                  and h12_completed['merged_fits'] == h12_bridge_count
                  and all(k in caches for k in expected_h12))
        else:
            pending.append('supplemental_h12_completion')
        if (h12_directory / 'bridge_ledger.json').exists():
            check('h12_bridge_no_errors', not read(h12_directory / 'bridge_ledger.json')['errors'])

    fold_results = []
    final_results = []
    expected_targets = pd.date_range('2018-09-01', '2018-12-01', freq='15min', inclusive='left', tz=ZONE)
    for horizon in (4, 12, 96):
        manifest_path = OUT / f'h{horizon}_honest_manifest.json'
        if not manifest_path.exists():
            pending.append(f'h{horizon}_honest_manifest')
        else:
            manifest = read(manifest_path)
            path = OUT / f'h{horizon}_honest_oof.csv'
            check(f'h{horizon}:honest_manifest', manifest['complete'] and manifest['identity'] == identity
                  and manifest['prediction_sha256'] == sha(path))
            expected_folds = [f'honest_h{horizon}_2018{month}' for month in ('09', '10', '11')]
            check(f'h{horizon}:exact_three_manifest_folds',
                  sorted(item['label'] for item in manifest['results']) == expected_folds)
            frame = pd.read_csv(path)
            target = pd.DatetimeIndex(pd.to_datetime(frame.target_time)).tz_convert(ZONE)
            origin = pd.DatetimeIndex(pd.to_datetime(frame.origin_time)).tz_convert(ZONE)
            check(f'h{horizon}:exact_oof_cohort', len(frame) == 8736 and target.equals(expected_targets)
                  and not target.has_duplicates and frame.eligible.all() and frame.predeclared_cohort.all())
            check(f'h{horizon}:target_origin', origin.equals(target - horizon * DELTA))
            check(f'h{horizon}:actual_values', np.array_equal(frame.y.to_numpy(), actual.reindex(target).to_numpy()))
            check(f'h{horizon}:finite_clipped', np.isfinite(frame[['raw', 'prediction']]).all().all()
                  and np.allclose(frame.prediction, np.clip(frame.raw, 0, 20), atol=1e-13, rtol=1e-13))
            check(f'h{horizon}:past_only_provenance', (pd.to_datetime(frame.fit_label_max_time) < origin).all()
                  and (pd.to_datetime(frame.selection_label_max_time) < origin).all())
            for item in manifest['results']:
                fold = frame.loc[frame.fold == item['label']]
                err = fold.prediction.to_numpy() - fold.y.to_numpy()
                computed = dict(n=len(err), mae_mw=float(np.abs(err).mean()), rmse_mw=float(np.sqrt(np.mean(err**2))),
                    mbe_mw=float(err.mean()), nmae_percent=float(np.abs(err).mean() / 20 * 100))
                check(f'{item["label"]}:recomputed_metrics', all(np.isclose(computed[k], v, atol=1e-12, rtol=1e-12)
                      for k, v in item['scores'].items()))
                fitted = caches[item['fit_cache_key']]
                check(f'{item["label"]}:saved_fit_link', fitted['status'] == 'converged'
                      and (fold.fit_cache_key == item['fit_cache_key']).all()
                      and (fold.selected_candidate_id == item['winner']).all()
                      and (pd.to_datetime(fold.fit_label_max_time) == pd.Timestamp(fitted['max_training_label'])).all())
                selection = read(OUT / f'{item["label"]}_selection.json')
                eligible = [c for c in selection['candidates'] if c['status'] == 'eligible']
                check(f'{item["label"]}:exact_candidate_pool',
                      sorted(c['candidate_id'] for c in selection['candidates']) == list(range(8))
                      and all(len(c['blocks']) == 3 for c in eligible))
                winner = min(eligible, key=lambda r: (r['mean_mae_mw'], r['std_mae_mw'], r['candidate_id']))
                check(f'{item["label"]}:declared_winner', len(selection['candidates']) == 8
                      and winner == selection['winner'] and winner['candidate_id'] == item['winner'])
                fold_results.append(dict(horizon=horizon, fold=item['label'], winner=item['winner'], **computed))
        final_path = OUT / f'h{horizon}_final_manifest.json'
        if not final_path.exists():
            pending.append(f'h{horizon}_final_manifest')
        else:
            manifest = read(final_path)
            selection_path = OUT / f'final_selection_h{horizon}.json'
            final = read(selection_path)
            check(f'h{horizon}:final_manifest', manifest['complete'] and manifest['identity'] == identity
                  and manifest['selection_sha256'] == sha(selection_path))
            cutoff = pd.Timestamp('2018-12-01', tz=ZONE) - horizon * DELTA
            fitted = final['fitted']
            candidate_id = fitted['candidate_id']
            final_signature = dict(next(iter(expected.values()))[3])
            final_signature.update(candidate=protocol['sarima_candidates'][candidate_id],
                                   fit_cutoff_exclusive=cutoff.isoformat())
            final_key = hashlib.sha256(json.dumps(final_signature, sort_keys=True).encode()).hexdigest()[:24]
            final_cache_path = OUT / 'fit_cache' / f'{final_key}.json'
            train = grid[grid < cutoff]
            check(f'h{horizon}:final_exact_frozen_identity', fitted['signature'] == final_signature
                  and fitted['cache_key'] == final_key and final_cache_path.exists()
                  and read(final_cache_path) == fitted)
            check(f'h{horizon}:final_training_provenance', fitted['train_rows'] == len(train)
                  and fitted['finite_train_rows'] == len(train)
                  and fitted['max_training_label'] == train[-1].isoformat())
            check(f'h{horizon}:final_optimizer_policy',
                  [a['maxiter'] for a in fitted['attempts']] in ([200], [200, 500])
                  and fitted['attempts'][-1]['finite'])
            check(f'h{horizon}:final_frozen_before_december', final['fit_cutoff_exclusive'] == cutoff.isoformat()
                  and final['selection_label_max_time'] == (cutoff - DELTA).isoformat()
                  and fitted['max_training_label'] == (cutoff - DELTA).isoformat()
                  and fitted['signature']['fit_cutoff_exclusive'] == cutoff.isoformat())
            check(f'h{horizon}:final_converged', fitted['status'] == 'converged'
                  and fitted['attempts'][-1]['converged'] and np.isfinite(fitted['params']).all())
            eligible = [c for c in final['selection'] if c['status'] == 'eligible']
            check(f'h{horizon}:final_exact_candidate_pool',
                  sorted(c['candidate_id'] for c in final['selection']) == list(range(8))
                  and all(len(c['blocks']) == 3 for c in eligible))
            winner = min(eligible, key=lambda r: (r['mean_mae_mw'], r['std_mae_mw'], r['candidate_id']))
            check(f'h{horizon}:final_declared_winner', len(final['selection']) == 8 and winner == final['winner']
                  and winner['candidate_id'] == fitted['candidate_id'])
            final_results.append(dict(horizon=horizon, candidate_id=fitted['candidate_id'],
                candidate=fitted['signature']['candidate'], cutoff_exclusive=cutoff.isoformat(),
                fit_cache_key=fitted['cache_key'], optimizer_attempts=len(fitted['attempts']),
                fitting_seconds=sum(a['fitting_seconds'] for a in fitted['attempts'])))
    aggregate_path = OUT / 'honest_completed.json'
    if aggregate_path.exists():
        aggregate = read(aggregate_path)
        check('honest_aggregate', aggregate['identity'] == identity
              and aggregate['aggregate_sha256'] == sha(OUT / 'honest_oof_predictions.csv'))
        check('honest_aggregate_fold_consistency', aggregate['fold_count'] == len(fold_results)
              and aggregate['completed_horizons'] == sorted({r['horizon'] for r in fold_results}))
        if aggregate['complete'] or len(fold_results) == 9:
            check('honest_all_nine_folds', aggregate['complete'] and aggregate['fold_count'] == 9
                  and len(fold_results) == 9 and aggregate['completed_horizons'] == [4, 12, 96]
                  and not aggregate['missing_horizons'])
    else:
        pending.append('honest_aggregate')
    if len(fold_results) != 9:
        pending.append(f'honest_fold_cardinality:{len(fold_results)}/9')
    if len(final_results) != 3:
        pending.append(f'final_fit_cardinality:{len(final_results)}/3')
    failures = [c for c in checks if not c['passed']]
    status = 'failed' if failures else ('partial' if pending else 'passed')
    report = dict(status=status, complete=not failures and not pending,
        checked_at_utc=datetime.now(timezone.utc).isoformat(), verifier_sha256=sha(__file__),
        passed_checks=len(checks) - len(failures), failed_checks=len(failures), failures=failures,
        pending=pending, expected_precompute_fits=288, cached_precompute_fits=sum(cache_counts.values()),
        caches_by_horizon=dict(cache_counts), cache_statuses=dict(statuses), retries=retry_count,
        verified_secondary_bridge_fits=bridge_count, equivalent_bridge_records_with_different_timing_payloads=distinct_payloads,
        verified_h12_bridge_fits=h12_bridge_count, h12_scheduler_covered_fit_count=h12_covered_count,
        honest_folds=fold_results, final_fits=final_results, identity=identity,
        holdout_values_parsed=False, checks=checks)
    output = OUT / 'execution_verification_20261013.json'
    temporary = output.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2), encoding='utf-8')
    temporary.replace(output)
    print(json.dumps({k: v for k, v in report.items() if k not in ('checks', 'identity', 'honest_folds', 'final_fits', 'pending')}))
    if failures or require_complete and pending:
        raise SystemExit(1)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--require-complete', action='store_true')
    verify(parser.parse_args().require_complete)
