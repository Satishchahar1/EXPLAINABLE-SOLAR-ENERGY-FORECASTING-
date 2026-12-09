"""M08 development explanations; explicit --run launches expensive work.

Only the hash-guarded development feature engine is a data entry point. Saved
outer models explain their own subsequent month. This is retrospective model
description and predictive reliance, not a causal effect or January result.
"""
from __future__ import annotations
from research_runtime import ROOT, THREADS, atomic_json, model_slot, sha
import argparse
import gc
import hashlib
import itertools
import json
from pathlib import Path
import time
import warnings
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
from feature_engine import build_features, feature_groups, STEP, TIMEZONE
from native_tree_shap import NativeTreeShap, native_predict

OUT = ROOT / 'evidence/development_explanations_v2'
TREE = ROOT / 'evidence/development_models'
FAMILIES = ['ExtraTrees', 'LightGBM', 'CatBoost']
MONTHS = ['2018-09', '2018-10', '2018-11']
SEED = 20261012
MAX_EXPLAIN = 2048
MAX_BACKGROUND = 256
PERMUTATIONS = 20


def stamp(value):
    return pd.Timestamp(value, tz=TIMEZONE)


def fit_ramp_thresholds(frame, cutoff):
    """Realised ramps are diagnostic labels; only permitted daylight labels fit."""
    train = frame.loc[(frame.index < cutoff) & frame.daylight &
                      np.isfinite(frame.realised_ramp_mw)]
    if train.empty:
        raise ValueError('No permitted daylight ramps for thresholds')
    q = train.realised_ramp_mw.quantile([1/3, 2/3], interpolation='linear').to_numpy()
    return {'low_upper_mw': float(q[0]), 'medium_upper_mw': float(q[1]),
            'fit_rows': len(train), 'fit_days': int(train.index.normalize().nunique()),
            'fit_label_max_time': str(train.index.max()), 'cutoff_exclusive': str(cutoff),
            'collapsed_bins': bool(q[0] == q[1]), 'quantile_method': 'linear',
            'fit_scope': 'earlier common-eligible daylight development targets',
            'ramp_definition': 'abs(y_u-y_(u-1)), MW per 15 minutes; evaluation only'}


def strata(frame, threshold):
    r = frame.realised_ramp_mw
    valid = np.isfinite(r)
    low, high = threshold['low_upper_mw'], threshold['medium_upper_mw']
    masks = {'all_hours': np.ones(len(frame), dtype=bool),
             'daylight': frame.daylight.to_numpy(bool),
             'night': ~frame.daylight.to_numpy(bool),
             'ramp_low_all_hours': (valid & (r <= low)).to_numpy(),
             'ramp_medium_all_hours': (valid & (r > low) & (r <= high)).to_numpy(),
             'ramp_high_all_hours': (valid & (r > high)).to_numpy()}
    for name, mask in list(masks.items()):
        if name.startswith('ramp_'):
            masks[name.replace('_all_hours', '_daylight')] = mask & masks['daylight']
    return masks


def sample_positions(n, maximum, seed):
    if n < 1 or maximum < 1:
        raise ValueError('Sampling needs positive row count and maximum')
    return np.sort(np.random.default_rng(seed).choice(n, min(n, maximum), replace=False))


def complete_day_positions(index):
    if not isinstance(index, pd.DatetimeIndex) or str(index.tz) != TIMEZONE:
        raise ValueError('Need target timestamps in Asia/Shanghai')
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError('Need unique ordered target timestamps')
    positions, dates = [], []
    for day in index.normalize().unique():
        loc = np.flatnonzero(index.normalize() == day)
        expected = pd.date_range(day, periods=96, freq=STEP)
        if index[loc].equals(expected):
            positions.extend(loc.tolist())
            dates.append(str(day.date()))
    return np.asarray(positions, dtype=int), dates


def day_permutations(n_days, seed, count=PERMUTATIONS):
    """Nonidentity whole-day permutations; fixed points are allowed by protocol."""
    if n_days < 2:
        raise ValueError('Need at least two complete days to permute')
    rng = np.random.default_rng(seed)
    identity = np.arange(n_days)
    result = []
    while len(result) < count:
        mapping = rng.permutation(n_days)
        if not np.array_equal(mapping, identity):
            result.append(mapping)
    return np.asarray(result)


def permute_day_columns(X, columns, mapping):
    """Recipient day d receives source day mapping[d], same intraday slots."""
    mapping = np.asarray(mapping)
    n_days = len(mapping)
    if len(X) != n_days * 96 or sorted(mapping.tolist()) != list(range(n_days)):
        raise ValueError('Mapping must be a bijection on complete 96-row days')
    positions, dates = complete_day_positions(X.index)
    if len(positions) != len(X) or len(dates) != n_days:
        raise ValueError('Never concatenate incomplete days into fake blocks')
    result = X.copy()
    values = X[columns].to_numpy().reshape(n_days, 96, len(columns))
    result.loc[:, columns] = values[mapping].reshape(len(X), len(columns))
    return result


def permutation_units(features):
    """Primary named predictors with jointly coupled circular encodings."""
    features = list(features)
    units, used = [], set()
    for feature in features:
        if feature in used:
            continue
        pair = feature.replace('_sin', '_cos', 1) if '_sin' in feature else (
            feature.replace('_cos', '_sin', 1) if '_cos' in feature else None)
        columns = [feature, pair] if pair in features else [feature]
        if pair in features:
            columns.sort(key=features.index)
        used.update(columns)
        units.append({'name': ' + '.join(columns), 'columns': columns, 'scope': 'primary'})
    physical = ['power', 'lmd_totalirrad', 'lmd_diffuseirrad', 'lmd_temperature',
                'lmd_pressure', 'lmd_windspeed', 'lmd_winddirection']
    for variable in physical:
        columns = [x for x in features if x.startswith(variable + '_')]
        if columns:
            units.append({'name': variable + '_all_lags_and_rolls', 'columns': columns,
                          'scope': 'physical_family_sensitivity'})
    return units


def cohort_counts(frame, mask):
    part = frame.iloc[np.flatnonzero(mask)]
    n, days = len(part), int(part.index.normalize().nunique())
    return {'rows': n, 'represented_days': days,
            'daylight_rows': int(part.daylight.sum()), 'night_rows': int((~part.daylight).sum()),
            'ranking_status': 'adequate_for_descriptive_ranking' if n >= 30 and days >= 5
                              else 'insufficient_for_stable_ranking'}


def shap_rankings(frame, values, features, threshold):
    values = np.asarray(values, dtype=float)
    if values.shape != (len(frame), len(features)) or not np.isfinite(values).all():
        raise ValueError('SHAP matrix does not match finite explained cohort/schema')
    groups = {'F1': set(feature_groups['F1']),
              'F2_increment': set(feature_groups['F2']) - set(feature_groups['F1']),
              'F3_increment': set(feature_groups['F3']) - set(feature_groups['F2'])}
    records = {}
    for name, mask in strata(frame, threshold).items():
        counts = cohort_counts(frame, mask)
        if counts['rows']:
            importance = np.abs(values[mask]).mean(axis=0)
            ranks = rankdata(-importance, method='average')
            by_feature = {f: {'mean_abs_shap_mw': float(v), 'rank': float(r)}
                          for f, v, r in zip(features, importance, ranks)}
            aggregates = {g: {'features': [f for f in features if f in members],
                              'sum_feature_mean_abs_shap_mw': float(sum(v for f, v in
                                  zip(features, importance) if f in members))}
                          for g, members in groups.items()}
        else:
            by_feature, aggregates = {}, {}
        records[name] = dict(counts, features=by_feature, incremental_groups=aggregates)
    return records


def compare_rankings(left, right, value_key='mean_abs_shap_mw'):
    lf, rf = left['features'], right['features']
    common = sorted(set(lf) & set(rf))
    result = {'common_features': common, 'excluded_left': sorted(set(lf)-set(rf)),
              'excluded_right': sorted(set(rf)-set(lf)), 'n_common': len(common)}
    if (left['ranking_status'].startswith('insufficient') or
            right['ranking_status'].startswith('insufficient') or len(common) < 2):
        return dict(result, status='insufficient_for_stable_comparison', spearman=None,
                    top_k=None, top_k_overlap=None)
    a, b = [[side[f][value_key] for f in common] for side in (lf, rf)]
    ra, rb = rankdata(-np.asarray(a), method='average'), rankdata(-np.asarray(b), method='average')
    corr = None if np.ptp(ra) == 0 or np.ptp(rb) == 0 else float(spearmanr(ra, rb).statistic)
    k = min(10, len(common))
    # Alphabetical tie-breaking only determines a fixed-size top-k set; ranks retain average ties.
    tops = [set(sorted(common, key=lambda f: (-side[f][value_key], f))[:k]) for side in (lf, rf)]
    overlap = len(tops[0] & tops[1])
    return dict(result, status='descriptive', spearman=corr, top_k=k,
                top_k_overlap=overlap, top_k_overlap_fraction=overlap/k,
                top_k_tie_rule='alphabetical within tied values; Spearman uses average ties')


def additive_check(values, base, raw, atol=1e-5, rtol=1e-5):
    raw, values = np.asarray(raw), np.asarray(values)
    reconstructed = np.asarray(base) + values.sum(axis=1)
    if reconstructed.shape != raw.shape or not np.isfinite(reconstructed).all():
        raise ValueError('Invalid raw SHAP reconstruction')
    error = np.abs(reconstructed - raw)
    passed = bool(np.allclose(reconstructed, raw, atol=atol, rtol=rtol))
    if not passed:
        raise ValueError(f'SHAP raw additivity failed: max error {error.max()}')
    return {'passed': passed, 'max_abs_error_mw': float(error.max()),
            'mean_abs_error_mw': float(error.mean()), 'atol': atol, 'rtol': rtol,
            'explained_quantity': 'unrestricted model forecast MW; before capacity clipping'}


def permutation_scores(frame, X, predict, units, mappings, threshold, max_prediction_rows=65536):
    """Pure evaluator: caller wraps real predictor calls in the shared model slot."""
    if not frame.index.equals(X.index):
        raise ValueError('Predictors and labels must share exact target rows')
    if max_prediction_rows < len(frame):
        raise ValueError('Prediction batch cap must accommodate at least one complete cohort')
    positions, dates = complete_day_positions(X.index)
    if len(positions) != len(X):
        raise ValueError('Permutation cohort includes incomplete days')
    mappings = np.asarray(mappings)
    if mappings.ndim != 2 or mappings.shape[1] != len(dates):
        raise ValueError('Mappings disagree with complete-day cohort')
    identity = np.arange(len(dates))
    if any(not np.array_equal(np.sort(p), identity) or np.array_equal(p, identity) for p in mappings):
        raise ValueError('Every mapping must be a nonidentity day bijection')
    def predicted(candidate):
        p = np.asarray(predict(candidate), dtype=float)
        if p.shape != (len(candidate),) or not np.isfinite(p).all():
            raise ValueError('Invalid permutation prediction coverage')
        return np.clip(p, 0, 20)
    y = frame.y.to_numpy()
    base_error = np.abs(predicted(X) - y)
    masks = strata(frame, threshold)
    records = []
    for unit in units:
        # Batch entire perturbed cohorts without changing a day map or row order.
        # This cuts thread-pool startup overhead while keeping transient arrays bounded.
        copies_per_batch = max(1, max_prediction_rows // len(frame))
        columns = [X.columns.get_loc(c) for c in unit['columns']]
        original = X.to_numpy()
        days = original.reshape(len(dates), 96, len(X.columns))
        errors = []
        for start in range(0, len(mappings), copies_per_batch):
            chunk = mappings[start:start+copies_per_batch]
            candidate = np.tile(original, (len(chunk), 1))
            for i, mapping in enumerate(chunk):
                destination = candidate[i*len(X):(i+1)*len(X)]
                destination[:, columns] = days[mapping].reshape(original.shape)[:, columns]
            forecast = predicted(pd.DataFrame(candidate, columns=X.columns)).reshape(len(chunk), len(frame))
            errors.extend(np.abs(forecast-y))
        errors = np.asarray(errors)
        for name, mask in masks.items():
            counts = cohort_counts(frame, mask)
            base = float(base_error[mask].mean()) if counts['rows'] else None
            deltas = errors[:, mask].mean(axis=1)-base if counts['rows'] else np.array([])
            records.append(dict(unit, stratum=name, **counts, baseline_mae_mw=base,
                mean_delta_mae_mw=float(deltas.mean()) if len(deltas) else None,
                std_delta_mae_mw=float(deltas.std(ddof=1)) if len(deltas)>1 else None,
                p05_delta_mae_mw=float(np.quantile(deltas, .05)) if len(deltas) else None,
                p95_delta_mae_mw=float(np.quantile(deltas, .95)) if len(deltas) else None,
                delta_mae_replicates_mw=deltas.tolist()))
    return records


def strongest_tree(predictions, cutoff):
    """M02: final family choice cannot inspect the last h November targets."""
    if set(predictions) != set(FAMILIES):
        raise ValueError('All three tree families are required before selection')
    scores, descriptive = {}, {}
    reference = next(iter(predictions.values()))
    for family in FAMILIES:
        f = predictions[family]
        if not f.index.equals(reference.index) or not np.array_equal(f.y, reference.y):
            raise ValueError('Families must share the same target cohort and labels')
        if not np.isfinite(f[['y', 'prediction']].to_numpy()).all():
            raise ValueError('Finite complete predictions required')
        if set(f.index.strftime('%Y-%m')) != set(MONTHS):
            raise ValueError('All three development months required')
        def month_scores(v):
            return {m: float(np.abs(g.prediction-g.y).mean())
                    for m, g in v.groupby(v.index.strftime('%Y-%m'))}
        descriptive[family] = month_scores(f)
        scores[family] = month_scores(f.loc[f.index < cutoff])
        if set(scores[family]) != set(MONTHS):
            raise ValueError('Purged selection still requires all three months')
    means = {f: float(np.mean(list(v.values()))) for f, v in scores.items()}
    chosen = min(FAMILIES, key=lambda f: (means[f], FAMILIES.index(f)))
    return {'family': chosen, 'selection_cutoff_exclusive': str(cutoff),
            'selection_label_max_time': str(reference.loc[reference.index<cutoff].index.max()),
            'monthly_mae_for_selection': scores, 'mean_monthly_mae_for_selection': means,
            'full_month_mae_descriptive': descriptive,
            'scope': 'Retrospective development family selection; no independent test claim'}


def current_sources():
    paths = [Path(__file__), ROOT/'research/native_tree_shap.py', ROOT/'research/feature_engine.py',
             ROOT/'research/research_runtime.py', ROOT/'research/requirements.lock.txt',
             ROOT/'protocol/protocol.json', ROOT/'data/development/station01_aug_nov2018_grid.csv']
    return {str(p.relative_to(ROOT)): sha(p) for p in paths}


def require_adapter_review(out):
    """The prototype review does not release changed adapter/runner code."""
    path = Path(out)/'adapter_independent_review_20261013.json'
    review = json.loads(path.read_text(encoding='utf-8'))
    if (review.get('status') != 'passed' or
            review.get('adapter_sha256') != sha(ROOT/'research/native_tree_shap.py') or
            review.get('runner_sha256') != sha(__file__)):
        raise ValueError('Independent adapter/integration review is absent or stale')
    return path


def prepare(out=OUT):
    """Lightweight real-data threshold calculation; does not load/fit any model."""
    thresholds = {}
    for h in (4, 12, 96):
        frame = build_features(h)
        thresholds[str(h)] = {m: fit_ramp_thresholds(frame, stamp(m+'-01')-h*STEP)
                              for m in MONTHS}
        thresholds[str(h)]['final'] = fit_ramp_thresholds(frame, stamp('2018-12-01')-h*STEP)
    atomic_json(Path(out)/'ramp_thresholds.json', thresholds)
    atomic_json(Path(out)/'preparation_manifest.json', {
        'status': 'thresholds_computed_explanations_not_run', 'source_hashes': current_sources(),
        'thresholds_sha256': sha(Path(out)/'ramp_thresholds.json'),
        'calibration_outcomes_read': False, 'january_outcomes_read': False,
        'timestamp_assumption': 'Completed observation at timestamp, zero telemetry delay; native delivery semantics unverified.',
        'settings': {'explanation_seed': '20261012+h', 'maximum_explained_rows': MAX_EXPLAIN,
                     'maximum_earlier_background_rows': MAX_BACKGROUND, 'day_permutations': PERMUTATIONS},
        'limits': 'Numeric ramp boundaries only. No actual SHAP or permutation results yet.'})
    return thresholds


def _safe_child(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError('Evidence reference escapes thesis folder')
    return path


def read_tree_evidence(h, frame, tree=TREE):
    manifest = json.loads((tree/'run_manifest.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Tree run must finish before explanations; no partial winner selection')
    for relative, expected in manifest['source_hashes'].items():
        if sha(_safe_child(ROOT, relative)) != expected:
            raise ValueError('Tree source provenance no longer matches: '+relative)
    predicted, selections, hashes = {}, {}, {str((tree/'run_manifest.json').relative_to(ROOT)): sha(tree/'run_manifest.json')}
    expected = frame.loc[frame.index >= stamp('2018-09-01')]
    for family in FAMILIES:
        csv = tree/f'{family}_h{h}_honest_oof.csv'
        js = tree/f'{family}_h{h}_nested_selection.json'
        for path in (csv, js):
            rel = str(path.relative_to(ROOT))
            hashes[rel] = sha(path)
            if hashes[rel] != manifest['output_hashes'].get(rel):
                raise ValueError('Changed/unrecorded completed tree artifact: '+rel)
        f = pd.read_csv(csv)
        f.index = pd.DatetimeIndex(pd.to_datetime(f.target_time, utc=True)).tz_convert(TIMEZONE)
        if not f.index.equals(expected.index):
            raise ValueError('Tree OOF does not cover exact common eligible development cohort')
        np.testing.assert_allclose(f.y, expected.y, rtol=0, atol=1e-12)
        for col in ('fit_label_max_time', 'selection_label_max_time'):
            if not (pd.to_datetime(f[col], utc=True)<pd.to_datetime(f.origin_time, utc=True)).all():
                raise ValueError('Tree OOF information cutoff violated')
        if not np.allclose(f.prediction, np.clip(f.raw, 0, 20), atol=1e-12, rtol=0):
            raise ValueError('Tree clipped predictions disagree with raw outputs')
        predicted[family] = f
        records = json.loads(js.read_text())
        if [r['fold'] for r in records] != MONTHS:
            raise ValueError('Need exactly three saved outer fold records')
        selections[family] = records
    return strongest_tree(predicted, stamp('2018-12-01')-h*STEP), selections, predicted, hashes


def validate_outer_record(record, frame, h, family, month):
    result = record['outer_result']
    b = stamp(month+'-01')
    e = b + pd.offsets.MonthBegin(1)
    cutoff = b-h*STEP
    train, valid = frame.loc[frame.index<cutoff], frame.loc[(frame.index>=b)&(frame.index<e)]
    features = feature_groups[record['group']]
    expected = {'family': family, 'h': h, 'group': record['group'], 'status': 'ok',
                'train_rows': len(train), 'validation_rows': len(valid), 'features': features}
    if any(result[k] != value for k, value in expected.items()):
        raise ValueError('Saved outer model differs from intended schema/cohort')
    if pd.Timestamp(result['fit_cutoff_exclusive']) != cutoff or pd.Timestamp(result['fit_label_max_time']) != train.index.max():
        raise ValueError('Saved outer fit cutoff does not match prior training labels')
    if train.index.max() >= valid.origin_time.min():
        raise ValueError('Outer model training was not available at earliest origin')
    path = _safe_child(ROOT, result['model_path'])
    if path.name != f'{family}_h{h}_{month}_oof.joblib' or sha(path) != result['model_sha256']:
        raise ValueError('Saved model filename/hash does not identify the prior-fitted outer model')
    return train, valid, features, path


def explain_one(h, family, record, frame, threshold, observed, out):
    """Actual heavy work; invoked only by explicit --run after coordinated release."""
    import joblib
    import shap
    month = record['fold']
    train, valid, features, model_path = validate_outer_record(record, frame, h, family, month)
    folder = out/f'h{h}_{month}'
    folder.mkdir(parents=True, exist_ok=True)
    sample = valid.iloc[sample_positions(len(valid), MAX_EXPLAIN, SEED+h)]
    background = train.iloc[sample_positions(len(train), MAX_BACKGROUND, SEED+h)]
    complete_positions, dates = complete_day_positions(valid.index)
    complete = valid.iloc[complete_positions]
    mappings = day_permutations(len(dates), SEED+h+int(month[-2:]))
    plan = {'family': family, 'horizon_steps': h, 'fold': month, 'features': features,
            'implementation_source_hashes': current_sources(),
            'adapter': 'native_branch_rank_v1',
            'group': record['group'], 'config': record['outer_result']['config'],
            'model_sha256': sha(model_path), 'model_path': str(model_path.relative_to(ROOT)),
            'sample_target_ids': sample.index.astype(str).tolist(),
            'background_target_ids': background.index.astype(str).tolist(),
            'thresholds': threshold, 'complete_local_days': dates,
            'complete_day_rows': len(complete), 'excluded_incomplete_day_rows': len(valid)-len(complete),
            'day_permutations_source_day_indices': mappings.tolist(),
            'unique_day_permutations': len(np.unique(mappings, axis=0)),
            'scope': 'Retrospective descriptive outer-model analysis; realised ramp labels are evaluation only.'}
    # Resume only complete, hash-verified partitions with the identical planned cohort.
    saved_result, saved_plan = folder/'result.json', folder/'plan.json'
    if saved_result.exists() and saved_plan.exists():
        previous = json.loads(saved_result.read_text())
        if (json.loads(saved_plan.read_text()) == plan and previous.get('status') == 'complete'
                and all((folder/name).exists() and sha(folder/name)==value
                        for name, value in previous.get('artifacts', {}).items())
                and {'shap_values.npz', 'shap_rankings.json', 'blocked_permutation.json', 'plan.json', 'adapter_validation.json'}
                    <= set(previous.get('artifacts', {}))):
            return (json.loads((folder/'shap_rankings.json').read_text()),
                    json.loads((folder/'blocked_permutation.json').read_text()))
    atomic_json(folder/'plan.json', plan)
    started = time.perf_counter()
    with model_slot('SHAP '+family+f' h{h} {month}'):
        model = joblib.load(model_path)
        # Persisted workers are explicit for sklearn/CatBoost; bound SHAP's native pools too.
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=THREADS, user_api='openmp'), warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            raw = np.asarray(native_predict(model, family, sample[features]), dtype=float)
            np.testing.assert_allclose(raw, observed.loc[sample.index, 'raw'], atol=1e-10, rtol=1e-10)
            explainer = NativeTreeShap(model, family, background[features], features)
            equivalence = [
                explainer.verify_equivalence(train[features], 'entire_permitted_earlier_training'),
                explainer.verify_equivalence(valid[features], 'entire_outer_month'),
                explainer.verify_mixed_coalitions(background[features], valid[features], SEED+h)]
            atomic_json(folder/'adapter_validation.json', {'status': 'passed',
                'metadata': explainer.metadata, 'equivalence_checks': equivalence,
                'adapter_sha256': sha(ROOT/'research/native_tree_shap.py'),
                'scope': 'Exact representation of fitted native finite-numeric model; no refit or statistical-method change.'})
            arrays = []
            for start in range(0, len(sample), 128):
                arrays.append(explainer.shap_values(sample[features].iloc[start:start+128]))
                atomic_json(out/'progress.json', {'phase': 'SHAP', 'horizon': h, 'month': month,
                    'explained_rows': min(start+128, len(sample)), 'total_rows': len(sample)})
            values = np.concatenate(arrays)
            base = np.full(len(sample), explainer.expected_value)
            check = additive_check(values, base, raw)
            shap_warnings = sorted(set(str(w.message) for w in caught))
    np.savez_compressed(folder/'shap_values.npz', values=values, base_values=base, raw=raw,
                        features=np.asarray(features), target_ids=sample.index.astype(str).to_numpy(dtype=str),
                        feature_values=sample[features].to_numpy())
    ranks = shap_rankings(sample, values, features, threshold)
    atomic_json(folder/'shap_rankings.json', ranks)
    # One lock per feature unit permits other research processes to progress between units.
    permutation = []
    for i, unit in enumerate(permutation_units(features)):
        with model_slot('permutation '+family+f' h{h} {month} {i}'):
            result = permutation_scores(complete, complete[features],
                lambda values: native_predict(model, family, values), [unit], mappings, threshold)
        permutation.extend(result)
        atomic_json(out/'progress.json', {'phase': 'blocked_permutation', 'horizon': h, 'month': month,
                    'units_done': i+1, 'units_total': len(permutation_units(features))})
    atomic_json(folder/'blocked_permutation.json', permutation)
    atomic_json(folder/'result.json', {'status': 'complete', 'additivity': check,
        'raw_clip_count_uniform_sample': int(((raw<0)|(raw>20)).sum()), 'explained_rows': len(sample),
        'background_rows': len(background), 'shap_warnings': shap_warnings,
        'seconds': time.perf_counter()-started, 'shap_version': shap.__version__,
        'limits': 'Interventional SHAP and permutation measure model attribution/reliance, not causality. Correlated lags may dilute individual importance.',
        'artifacts': {p.name: sha(p) for p in folder.iterdir() if p.name!='result.json'}})
    del model, explainer
    gc.collect()
    return ranks, permutation


def run(out=OUT):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    review_path = require_adapter_review(out)
    datasets, evidence, hashes = {}, {}, current_sources()
    for h in (4, 12, 96):
        datasets[h] = build_features(h)
        choice, records, predictions, sources = read_tree_evidence(h, datasets[h])
        evidence[h] = (choice, records, predictions)
        hashes.update(sources)
        for record in records[choice['family']]:
            result = record['outer_result']
            hashes[result['model_path']] = result['model_sha256']
    signature = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()
    manifest_path = out/'run_manifest.json'
    if manifest_path.exists() and json.loads(manifest_path.read_text())['source_signature'] != signature:
        raise ValueError('Explanation source change: choose a new output folder')
    thresholds = prepare(out)
    manifest = {'status': 'running', 'source_signature': signature, 'source_hashes': hashes,
                'adapter_review_path': str(review_path.relative_to(ROOT)),
                'adapter_review_sha256': sha(review_path),
                'calibration_outcomes_read': False, 'january_outcomes_read': False,
                'started_utc': str(pd.Timestamp.now(tz='UTC'))}
    atomic_json(manifest_path, manifest)
    atomic_json(out/'model_choices.json', {h: e[0] for h, e in evidence.items()})
    stability = []
    for h in (4, 12, 96):
        choice, records, predictions = evidence[h]
        family = choice['family']
        ranks, permutations = {}, {}
        for record in records[family]:
            month = record['fold']
            ranks[month], permutations[month] = explain_one(h, family, record, datasets[h],
                thresholds[str(h)][month], predictions[family], out)
        for left, right in itertools.combinations(MONTHS, 2):
            for condition in ranks[left]:
                stability.append({'horizon_steps': h, 'family': family, 'left_month': left,
                    'right_month': right, 'stratum': condition, 'method': 'SHAP',
                    **compare_rankings(ranks[left][condition], ranks[right][condition])})
            for scope in ('primary', 'physical_family_sensitivity'):
                for condition in ranks[left]:
                    def compact(month):
                        rows = [r for r in permutations[month] if r['scope']==scope and r['stratum']==condition]
                        return {'features': {r['name']: {'mean_delta_mae_mw': r['mean_delta_mae_mw']}
                                             for r in rows if r['mean_delta_mae_mw'] is not None},
                                'ranking_status': rows[0]['ranking_status'] if rows else 'insufficient'}
                    stability.append({'horizon_steps': h, 'family': family, 'left_month': left,
                        'right_month': right, 'stratum': condition, 'method': 'blocked_permutation',
                        'unit_scope': scope, **compare_rankings(compact(left), compact(right), 'mean_delta_mae_mw')})
    atomic_json(out/'ranking_stability.json', stability)
    manifest.update(status='complete', finished_utc=str(pd.Timestamp.now(tz='UTC')),
        artifact_hashes={str(p.relative_to(out)): sha(p) for p in out.rglob('*')
                        if p.is_file() and p.name not in ('run_manifest.json', 'progress.json')})
    atomic_json(manifest_path, manifest)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--prepare-only', action='store_true')
    mode.add_argument('--run', action='store_true')
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    if args.prepare_only:
        prepare(args.out)
        print('Thresholds prepared; no models loaded or explanations executed.')
    else:
        run(args.out)
