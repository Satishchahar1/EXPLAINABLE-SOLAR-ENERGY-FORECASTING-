"""Synthetic invariants for M08; never reads December/January observations."""
import json
import numpy as np
import pandas as pd
import pytest
from explanation_runner import (TIMEZONE, STEP, FAMILIES, fit_ramp_thresholds, strata,
    sample_positions, complete_day_positions, day_permutations, permute_day_columns,
    permutation_units, shap_rankings, compare_rankings, additive_check,
    permutation_scores, strongest_tree, feature_groups, read_tree_evidence,
    validate_outer_record)
from explanation_runner import require_adapter_review, ROOT
from research_runtime import sha


def synthetic(days=6):
    index = pd.date_range('2018-09-01', periods=96*days, freq=STEP, tz=TIMEZONE)
    n = len(index)
    return pd.DataFrame({'y': np.repeat(np.arange(days), 96).astype(float),
        'daylight': (index.hour >= 6) & (index.hour < 18),
        'realised_ramp_mw': np.arange(n, dtype=float)/n,
        'origin_time': index-4*STEP}, index=index)


def test_thresholds_cannot_see_future_or_night_values():
    frame = synthetic()
    cutoff = frame.index[96*3]
    first = fit_ramp_thresholds(frame, cutoff)
    changed = frame.copy()
    changed.loc[(changed.index>=cutoff)|(~changed.daylight), 'realised_ramp_mw'] = 1e9
    assert fit_ramp_thresholds(changed, cutoff) == first
    assert pd.Timestamp(first['fit_label_max_time']) < cutoff
    earlier = frame.loc[(frame.index<cutoff)&frame.daylight, 'realised_ramp_mw']
    assert first['low_upper_mw'] == earlier.quantile(1/3, interpolation='linear')
    assert first['medium_upper_mw'] == earlier.quantile(2/3, interpolation='linear')


def test_collapsed_bins_report_empty_medium_without_forcing_balance():
    frame = synthetic()
    frame['realised_ramp_mw'] = 0.
    record = fit_ramp_thresholds(frame, frame.index[-1])
    assert record['collapsed_bins']
    masks = strata(frame, record)
    assert masks['ramp_low_all_hours'].all()
    assert not masks['ramp_medium_all_hours'].any()
    assert not masks['ramp_high_all_hours'].any()


def test_strata_boundaries_and_missing_ramp():
    frame = synthetic().iloc[:5].copy()
    frame['realised_ramp_mw'] = [0, 1, 2, 3, np.nan]
    masks = strata(frame, {'low_upper_mw':1., 'medium_upper_mw':2.})
    assert masks['ramp_low_all_hours'].tolist() == [True, True, False, False, False]
    assert masks['ramp_medium_all_hours'].tolist() == [False, False, True, False, False]
    assert masks['ramp_high_all_hours'].tolist() == [False, False, False, True, False]


def test_uniform_sample_reproducible_unique_and_all_when_small():
    selected = sample_positions(3000, 2048, 20261016)
    np.testing.assert_array_equal(selected, sample_positions(3000, 2048, 20261016))
    assert len(np.unique(selected)) == 2048
    assert np.all(np.diff(selected)>0)
    np.testing.assert_array_equal(sample_positions(50, 2048, 1), np.arange(50))
    assert not np.array_equal(selected, sample_positions(3000, 2048, 20261024))


def test_complete_days_excludes_partial_day_without_stitching():
    frame = synthetic(3).drop(synthetic(3).index[99])
    positions, days = complete_day_positions(frame.index)
    assert days == ['2018-09-01', '2018-09-03']
    assert len(positions) == 192
    assert not (frame.index[positions].day == 2).any()
    # Two half-days have 96 rows but do not form one complete local day.
    fragments = synthetic(2).iloc[list(range(48))+list(range(96,144))]
    assert len(complete_day_positions(fragments.index)[0]) == 0


def test_duplicate_and_wrong_timezone_rejected():
    index = synthetic().index
    with pytest.raises(ValueError):
        complete_day_positions(index.append(index[:1]))
    with pytest.raises(ValueError):
        complete_day_positions(index.tz_convert('UTC'))


def test_day_permutations_reproducible_nonidentity_bijections():
    mappings = day_permutations(6, 20261016)
    assert mappings.shape == (20, 6)
    for p in mappings:
        assert sorted(p) == list(range(6))
        assert not np.array_equal(p, np.arange(6))
    np.testing.assert_array_equal(mappings, day_permutations(6, 20261016))
    with pytest.raises(ValueError):
        day_permutations(1, 3)


def test_permutation_preserves_slots_and_unpermuted_columns():
    frame = synthetic(3)
    X = pd.DataFrame({'a':np.arange(len(frame)), 'b':np.arange(len(frame))+1,
                      'untouched':frame.y}, index=frame.index)
    result = permute_day_columns(X, ['a', 'b'], [2, 0, 1])
    assert result.index.equals(X.index)
    pd.testing.assert_series_equal(result.untouched, X.untouched)
    np.testing.assert_array_equal(result.a.iloc[:96], X.a.iloc[192:])
    np.testing.assert_array_equal(result.b-result.a, np.ones(len(X)))
    pd.testing.assert_series_equal(X.a, pd.Series(np.arange(len(X)), index=X.index, name='a'))


def test_permutation_rejects_duplicate_mapping_or_fabricated_day():
    X = synthetic(2)[['y']]
    with pytest.raises(ValueError):
        permute_day_columns(X, ['y'], [1,1])
    fake = X.iloc[list(range(48))+list(range(96,144))]
    with pytest.raises(ValueError):
        permute_day_columns(fake, ['y'], [0])


def test_joint_sincos_units_and_complete_physical_lag_families():
    features = feature_groups['F3']
    units = permutation_units(features)
    primary = [u for u in units if u['scope']=='primary']
    flattened = [f for u in primary for f in u['columns']]
    assert sorted(flattened) == sorted(features)
    assert len(flattened) == len(set(flattened))
    for unit in primary:
        if any('_sin' in x or '_cos' in x for x in unit['columns']):
            assert len(unit['columns']) == 2
    wind = next(u for u in units if u['name']=='lmd_winddirection_all_lags_and_rolls')
    assert len(wind['columns']) == 12
    power = next(u for u in units if u['name']=='power_all_lags_and_rolls')
    assert len(power['columns']) == 14


def test_shap_average_ties_and_incremental_groups_no_double_count():
    frame = synthetic()
    features = feature_groups['F3']
    values = np.ones((len(frame), len(features)))
    report = shap_rankings(frame, values, features, {'low_upper_mw':.3,'medium_upper_mw':.6})
    overall = report['all_hours']
    assert overall['ranking_status'] == 'adequate_for_descriptive_ranking'
    assert {r['rank'] for r in overall['features'].values()} == {32.}
    assert sum(g['sum_feature_mean_abs_shap_mw'] for g in overall['incremental_groups'].values()) == 63.
    assert [len(g['features']) for g in overall['incremental_groups'].values()] == [7,14,42]


@pytest.mark.parametrize('rows,days', [(29,6),(96*4,4)])
def test_small_stratum_rankings_marked_insufficient(rows, days):
    frame = synthetic(days).iloc[:rows]
    result = shap_rankings(frame, np.ones((len(frame),1)), ['power_lag_1'],
                           {'low_upper_mw':.3,'medium_upper_mw':.6})
    assert result['all_hours']['ranking_status'] == 'insufficient_for_stable_ranking'


def test_stability_uses_common_features_and_average_ties():
    def ranks(data):
        return {'ranking_status':'adequate_for_descriptive_ranking',
                'features':{k:{'mean_abs_shap_mw':v} for k,v in data.items()}}
    left = ranks({'a':5,'b':5,'c':1,'left_only':20})
    right = ranks({'a':5,'b':5,'c':1,'right_only':50})
    result = compare_rankings(left,right)
    assert result['excluded_left']==['left_only']
    assert result['excluded_right']==['right_only']
    assert result['spearman']==1.
    assert result['top_k']==3 and result['top_k_overlap']==3
    assert compare_rankings(ranks({'a':1,'b':1}),ranks({'a':2,'b':2}))['spearman'] is None


def test_additivity_requires_raw_predictions_not_capacity_clipped():
    values = np.array([[8.,15.],[-2.,-3.]])
    raw = np.array([24.,-4.])
    assert additive_check(values, np.ones(2), raw)['passed']
    with pytest.raises(ValueError, match='additivity'):
        additive_check(values, np.ones(2), np.clip(raw,0,20))


def test_permutation_baseline_recomputed_on_supplied_complete_day_subset():
    frame = synthetic(6)
    X = pd.DataFrame({'signal': frame.y, 'irrelevant': np.zeros(len(frame))}, index=frame.index)
    units = [{'name':'signal','columns':['signal'],'scope':'primary'},
             {'name':'irrelevant','columns':['irrelevant'],'scope':'primary'}]
    results = permutation_scores(frame, X, lambda f:f.signal.to_numpy(), units,
        day_permutations(6,6), {'low_upper_mw':.3,'medium_upper_mw':.6})
    byname = {r['name']:r for r in results if r['stratum']=='all_hours'}
    assert byname['signal']['baseline_mae_mw']==0
    assert byname['signal']['mean_delta_mae_mw']>0
    assert byname['irrelevant']['mean_delta_mae_mw']==0
    assert len(byname['signal']['delta_mae_replicates_mw'])==20
    assert byname['signal']['rows']==576


def test_batched_permutations_equal_sequential_predictions_and_bound_calls():
    frame = synthetic(6)
    X = pd.DataFrame({'signal':frame.y,'other':np.arange(len(frame))/1000},index=frame.index)
    units = [{'name':'signal','columns':['signal'],'scope':'primary'}]
    mapping = day_permutations(6,11)
    threshold = {'low_upper_mw':.3,'medium_upper_mw':.6}
    calls = []
    def predict(v):
        calls.append(len(v))
        return v.signal.to_numpy()+v.other.to_numpy()
    batched = permutation_scores(frame,X,predict,units,mapping,threshold)
    assert len(calls)==2  # one baseline + all20 perturbed cohorts in one bounded batch
    assert max(calls)<=65536
    sequential = permutation_scores(frame,X,predict,units,mapping,threshold,max_prediction_rows=len(frame))
    assert batched==sequential


def test_family_selection_cannot_see_late_november_target_labels():
    ids = pd.DatetimeIndex([pd.Timestamp(x,tz=TIMEZONE) for x in
        ['2018-09-05','2018-10-05','2018-11-05','2018-11-30']])
    cutoff = pd.Timestamp('2018-11-30',tz=TIMEZONE)
    frames = {name:pd.DataFrame({'y':np.zeros(4), 'prediction':[i+1.]*3+[1e6 if i==0 else 0.]}, index=ids)
              for i,name in enumerate(FAMILIES)}
    result = strongest_tree(frames,cutoff)
    assert result['family']=='ExtraTrees'
    assert result['mean_monthly_mae_for_selection']['ExtraTrees']==1.
    assert result['full_month_mae_descriptive']['ExtraTrees']['2018-11']>1e5
    assert pd.Timestamp(result['selection_label_max_time'])<cutoff
    frames['ExtraTrees'].loc[ids[-1], 'prediction'] = -1e9
    assert strongest_tree(frames,cutoff)['family']=='ExtraTrees'


def test_family_selection_exact_ties_use_frozen_order_and_missing_family_fails():
    ids = pd.DatetimeIndex([pd.Timestamp(x,tz=TIMEZONE) for x in ['2018-09-05','2018-10-05','2018-11-05']])
    predictions = {f:pd.DataFrame({'y':[1.,2.,3.],'prediction':[1.,2.,3.]},index=ids) for f in FAMILIES}
    cutoff = pd.Timestamp('2018-11-30',tz=TIMEZONE)
    assert strongest_tree(predictions,cutoff)['family']=='ExtraTrees'
    del predictions['CatBoost']
    with pytest.raises(ValueError):
        strongest_tree(predictions,cutoff)


def test_tree_partial_run_is_not_ready_for_winner_selection(tmp_path):
    (tmp_path/'run_manifest.json').write_text(json.dumps({'status':'running'}))
    with pytest.raises(ValueError,match='must finish'):
        read_tree_evidence(4,synthetic(),tree=tmp_path)


def test_outer_record_must_match_earliest_origin_cutoff():
    frame = synthetic(6)
    record = {'group':'F1','outer_result':{'family':'ExtraTrees','h':4,'group':'F1','status':'ok',
        'train_rows':999,'validation_rows':len(frame),'features':feature_groups['F1']}}
    with pytest.raises(ValueError,match='schema/cohort'):
        validate_outer_record(record,frame,4,'ExtraTrees','2018-09')


def test_native_adapter_review_gate_rejects_stale_source_or_failed_review(tmp_path):
    path=tmp_path/'adapter_independent_review_20261013.json'
    record={'status':'passed','adapter_sha256':sha(ROOT/'research/native_tree_shap.py'),
            'runner_sha256':sha(ROOT/'research/explanation_runner.py')}
    path.write_text(json.dumps(record))
    assert require_adapter_review(tmp_path)==path
    for key,value in [('status','failed'),('adapter_sha256','stale'),('runner_sha256','stale')]:
        path.write_text(json.dumps(dict(record,**{key:value})))
        with pytest.raises(ValueError,match='absent or stale'):
            require_adapter_review(tmp_path)
