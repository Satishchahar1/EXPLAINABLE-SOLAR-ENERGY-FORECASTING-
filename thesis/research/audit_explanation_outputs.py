"""Independent arithmetic/provenance audit of saved development explanations."""
from __future__ import annotations
from research_runtime import ROOT, atomic_json, sha
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from feature_engine import build_features, STEP, TIMEZONE, feature_groups

OUT = ROOT/'evidence/development_explanations_v2'


def audit_partition(folder):
    plan = json.loads((folder/'plan.json').read_text())
    result = json.loads((folder/'result.json').read_text())
    if result['status'] != 'complete':
        raise ValueError('Cannot audit unfinished partition')
    for name, expected in result['artifacts'].items():
        assert sha(folder/name)==expected, name
    for relative, expected in plan['implementation_source_hashes'].items():
        assert sha(ROOT/relative)==expected, relative
    assert sha(ROOT/plan['model_path'])==plan['model_sha256']
    h, month = plan['horizon_steps'], plan['fold']
    frame = build_features(h)
    first = pd.Timestamp(month+'-01',tz=TIMEZONE)
    cutoff = first-h*STEP
    all_valid = frame.loc[(frame.index>=first)&(frame.index<first+pd.offsets.MonthBegin())]
    earlier = frame.loc[frame.index<cutoff]
    sample_ids = pd.DatetimeIndex(pd.to_datetime(plan['sample_target_ids'],utc=True)).tz_convert(TIMEZONE)
    background_ids = pd.DatetimeIndex(pd.to_datetime(plan['background_target_ids'],utc=True)).tz_convert(TIMEZONE)
    assert sample_ids.is_unique and sample_ids.is_monotonic_increasing
    assert background_ids.is_unique and background_ids.is_monotonic_increasing
    assert len(sample_ids)==min(2048,len(all_valid)) and sample_ids.isin(all_valid.index).all()
    assert len(background_ids)==min(256,len(earlier)) and background_ids.isin(earlier.index).all()
    assert background_ids.max()<cutoff
    # Reproduce random IDs independently from the documented NumPy generator rule.
    for ids, source, limit in [(sample_ids,all_valid,2048),(background_ids,earlier,256)]:
        pos=np.sort(np.random.default_rng(20261012+h).choice(len(source),min(limit,len(source)),replace=False))
        assert ids.equals(source.index[pos])
    sample=all_valid.loc[sample_ids]
    features=plan['features']
    assert features==feature_groups[plan['group']]
    assert plan['adapter']=='native_branch_rank_v1'
    assert 'adapter_validation.json' in result['artifacts']
    adapter=json.loads((folder/'adapter_validation.json').read_text())
    assert adapter['status']=='passed'
    assert adapter['adapter_sha256']==sha(ROOT/'research/native_tree_shap.py')
    metadata=adapter['metadata']
    assert metadata['adapter']=='native_branch_rank_v1'
    assert metadata['family']==plan['family'] and metadata['feature_names_unchanged'] is True
    assert metadata['raw_output_units']=='MW'
    checks={r['label']:r for r in adapter['equivalence_checks']}
    expected_checks={'entire_permitted_earlier_training':len(earlier),
                     'entire_outer_month':len(all_valid),
                     'random_featurewise_background_sample_coalitions':1024}
    assert set(checks)==set(expected_checks)
    for label,rows in expected_checks.items():
        assert checks[label]['passed'] is True and checks[label]['rows']==rows
        assert checks[label]['atol']==1e-10 and checks[label]['rtol']==1e-10
    assert metadata['background_equivalence']['passed'] is True
    assert metadata['background_equivalence']['rows']==len(background_ids)
    np.testing.assert_allclose(metadata['native_background_mean_mw'],metadata['encoded_expected_value_mw'],atol=1e-10,rtol=1e-10)
    arrays=np.load(folder/'shap_values.npz',allow_pickle=False)
    values, raw, base=arrays['values'], arrays['raw'], arrays['base_values']
    assert list(arrays['features'])==features
    assert list(arrays['target_ids'])==plan['sample_target_ids']
    assert values.shape==(len(sample),len(features)) and np.isfinite(values).all()
    np.testing.assert_allclose(arrays['feature_values'],sample[features],rtol=0,atol=0)
    np.testing.assert_allclose(base+values.sum(axis=1),raw,rtol=1e-5,atol=1e-5)
    assert result['raw_clip_count_uniform_sample']==int(((raw<0)|(raw>20)).sum())
    prediction_path=ROOT/f'evidence/development_models/{plan["family"]}_h{h}_honest_oof.csv'
    prediction=pd.read_csv(prediction_path)
    prediction.index=pd.DatetimeIndex(pd.to_datetime(prediction.target_time,utc=True)).tz_convert(TIMEZONE)
    np.testing.assert_allclose(raw,prediction.loc[sample_ids,'raw'],rtol=1e-10,atol=1e-10)
    threshold=plan['thresholds']
    training_ramps=earlier.loc[earlier.daylight&np.isfinite(earlier.realised_ramp_mw),'realised_ramp_mw']
    q=np.quantile(training_ramps,[1/3,2/3],method='linear')
    np.testing.assert_allclose(q,[threshold['low_upper_mw'],threshold['medium_upper_mw']],atol=1e-12,rtol=0)
    assert len(training_ramps)==threshold['fit_rows']
    def masks(f):
        ramp=f.realised_ramp_mw.to_numpy()
        daylight=f.daylight.to_numpy(bool)
        m={'all_hours':np.ones(len(f),bool),'daylight':daylight,'night':~daylight,
           'ramp_low_all_hours':ramp<=q[0],
           'ramp_medium_all_hours':(ramp>q[0])&(ramp<=q[1]),
           'ramp_high_all_hours':ramp>q[1]}
        m.update({k.replace('_all_hours','_daylight'):v&daylight for k,v in list(m.items()) if k.startswith('ramp_')})
        return m
    ranks=json.loads((folder/'shap_rankings.json').read_text())
    for condition, mask in masks(sample).items():
        record=ranks[condition]
        assert record['rows']==int(mask.sum())
        assert record['represented_days']==sample.index[mask].normalize().nunique()
        if mask.any():
            observed=np.array([record['features'][f]['mean_abs_shap_mw'] for f in features])
            np.testing.assert_allclose(observed,np.mean(np.abs(values[mask]),axis=0),atol=1e-12,rtol=1e-12)
            group_sum=sum(g['sum_feature_mean_abs_shap_mw'] for g in record['incremental_groups'].values())
            np.testing.assert_allclose(group_sum,observed.sum(),atol=1e-12,rtol=1e-12)
    complete=[]
    for date in plan['complete_local_days']:
        expected=pd.date_range(pd.Timestamp(date,tz=TIMEZONE),periods=96,freq=STEP)
        assert expected.isin(all_valid.index).all()
        complete.extend(expected)
    complete=pd.DatetimeIndex(complete)
    assert len(complete)==plan['complete_day_rows'] and complete.is_unique
    mappings=np.asarray(plan['day_permutations_source_day_indices'])
    nday=len(plan['complete_local_days'])
    assert mappings.shape==(20,nday)
    for mapping in mappings:
        assert np.array_equal(np.sort(mapping),np.arange(nday))
        assert not np.array_equal(mapping,np.arange(nday))
    pframe=all_valid.loc[complete]
    error=np.abs(np.clip(prediction.loc[complete,'raw'],0,20)-pframe.y).to_numpy()
    permutation=json.loads((folder/'blocked_permutation.json').read_text())
    for record in permutation:
        mask=masks(pframe)[record['stratum']]
        assert record['rows']==mask.sum()
        if mask.any():
            np.testing.assert_allclose(record['baseline_mae_mw'],error[mask].mean(),atol=1e-10,rtol=1e-10)
            delta=np.asarray(record['delta_mae_replicates_mw'])
            assert delta.shape==(20,) and np.isfinite(delta).all()
            np.testing.assert_allclose(record['mean_delta_mae_mw'],delta.mean(),atol=1e-12,rtol=0)
            np.testing.assert_allclose(record['std_delta_mae_mw'],delta.std(ddof=1),atol=1e-12,rtol=0)
            np.testing.assert_allclose([record['p05_delta_mae_mw'],record['p95_delta_mae_mw']],
                                      np.quantile(delta,[.05,.95]),atol=1e-12,rtol=0)
        else:
            assert record['baseline_mae_mw'] is None and record['delta_mae_replicates_mw']==[]
    return {'partition':folder.name,'horizon_steps':h,'family':plan['family'],
        'status':'passed','explained_rows':len(sample),'background_rows':len(background_ids),
        'features':len(features),'complete_day_rows':len(complete),
        'permutation_records':len(permutation),'actual_elapsed_seconds':result['seconds'],
        'max_abs_additivity_error_mw':float(np.max(np.abs(base+values.sum(axis=1)-raw)))}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--partition',help='Optional completed first-fold profile; no full-run completion claim')
    args=parser.parse_args()
    if args.partition:
        record=audit_partition(args.out/args.partition)
        atomic_json(args.out/(args.partition+'_actual_validation.json'),record)
        print(json.dumps(record,indent=2))
        return
    manifest=json.loads((args.out/'run_manifest.json').read_text())
    assert manifest['status']=='complete'
    review_path=ROOT/manifest['adapter_review_path']
    assert sha(review_path)==manifest['adapter_review_sha256']
    review=json.loads(review_path.read_text())
    assert review['status']=='passed'
    assert review['adapter_sha256']==sha(ROOT/'research/native_tree_shap.py')
    assert review['runner_sha256']==sha(ROOT/'research/explanation_runner.py')
    for relative,expected in manifest['source_hashes'].items():
        assert sha(ROOT/relative)==expected,relative
    for relative,expected in manifest['artifact_hashes'].items():
        assert sha(args.out/relative)==expected,relative
    expected=[f'h{h}_{m}' for h in (4,12,96) for m in ('2018-09','2018-10','2018-11')]
    reports=[audit_partition(args.out/name) for name in expected]
    stability=json.loads((args.out/'ranking_stability.json').read_text())
    assert len(stability)==3*3*9*3  # horizons * month pairs * conditions * SHAP/primary/family
    for record in stability:
        assert record['n_common']==len(record['common_features'])
        if record['spearman'] is not None:
            assert -1.000000000001<=record['spearman']<=1.000000000001
        if record['top_k'] is not None:
            assert record['top_k']==min(10,record['n_common'])
            assert 0<=record['top_k_overlap']<=record['top_k']
    report={'status':'passed','required_partitions':9,'completed_partitions':len(reports),
        'partitions':reports,'total_explained_rows':sum(r['explained_rows'] for r in reports),
        'ranking_stability_records':len(stability),'audit_script_sha256':sha(__file__),
        'calibration_outcomes_read':False,'january_outcomes_read':False,
        'limits':'Saved arithmetic and provenance verified; permutation prediction values are not independently regenerated.'}
    atomic_json(args.out/'actual_execution_validation.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
