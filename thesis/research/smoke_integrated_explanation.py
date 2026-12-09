"""Five-row integrated M08 diagnostic, isolated from full nine-partition evidence."""
import json
import time
import pandas as pd
import explanation_runner as runner
from research_runtime import ROOT, atomic_json, sha


def main():
    # Only this diagnostic process overrides the SHAP sample size. The full runner
    # retains MAX_EXPLAIN=2048; all other settings and complete-day permutations
    # are exercised unchanged, and diagnostic output cannot satisfy full audit.
    runner.require_adapter_review(runner.OUT)
    runner.MAX_EXPLAIN=5
    out=ROOT/'evidence/development_explanation_integration_smoke_20261013'
    frame=runner.build_features(4)
    records=json.loads((runner.TREE/'CatBoost_h4_nested_selection.json').read_text())
    record=next(r for r in records if r['fold']=='2018-09')
    observed=pd.read_csv(runner.TREE/'CatBoost_h4_honest_oof.csv')
    observed.index=pd.DatetimeIndex(pd.to_datetime(observed.target_time,utc=True)).tz_convert(runner.TIMEZONE)
    threshold=runner.fit_ramp_thresholds(frame,runner.stamp('2018-09-01')-4*runner.STEP)
    tick=time.perf_counter()
    runner.explain_one(4,'CatBoost',record,frame,threshold,observed,out)
    folder=out/'h4_2018-09'
    result=json.loads((folder/'result.json').read_text())
    assert result['status']=='complete' and result['explained_rows']==5 and result['background_rows']==256
    assert result['additivity']['passed'] and result['additivity']['atol']==1e-5 and result['additivity']['rtol']==1e-5
    plan=json.loads((folder/'plan.json').read_text())
    permutations=json.loads((folder/'blocked_permutation.json').read_text())
    assert len(plan['day_permutations_source_day_indices'])==20
    assert all(len(r['delta_mae_replicates_mw'])==20 for r in permutations if r['rows'])
    assert any(r['scope']=='physical_family_sensitivity' for r in permutations)
    assert any(len(r['columns'])==2 for r in permutations if r['scope']=='primary')
    assert all(sha(folder/name)==digest for name,digest in result['artifacts'].items())
    report={'status':'passed','explained_rows':5,'background_rows':256,
            'permutation_records':len(permutations),'source_hashes':runner.current_sources(),
            'script_sha256':sha(__file__),'elapsed_seconds':time.perf_counter()-tick,
            'result':result,'scope':'Small integrated smoke only; not a full M08 partition.',
            'calibration_outcomes_read':False,'january_outcomes_read':False}
    atomic_json(out/'integrated_smoke_validation.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
