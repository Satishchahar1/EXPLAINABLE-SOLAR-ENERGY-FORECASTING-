"""Isolated five-row numerical comparison; never produces full M08 evidence."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import parallel_explanation_runner as dispatch


def main():
    dispatch.affinity(24)
    import explanation_runner as runner
    from research_runtime import atomic_json,sha
    baseline=runner.ROOT/'evidence/development_explanation_integration_smoke_20261013/h4_2018-09'
    out=dispatch.CONTROL/'lease_equivalence_smoke_v2'
    imported_launcher_sha256=dispatch.digest(dispatch.SCRIPT)
    runner.MAX_EXPLAIN=5  # This diagnostic process only; full worker never overrides settings.
    frame=runner.build_features(4)
    record=next(r for r in json.loads((runner.TREE/'CatBoost_h4_nested_selection.json').read_text()) if r['fold']=='2018-09')
    observed=pd.read_csv(runner.TREE/'CatBoost_h4_honest_oof.csv')
    observed.index=pd.DatetimeIndex(pd.to_datetime(observed.target_time,utc=True)).tz_convert(runner.TIMEZONE)
    threshold=runner.fit_ramp_thresholds(frame,runner.stamp('2018-09-01')-4*runner.STEP)
    original=runner.model_slot
    with dispatch.lease(dispatch.CONTROL/'leases/diagnostic_cpu24.lock'),dispatch.lease(dispatch.CONTROL/'leases/diagnostic_h4_2018-09.lock'):
        runner.model_slot=lambda label:dispatch.allocated_slot(24,label)
        try:
            runner.explain_one(4,'CatBoost',record,frame,threshold,observed,out)
        finally:
            runner.model_slot=original
    actual=out/'h4_2018-09'
    left,right=np.load(baseline/'shap_values.npz'),np.load(actual/'shap_values.npz')
    for key in left.files:
        np.testing.assert_array_equal(left[key],right[key])
    compared=[]
    for filename in ('plan.json','adapter_validation.json','shap_rankings.json','blocked_permutation.json'):
        assert json.loads((baseline/filename).read_text())==json.loads((actual/filename).read_text()),filename
        compared.append(filename)
    report={'status':'passed','scope':'Five-row isolated diagnostic, not a completed M08 partition',
            'production_explained_sample_cap':2048,'diagnostic_explained_rows':5,'background_rows':256,
            'all_array_values_bitwise_equal':True,'exactly_equal_json_artifacts':compared,
            'baseline_folder':str(baseline),'comparison_folder':str(actual),'launcher_sha256':sha(dispatch.SCRIPT),
            'diagnostic_script_sha256':sha(__file__),'runner_source_hashes':runner.current_sources(),
            'calibration_outcomes_read':False,'january_outcomes_read':False}
    assert imported_launcher_sha256==sha(dispatch.SCRIPT),'Launcher changed during the diagnostic'
    atomic_json(out/'lease_equivalence_validation.json',report)
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
