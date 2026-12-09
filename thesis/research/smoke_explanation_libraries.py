"""Authorized five-row real SHAP API smoke; never a full M08 result."""
from research_runtime import ROOT, THREADS, model_slot, atomic_json, sha
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import shap
from threadpoolctl import threadpool_limits
from explanation_runner import (FAMILIES, SEED, build_features, validate_outer_record,
                                sample_positions, additive_check, current_sources)


def main():
    frame=build_features(4)
    results=[]
    for family in FAMILIES:
        path=ROOT/f'evidence/development_models/{family}_h4_nested_selection.json'
        records=json.loads(path.read_text())
        record=next(r for r in records if r['fold']=='2018-09')
        train,valid,features,model_path=validate_outer_record(record,frame,4,family,'2018-09')
        background=train.iloc[sample_positions(len(train),256,SEED+4)]
        sample=valid.iloc[sample_positions(len(valid),5,SEED+4)]
        output={'family':family,'group':record['group'],'features':features,
            'model_path':str(model_path.relative_to(ROOT)),'model_sha256':sha(model_path),
            'background_rows':len(background),'explained_rows':len(sample),
            'background_target_max':str(background.index.max()),
            'sample_target_ids':sample.index.astype(str).tolist(),
            'fit_cutoff_exclusive':record['outer_result']['fit_cutoff_exclusive']}
        with model_slot('five-row SHAP library smoke '+family):
            tick=time.perf_counter()
            try:
                with threadpool_limits(limits=THREADS,user_api='openmp'), warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model=joblib.load(model_path)
                    raw=np.asarray(model.predict(sample[features]),dtype=float)
                    masker=shap.maskers.Independent(background[features],max_samples=len(background))
                    explainer=shap.TreeExplainer(model,data=masker,feature_names=features,
                        feature_perturbation='interventional',model_output='raw')
                    assert len(explainer.data)==256
                    assert explainer.feature_perturbation=='interventional'
                    values=np.asarray(explainer.shap_values(sample[features],check_additivity=True))
                    base=np.full(len(sample),float(np.asarray(explainer.expected_value).squeeze()))
                    output.update(status='passed',additivity=additive_check(values,base,raw),
                        warnings=sorted(set(str(w.message) for w in caught)),
                        raw_predictions_mw=raw.tolist(),shap_matrix_shape=list(values.shape))
            except Exception as exc:
                output.update(status='failed',error=repr(exc))
            output['model_load_predict_explain_seconds']=time.perf_counter()-tick
        results.append(output)
        print(json.dumps(output),flush=True)
        atomic_json(ROOT/'evidence/development_explanations/library_smoke.json',{
            'status':'complete' if len(results)==3 else 'partial',
            'all_passed':all(r['status']=='passed' for r in results),
            'scope':'Five-row real API smoke per h4 September model; not full M08 explanations.',
            'shap_version':shap.__version__,'source_hashes':current_sources(),
            'smoke_script_sha256':sha(__file__),'results':results,
            'calibration_outcomes_read':False,'january_outcomes_read':False})


if __name__=='__main__':
    main()
