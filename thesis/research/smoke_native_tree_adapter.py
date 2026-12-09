"""Versioned real adapter validation, separate from full M08 attribution evidence."""
from research_runtime import ROOT,THREADS,model_slot,atomic_json,sha
import argparse
import json
import time
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from explanation_runner import FAMILIES,SEED,build_features,validate_outer_record,sample_positions,additive_check,current_sources
from native_tree_shap import NativeTreeShap


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--horizon',type=int,default=4)
    parser.add_argument('--months',nargs='+',default=['2018-09'])
    parser.add_argument('--families',nargs='+',default=FAMILIES)
    args=parser.parse_args()
    frame=build_features(args.horizon)
    results=[]
    for family in args.families:
        records=json.loads((ROOT/f'evidence/development_models/{family}_h{args.horizon}_nested_selection.json').read_text())
        for month in args.months:
            record=next(r for r in records if r['fold']==month)
            train,valid,features,path=validate_outer_record(record,frame,args.horizon,family,month)
            background=train.iloc[sample_positions(len(train),256,SEED+args.horizon)][features]
            sample=valid.iloc[sample_positions(len(valid),5,SEED+args.horizon)][features]
            result={'family':family,'horizon':args.horizon,'month':month,'group':record['group'],
                    'model_sha256':sha(path),'background_rows':len(background),'explained_rows':len(sample)}
            with model_slot('native branch adapter smoke '+family+' '+month),threadpool_limits(limits=THREADS,user_api='openmp'):
                tick=time.perf_counter()
                try:
                    model=joblib.load(path)
                    adapter=NativeTreeShap(model,family,background,features)
                    checks=[adapter.verify_equivalence(train[features],'entire_permitted_earlier_training'),
                            adapter.verify_equivalence(valid[features],'entire_outer_month'),
                            adapter.verify_mixed_coalitions(background,valid[features],SEED+args.horizon)]
                    values=adapter.shap_values(sample)
                    raw=np.asarray(model.predict(sample))
                    check=additive_check(values,np.full(len(sample),adapter.expected_value),raw)
                    result.update(status='passed',adapter=adapter.metadata,equivalence_checks=checks,additivity=check)
                except Exception as exc:
                    result.update(status='failed',error=repr(exc))
                result['elapsed_seconds']=time.perf_counter()-tick
            results.append(result)
            print(json.dumps(result),flush=True)
            out=ROOT/'evidence/development_explanations'/f'adapter_smoke_h{args.horizon}_{"_".join(args.months)}.json'
            atomic_json(out,{'status':'complete' if len(results)==len(args.months)*len(args.families) else 'partial',
                'all_passed':all(r['status']=='passed' for r in results),'results':results,
                'scope':'Five-row actual interventional SHAP per model, entire train/month native equivalence and1024 mixed coalitions; not full M08 output.',
                'source_hashes':current_sources(),'adapter_sha256':sha(ROOT/'research/native_tree_shap.py'),
                'script_sha256':sha(__file__),'calibration_outcomes_read':False,'january_outcomes_read':False})


if __name__=='__main__':main()
