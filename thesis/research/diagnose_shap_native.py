"""Small saved-model diagnostic for demonstrated native/parsed prediction mismatch."""
from research_runtime import ROOT, THREADS, model_slot, atomic_json, sha
import json
import joblib
import numpy as np
import shap
from threadpoolctl import threadpool_limits
from explanation_runner import build_features,validate_outer_record,sample_positions,SEED


def main():
    frame=build_features(4)
    records=[]
    for family in ['LightGBM','CatBoost']:
        record=json.loads((ROOT/f'evidence/development_models/{family}_h4_nested_selection.json').read_text())[0]
        train,valid,features,path=validate_outer_record(record,frame,4,family,'2018-09')
        background=train.iloc[sample_positions(len(train),256,SEED+4)][features]
        X=valid.iloc[sample_positions(len(valid),5,SEED+4)][features]
        with model_slot('diagnose SHAP '+family),threadpool_limits(limits=THREADS,user_api='openmp'):
            model=joblib.load(path)
            explainer=shap.TreeExplainer(model,shap.maskers.Independent(background,max_samples=256),
                feature_perturbation='interventional',model_output='raw')
            phi=explainer.shap_values(X,check_additivity=True)
            native=model.predict(X)
            parsed=explainer.model.predict(X)
            background_native=model.predict(background)
            background_parsed=explainer.model.predict(background)
            out={'family':family,'native':native.tolist(),'parsed':parsed.tolist(),
                'reconstructed':(explainer.expected_value+phi.sum(axis=1)).tolist(),
                'native_minus_parsed':(native-parsed).tolist(),
                'model_input_dtype':str(explainer.model.input_dtype),
                'base_offset':np.asarray(explainer.model.base_offset).tolist(),
                'expected_value':float(explainer.expected_value),
                'background_native_mean':float(background_native.mean()),
                'background_parsed_mean':float(background_parsed.mean()),
                'background_native_minus_parsed_range':[float((background_native-background_parsed).min()),float((background_native-background_parsed).max())],
                'native_float32':model.predict(X.astype(np.float32)).tolist(),
                'parsed_float32':explainer.model.predict(X.astype(np.float32)).tolist()}
            if family=='CatBoost':
                out['native_scale_bias']=model.get_scale_and_bias()
            else:
                out['best_iteration']=model.best_iteration_
                out['n_trees']=len(explainer.model.trees)
                out['native_all_trees']=model.predict(X,num_iteration=-1).tolist()
                out['native_params']=model.booster_.params
                out['input_values']=X.to_dict(orient='list')
            records.append(out)
            print(json.dumps(out),flush=True)
            atomic_json(ROOT/'evidence/development_explanations/shap_native_diagnostic.json',records)


if __name__=='__main__':main()
