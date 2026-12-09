"""Independent October/November Ridge checks and pre-December meta-model fit."""
from __future__ import annotations
from research_runtime import ROOT, atomic_json, model_slot, sha
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from feature_engine import build_features
from tree_runner import FAMILIES, metrics, stamp

OUT=ROOT/'evidence/development_stacking'
TREE=ROOT/'evidence/development_models'

def fit_ridge(train,columns):
    model=make_pipeline(StandardScaler(),Ridge(alpha=1.,fit_intercept=True,solver='svd'))
    with model_slot('Ridge'):
        model.fit(train[columns],train.y)
    scaler=model[0];ridge=model[1]
    raw_coef=ridge.coef_/scaler.scale_
    intercept=ridge.intercept_-np.dot(raw_coef,scaler.mean_)
    result={'columns':columns,'standardized_coefficients':ridge.coef_.tolist(),
            'raw_mw_coefficients':raw_coef.tolist(),'raw_mw_intercept':float(intercept),
            'standardized_intercept':float(ridge.intercept_),'scaler_means':scaler.mean_.tolist(),
            'scaler_scales':scaler.scale_.tolist(),'alpha':1.,'train_rows':len(train),
            'fit_label_max_time':str(train.index.max())}
    check=model.predict(train[columns])
    np.testing.assert_allclose(check,train[columns].to_numpy()@raw_coef+intercept,rtol=1e-11,atol=1e-11)
    return model,result

def load_oof(h):
    feature=build_features(h)
    expected=feature.loc[feature.index>=stamp('2018-09-01')]
    combined=expected[['target_time','origin_time','y','persistence','seasonal_naive','daylight','realised_ramp_mw']].copy()
    hashes={}
    for family in FAMILIES:
        path=TREE/f'{family}_h{h}_honest_oof.csv'
        hashes[str(path.relative_to(ROOT))]=sha(path)
        data=pd.read_csv(path)
        data.index=pd.DatetimeIndex(pd.to_datetime(data.target_time,utc=True)).tz_convert('Asia/Shanghai')
        if data.index.duplicated().any() or not data.index.equals(expected.index):
            raise ValueError(f'{family} OOF differs from predeclared common cohort')
        np.testing.assert_allclose(data.y,expected.y,rtol=0,atol=1e-12)
        origins=pd.to_datetime(data.origin_time,utc=True)
        for k in ('fit_label_max_time','selection_label_max_time'):
            if not (pd.to_datetime(data[k],utc=True)<origins).all():raise ValueError(f'OOF provenance violation {k}')
        if not np.isfinite(data.prediction).all() or not data.prediction.between(0,20).all():raise ValueError('Invalid clipped OOF')
        combined[family]=data.prediction.to_numpy()
    return combined,hashes

def independent_split(frame,month,h):
    b=stamp(month+'-01');e=b+pd.offsets.MonthBegin(1)
    cutoff=b-pd.Timedelta(minutes=15*h)
    train=frame.loc[frame.index<cutoff]
    valid=frame.loc[(frame.index>=b)&(frame.index<e)]
    if not len(train) or train.index.max()>=valid.origin_time.min():raise ValueError('Meta label leakage')
    return train,valid,cutoff

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    summary=[];coefficients=[];sources={};correlations={}
    for h in (4,12,96):
        frame,hashes=load_oof(h);sources.update(hashes)
        predictions=[]
        for month in ('2018-10','2018-11'):
            train,valid,cutoff=independent_split(frame,month,h)
            model,coef=fit_ridge(train,FAMILIES)
            raw=model.predict(valid[FAMILIES]);v=valid.copy()
            v['Ridge_raw']=raw;v['Ridge']=np.clip(raw,0,20);v['fold']=month
            v['meta_fit_label_max_time']=str(train.index.max());v['horizon_steps']=h
            coef.update(horizon_steps=h,fold=month,cutoff_exclusive=str(cutoff))
            coefficients.append(coef)
            for removed in FAMILIES:
                cols=[x for x in FAMILIES if x!=removed]
                loo,detail=fit_ridge(train,cols)
                loo_raw=loo.predict(valid[cols])
                v['Ridge_without_'+removed+'_raw']=loo_raw
                v['Ridge_without_'+removed]=np.clip(loo_raw,0,20)
                detail.update(horizon_steps=h,fold=month,removed_component=removed)
                coefficients.append(detail)
            for name in ['persistence','seasonal_naive']+FAMILIES+['Ridge']+['Ridge_without_'+f for f in FAMILIES]:
                summary.append(dict(horizon_steps=h,fold=month,model=name,**metrics(v.y,v[name])))
            errors=v[FAMILIES+['Ridge']].sub(v.y,axis=0)
            correlations[f'h{h}_{month}']=errors.corr().to_dict()
            predictions.append(v)
            joblib.dump(model,OUT/f'Ridge_h{h}_{month}.joblib',compress=3)
        pd.concat(predictions).to_csv(OUT/f'h{h}_independent_meta_predictions.csv',index=False)
        cutoff=stamp('2018-12-01')-pd.Timedelta(minutes=15*h)
        train=frame.loc[frame.index<cutoff]
        final,coef=fit_ridge(train,FAMILIES)
        coef.update(horizon_steps=h,fold='final_pre_December',cutoff_exclusive=str(cutoff))
        coefficients.append(coef)
        joblib.dump(final,OUT/f'Ridge_h{h}_final.joblib',compress=3)
    atomic_json(OUT/'metrics.json',summary)
    atomic_json(OUT/'coefficients.json',coefficients)
    atomic_json(OUT/'residual_correlations.json',correlations)
    artifacts={str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.suffix in ('.csv','.json','.joblib') and p.name!='run_manifest.json'}
    atomic_json(OUT/'run_manifest.json',{'status':'complete','sources':sources,'artifacts':artifacts,
                'script_sha256':sha(__file__),'protocol_sha256':sha(ROOT/'protocol/protocol.json'),
                'independent_months':['2018-10','2018-11'],'no_september_stack_score':True,
                'final_meta_training':'honest nested OOF only, target labels before first December origin',
                'calibration_or_test_outcomes_read':False,
                'limitation':'Final components use pooled monthly development selection; historical nested OOF settings vary. Later independent test is required.'})
    print(json.dumps({'status':'complete','metric_records':len(summary),'coefficient_records':len(coefficients)}))

if __name__=='__main__':main()
