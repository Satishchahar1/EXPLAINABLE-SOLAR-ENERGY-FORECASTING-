"""Same-row development comparisons and pre-December point-recipient decision."""
from __future__ import annotations
from research_runtime import ROOT, atomic_json, sha
import json
import numpy as np
import pandas as pd
from feature_engine import build_features
from stacking_runner import load_oof
from tree_runner import FAMILIES, metrics, stamp

OUT=ROOT/'evidence/development_comparison'
MODELS=['persistence','seasonal_naive','SARIMA']+FAMILIES+['Ridge']

def load_predictions(path,expected,columns):
    frame=pd.read_csv(path)
    frame.index=pd.DatetimeIndex(pd.to_datetime(frame.target_time,utc=True)).tz_convert('Asia/Shanghai')
    if frame.index.duplicated().any() or not frame.index.equals(expected.index):
        raise ValueError(f'Prediction coverage differs from predeclared cohort: {path}')
    np.testing.assert_allclose(frame.y,expected.y,atol=1e-12,rtol=0)
    if not np.isfinite(frame[columns]).all().all():raise ValueError('Missing model predictions; do not silently reduce denominator')
    return frame

def threshold_record(feature,cutoff):
    train=feature.loc[(feature.index<cutoff)&feature.daylight&feature.realised_ramp_mw.notna()]
    q=train.realised_ramp_mw.quantile([1/3,2/3],interpolation='linear').to_numpy()
    return {'low_upper_mw':float(q[0]),'medium_upper_mw':float(q[1]),'fit_rows':len(train),
            'fit_label_max_time':str(train.index.max()),'cutoff_exclusive':str(cutoff),'collapsed_bins':bool(q[0]==q[1])}

def score_strata(frame,model,threshold):
    ramp=frame.realised_ramp_mw
    masks={'all_hours':pd.Series(True,index=frame.index),'daylight':frame.daylight,'night':~frame.daylight,
           'ramp_low_all_hours':ramp<=threshold['low_upper_mw'],
           'ramp_medium_all_hours':(ramp>threshold['low_upper_mw'])&(ramp<=threshold['medium_upper_mw']),
           'ramp_high_all_hours':ramp>threshold['medium_upper_mw']}
    for label,mask in list(masks.items()):
        if label.startswith('ramp_'):masks[label.replace('_all_hours','_daylight')]=mask&frame.daylight
    results=[]
    for label,mask in masks.items():
        v=frame.loc[mask]
        if len(v):result=metrics(v.y,v[model])
        else:result={'n':0,'mae_mw':None,'rmse_mw':None,'nmae_percent_capacity':None,'mbe_mw':None}
        results.append(dict(stratum=label,model=model,represented_days=int(v.index.normalize().nunique()),
                           daylight_rows=int(v.daylight.sum()),night_rows=int((~v.daylight).sum()),**result))
    return results

def select_lowest(score_by_name,tie_priority):
    # Exact score ties use the frozen priority; no new tolerance introduced.
    return min(score_by_name,key=lambda name:(score_by_name[name],tie_priority.index(name)))

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    all_metrics=[];all_ablations=[];choices=[];thresholds={};sources={}
    for h in (4,12,96):
        feature=build_features(h);frame,hashes=load_oof(h);sources.update(hashes)
        sarima_path=ROOT/f'evidence/sarima/h{h}_honest_oof.csv'
        sar=load_predictions(sarima_path,frame,['raw','prediction'])
        for col in ('fit_label_max_time','selection_label_max_time'):
            if not (pd.to_datetime(sar[col],utc=True)<pd.to_datetime(sar.origin_time,utc=True)).all():raise ValueError('SARIMA cutoff leak')
        frame['SARIMA']=sar.prediction.to_numpy();sources[str(sarima_path.relative_to(ROOT))]=sha(sarima_path)
        later=frame.loc[frame.index>=stamp('2018-10-01')]
        ridge_path=ROOT/f'evidence/development_stacking/h{h}_independent_meta_predictions.csv'
        ridge=load_predictions(ridge_path,later,['Ridge'])
        frame['Ridge']=np.nan;frame.loc[later.index,'Ridge']=ridge.Ridge.to_numpy()
        sources[str(ridge_path.relative_to(ROOT))]=sha(ridge_path)
        thresholds[str(h)]={}
        for month,fold in frame.groupby(frame.index.strftime('%Y-%m')):
            cutoff=stamp(month+'-01')-pd.Timedelta(minutes=15*h)
            threshold=threshold_record(feature,cutoff);thresholds[str(h)][month]=threshold
            available=MODELS[:-1] if month=='2018-09' else MODELS
            for model in available:
                all_metrics.extend(dict(horizon_steps=h,fold=month,**x) for x in score_strata(fold,model,threshold))
        final_cutoff=stamp('2018-12-01')-pd.Timedelta(minutes=15*h)
        thresholds[str(h)]['final']=threshold_record(feature,final_cutoff)
        # Strongest family from honest monthly predictions, not retrospective final-search scores.
        score3={f:float(np.mean([metrics(v.y,v[f])['mae_mw'] for _,v in frame.groupby(frame.index.month)])) for f in FAMILIES}
        permitted=frame.loc[frame.index<final_cutoff]
        score3_selection={f:float(np.mean([metrics(v.y,v[f])['mae_mw'] for _,v in permitted.groupby(permitted.index.month)])) for f in FAMILIES}
        strongest=select_lowest(score3_selection,FAMILIES)
        eligible=['persistence','seasonal_naive','SARIMA',strongest,'Ridge']
        # Selection itself must use labels available before the earliest December origin.
        eligible_later=frame.loc[(frame.index>=stamp('2018-10-01'))&(frame.index<final_cutoff)]
        score2={f:float(np.mean([metrics(v.y,v[f])['mae_mw'] for _,v in eligible_later.groupby(eligible_later.index.month)])) for f in eligible}
        recipient=select_lowest(score2,MODELS)
        choices.append({'horizon_steps':h,'strongest_tree':strongest,'three_full_month_fold_mean_mae_descriptive':score3,
                        'three_month_purged_fold_mean_mae_for_selection':score3_selection,
                        'primary_interval_recipient':recipient,'recipient_selection_mean_monthly_mae':score2,
                        'recipient_months':['2018-10','2018-11'],'selection_cutoff_exclusive':str(final_cutoff),
                        'selection_label_max_time':str(eligible_later.index.max()),
                        'recipient_rows':len(eligible_later),'secondary_recipients':sorted(set([strongest,'Ridge'])-{recipient}),
                        'limits':'Development selection evidence; no final January performance or interval results.'})
        for family in FAMILIES:
            path=ROOT/f'evidence/development_models/{family}_h{h}_fixed_ablations.csv'
            ab=pd.read_csv(path);sources[str(path.relative_to(ROOT))]=sha(path)
            for (fold,group),v in ab.groupby(['fold','group']):
                all_ablations.append(dict(horizon_steps=h,family=family,fold=fold,group=group,**metrics(v.y,v.prediction)))
        frame.to_csv(OUT/f'h{h}_common_predictions.csv',index=False)
    pd.DataFrame(all_metrics).to_csv(OUT/'stratified_metrics.csv',index=False)
    pd.DataFrame(all_ablations).to_csv(OUT/'fixed_feature_ablation_metrics.csv',index=False)
    atomic_json(OUT/'model_choices.json',choices);atomic_json(OUT/'ramp_thresholds.json',thresholds)
    artifacts={str(p.relative_to(ROOT)):sha(p) for p in OUT.iterdir() if p.suffix in ('.csv','.json') and p.name!='run_manifest.json'}
    atomic_json(OUT/'run_manifest.json',{'status':'complete','source_hashes':sources,'artifacts':artifacts,'script_sha256':sha(__file__),
                'no_silent_model_coverage_losses':True,'Ridge_independent_months':['2018-10','2018-11'],
                'calibration_or_test_outcomes_read':False,'F4_enabled':False,
                'latency_assumption':'Zero observation delay simulation; physical timestamp-label/delivery semantics unverified.'})
    print(json.dumps(choices,indent=2))

if __name__=='__main__':main()
