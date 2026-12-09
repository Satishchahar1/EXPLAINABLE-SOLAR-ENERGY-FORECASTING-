"""Locked December calibration and single January evaluation; no estimator fitting."""
from __future__ import annotations
import os
for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[name]='1'
import argparse
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime,timezone
from io import StringIO
import itertools
import json
import math
from pathlib import Path
import platform
import subprocess
import sys
import time
from zipfile import ZipFile
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits
from research_runtime import ROOT,sha,atomic_json,memory_mb
from feature_engine import load_development,LMD_COLUMNS,feature_groups
from stage3_features import build_stage_features
from stage3_rules import DelayedACI,conformal_radius,point_metrics,interval_metrics,paired_day_indices
from sarima_runner import batch_causal_means

OUT=ROOT/'evidence/stage3_20261014'
ZONE='Asia/Shanghai';STEP=pd.Timedelta(minutes=15)
DEC=pd.Timestamp('2018-12-01',tz=ZONE);JAN=pd.Timestamp('2019-01-01',tz=ZONE);END=pd.Timestamp('2019-02-01',tz=ZONE)
FAMILIES=['ExtraTrees','LightGBM','CatBoost']
MODELS=['persistence','seasonal_naive','SARIMA']+FAMILIES+['Ridge']
ARCHIVE=ROOT/'data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip'
ARCHIVE_SHA='0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e'
FIELDS=['date_time','nwp_globalirrad','nwp_directirrad','nwp_temperature','nwp_humidity','nwp_windspeed','nwp_winddirection','nwp_pressure','lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_winddirection','lmd_windspeed','power']

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def utc():return datetime.now(timezone.utc).isoformat()
def emit(label,**kw):print(json.dumps({'event':label,**kw}),flush=True)
def save_csv(p,frame):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    temp=p.with_suffix('.csv.tmp');frame.to_csv(temp,index=False,float_format='%.17g');os.replace(temp,p)
def bound_hashes(paths):return {str(p.relative_to(ROOT)):sha(p) for p in paths}
def verify_hashes(hashes):
    for rel,expected in hashes.items():
        if sha(ROOT/rel)!=expected:raise ValueError('Frozen artifact changed: '+rel)
def enforce_resources():
    # Inference only: eight CPUs and serial BLAS, below the user ceilings.
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True)
        k.GetCurrentProcess.restype=wintypes.HANDLE
        k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
        if not k.SetProcessAffinityMask(k.GetCurrentProcess(),(1<<min(8,os.cpu_count()))-1):raise OSError(ctypes.get_last_error())
    if memory_mb()['rss_mb']>16*1024:raise MemoryError('Stage 3 exceeds 16 GB budget')

def create_freeze():
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'precalibration_freeze.json').exists():raise ValueError('Freeze already exists; do not overwrite')
    checks=subprocess.run([sys.executable,str(ROOT/'research/integrate_development_stage_v3.py'),'--check-only'],capture_output=True,text=True,check=True)
    junit=read(OUT/'preflight/test_summary.json')
    if junit['status']!='passed':raise ValueError('Preflight tests not passed')
    paths=[ROOT/'evidence/development_stage_validation.json',ROOT/'protocol/protocol.json',ROOT/'protocol/temporal_rules.py',
      ROOT/'research/feature_engine.py',ROOT/'research/sarima_runner.py',ROOT/'research/research_runtime.py',ROOT/'research/development_baselines.py',
      ROOT/'research/requirements.lock.txt',ROOT/'evidence/development_comparison/model_choices.json',ROOT/'evidence/development_comparison/ramp_thresholds.json',
      ROOT/'evidence/development_stacking/coefficients.json',ROOT/'data/development/station01_aug_nov2018_grid.csv',
      ROOT/'protocol/Stage3_Execution_Plan_20261014.txt',OUT/'preflight/test_summary.json',OUT/'preflight/rules_tests.xml',OUT/'preflight/pipeline_tests.xml',OUT/'preflight/verifier_tests.xml']
    paths+=sorted((ROOT/'research').glob('stage3_*.py'))+sorted((ROOT/'research').glob('test_stage3_*.py'))
    paths+=[ROOT/'research/verify_stage3.py']
    paths+=sorted((OUT/'preflight/diagnostics').glob('*.xml'))
    for h in (4,12,96):
        paths += [ROOT/f'evidence/sarima/final_selection_h{h}.json',ROOT/f'evidence/development_stacking/Ridge_h{h}_final.joblib']
        for f in FAMILIES:
            paths += [ROOT/f'evidence/development_models/models/{f}_h{h}_final.joblib',ROOT/f'evidence/development_models/models/{f}_h{h}_final.json']
    record={'status':'frozen_before_december_outcomes','frozen_utc':utc(),'artifact_hashes':bound_hashes(paths),'archive_sha256':ARCHIVE_SHA,
      'development_revalidation':json.loads(checks.stdout),'December_outcomes_read':False,'January_outcomes_read':False,
      'model_fits_allowed':0,'models':MODELS,'primary_choices':read(ROOT/'evidence/development_comparison/model_choices.json'),
      'resource_limits':{'cpu_affinity_count':8,'blas_threads':1,'memory_limit_gb':16},
      'bootstrap':{'replicates':2000,'blocks':[3,1,7],'seed_base':1229674,'rng':'NumPy PCG64','day_pairing':'shared exact row sets'},
      'point_pairs':[{'candidate':'Ridge','comparator':m} for m in MODELS if m!='Ridge'],
      'interval_pairs':'all pairs among frozen recipients plus ACI minus primary static at h=4',
      'access_method':'backend_only','latency':'conditional completed-observation, zero telemetry delay; unverified physical release semantics'}
    atomic_json(OUT/'precalibration_freeze.json',record);emit('precalibration_frozen',artifacts=len(paths))

def verify_freeze():
    freeze=read(OUT/'precalibration_freeze.json')
    if freeze['status']!='frozen_before_december_outcomes':raise ValueError('Missing pre-calibration freeze')
    verify_hashes(freeze['artifact_hashes'])
    return freeze

def parse_window(lines,begin,end):
    """Only decode numeric fields after timestamp gate. Reindex gaps, never impute."""
    names=next(csv.reader([next(lines).decode('utf-8-sig').strip()]))
    if names!=FIELDS:raise ValueError('Unexpected raw schema')
    positions=[names.index(c) for c in ['power']+LMD_COLUMNS]
    selected={};duplicate_identical=0;conflicts=set();malformed=[]
    for raw in lines:
        if not raw.strip():continue
        t=pd.Timestamp(raw.split(b',',1)[0].decode('ascii'),tz='UTC').tz_convert(ZONE)
        if not begin<=t<end:continue
        if t.minute%15 or t.second or t.microsecond:raise ValueError('Off-grid timestamp')
        if t in selected:
            if selected[t]==raw:duplicate_identical+=1
            else:conflicts.add(t)
        else:selected[t]=raw
    rows={}
    for t,raw in selected.items():
        if t in conflicts:continue
        cells=raw.strip().split(b',')
        if len(cells)!=len(FIELDS):malformed.append(t.isoformat());continue
        values=[]
        for i in positions:
            try:value=float(cells[i])
            except ValueError:value=float('nan')
            values.append(value if np.isfinite(value) else float('nan'))
        rows[t]=values
    index=pd.date_range(begin,end,freq='15min',inclusive='left',name='observation_time')
    data=pd.DataFrame.from_dict(rows,orient='index',columns=['power']+LMD_COLUMNS).reindex(index)
    qc={'grid_rows':len(index),'source_unique_timestamps':len(selected),'identical_duplicates_collapsed':duplicate_identical,
        'conflicting_timestamps':[t.isoformat() for t in sorted(conflicts)],'malformed_timestamps':malformed,
        'missing_source_rows':int(sum(t not in selected for t in index)),
        'nonfinite_by_column':{c:int((~np.isfinite(data[c])).sum()) for c in data},
        'invalid_power_rows':int((~np.isfinite(data.power)|~data.power.between(0,20)).sum()),
        'nwp_numeric_values_parsed':False,'target_imputation':False}
    return data,qc

def load_month(month):
    begin,end=(DEC,JAN) if month=='calibration' else (JAN,END)
    if sha(ARCHIVE)!=ARCHIVE_SHA:raise ValueError('Raw archive changed')
    with ZipFile(ARCHIVE) as z:
        with z.open('station01.csv') as stream:data,qc=parse_window(iter(stream),begin,end)
    return data,qc

def frozen_predict(history,begin,end,h):
    frame=build_stage_features(history,h,return_all=True).loc[begin:end-STEP].copy()
    expected=pd.date_range(begin,end,freq='15min',inclusive='left')
    if not frame.index.equals(expected):raise ValueError('Incorrect partition grid')
    # Issuance eligibility must not depend on the future target being valid.
    valid=np.isfinite(frame[feature_groups['F3']+['persistence','seasonal_naive']].to_numpy(float)).all(axis=1)
    frame['eligible_forecast']=valid
    provenance=[]
    for f in FAMILIES:
        p=ROOT/f'evidence/development_models/models/{f}_h{h}_final.joblib';meta=read(p.with_suffix('.json'))
        if sha(p)!=meta['model_sha256']:raise ValueError('Tree model checksum differs')
        if meta['features']!=feature_groups[meta['group']]:raise ValueError('Feature schema differs')
        if pd.Timestamp(meta['fit_label_max_time'])>=frame.origin_time.min():raise ValueError('Tree fit label leak')
        model=joblib.load(p)
        if f=='CatBoost':pred=model.predict(frame.loc[valid,meta['features']],thread_count=8)
        else:pred=model.predict(frame.loc[valid,meta['features']])
        frame[f+'_raw']=np.nan;frame.loc[valid,f+'_raw']=pred
        frame[f]=np.clip(frame[f+'_raw'],0,20)
        provenance.append({'model':f,'fit_label_max_time':meta['fit_label_max_time'],'features':meta['features'],'group':meta['group'],'model_sha256':sha(p)})
        del model;enforce_resources()
    s=read(ROOT/f'evidence/sarima/final_selection_h{h}.json');fit=s['fitted']
    if pd.Timestamp(fit['max_training_label'])>=frame.origin_time.min() or pd.Timestamp(s['selection_label_max_time'])>=frame.origin_time.min():raise ValueError('SARIMA fit/selection leak')
    power=history.power.where(history.power.between(0,20)&np.isfinite(history.power))
    positions=history.index.get_indexer(frame.origin_time)
    if np.any(positions<0):raise ValueError('Origin missing from regular history')
    with threadpool_limits(limits=1):
        raw=batch_causal_means(power.to_numpy(),fit['signature']['candidate'],fit['params'],positions,h)
    frame['SARIMA_raw']=raw;frame['SARIMA']=np.clip(raw,0,20)
    provenance.append({'model':'SARIMA','fit_label_max_time':fit['max_training_label'],'selection_label_max_time':s['selection_label_max_time'],'parameter_cache_key':fit['cache_key'],'smoothing_used':False})
    model=joblib.load(ROOT/f'evidence/development_stacking/Ridge_h{h}_final.joblib')
    coef=next(x for x in read(ROOT/'evidence/development_stacking/coefficients.json') if x['horizon_steps']==h and x['fold']=='final_pre_December')
    if pd.Timestamp(coef['fit_label_max_time'])>=frame.origin_time.min():raise ValueError('Meta fit label leak')
    frame['Ridge_raw']=np.nan;frame.loc[valid,'Ridge_raw']=model.predict(frame.loc[valid,FAMILIES])
    manual=frame.loc[valid,FAMILIES].to_numpy()@np.array(coef['raw_mw_coefficients'])+coef['raw_mw_intercept']
    np.testing.assert_allclose(frame.loc[valid,'Ridge_raw'],manual,atol=1e-10,rtol=1e-10)
    frame['Ridge']=np.clip(frame.Ridge_raw,0,20)
    provenance.append({'model':'Ridge','fit_label_max_time':coef['fit_label_max_time'],'model_sha256':sha(ROOT/f'evidence/development_stacking/Ridge_h{h}_final.joblib')})
    for f in ['persistence','seasonal_naive']:frame[f+'_raw']=frame[f];frame[f]=np.clip(frame[f],0,20)
    failures={m:int((valid&~np.isfinite(frame[m])).sum()) for m in MODELS}
    if any(failures.values()):raise ValueError('Model lost predeclared rows: '+str(failures))
    columns=['target_time','origin_time','y','daylight','realised_ramp_mw','eligible_forecast','eligible_common']+[c for m in MODELS for c in (m+'_raw',m)]
    result=frame[columns].copy();result['station']='Station01';result['horizon_steps']=h
    result['tree_latest_source_time']=result.origin_time-STEP;result['benchmark_latest_source_time']=result.origin_time
    qc={'horizon_steps':h,'planned_grid_rows':len(frame),'issued_forecast_rows':int(valid.sum()),'common_rows':int(frame.eligible_common.sum()),'excluded_rows':int((~frame.eligible_common).sum()),
        'invalid_target_rows':int((~np.isfinite(frame.y)).sum()),'incomplete_F3_history_rows':int((~np.isfinite(frame[feature_groups['F3']]).all(axis=1)).sum()),
        'missing_naive_rows':int((~np.isfinite(frame[['persistence','seasonal_naive']]).all(axis=1)).sum()),
        'prediction_failures_on_planned_cohort':failures,'raw_clipped_counts':{m:int(((frame[m+'_raw']!=frame[m])&valid).sum()) for m in MODELS},
        'provenance':provenance,'models_refitted':0,**memory_mb()}
    return result,qc

def recipients(h):
    choice=next(x for x in read(ROOT/'evidence/development_comparison/model_choices.json') if x['horizon_steps']==h)
    return choice,sorted(set([choice['primary_interval_recipient'],choice['strongest_tree'],'Ridge']))

def calibrate():
    verify_freeze();path=OUT/'calibration';path.mkdir(exist_ok=True)
    started=path/'started.json'
    if started.exists():raise ValueError('Calibration already started; inspect saved attempt instead of overwriting')
    atomic_json(started,{'started_utc':utc(),'freeze_sha256':sha(OUT/'precalibration_freeze.json'),'January_outcomes_read':False})
    month,qc=load_month('calibration');save_csv(path/'observations.csv',month.reset_index())
    atomic_json(path/'intake_qc.json',qc)
    history=pd.concat([load_development(),month]);records=[];qcs=[]
    for h in (4,12,96):
        emit('calibration_predicting',horizon=h)
        frame,pqc=frozen_predict(history,DEC,JAN,h);save_csv(path/f'h{h}_predictions.csv',frame);qcs.append(pqc)
        pool=frame.loc[frame.eligible_common&(frame.index<JAN-h*STEP)]
        if len(pool)<100 or pool.index.normalize().nunique()<7:raise ValueError('Insufficient calibration cohort')
        choice,models=recipients(h)
        scores=pool[['target_time','origin_time','y']].copy()
        for model in models:
            scores[model+'_score']=(pool.y-pool[model]).abs()
            radius=conformal_radius(scores[model+'_score'].tolist(),.1)
            records.append({'horizon_steps':h,'model':model,'role':'primary' if model==choice['primary_interval_recipient'] else 'secondary',
                'n':len(pool),'days':int(pool.index.normalize().nunique()),'cutoff_exclusive':str(JAN-h*STEP),'maximum_label':str(pool.index.max()),
                'rank':math.ceil((len(pool)+1)*.9),'q_mw':radius,'alpha':.1,'excluded_tail_grid_rows':h})
        save_csv(path/f'h{h}_scores.csv',scores)
    atomic_json(path/'quantiles.json',records);atomic_json(path/'prediction_qc.json',qcs)
    verify_freeze()
    files=sorted(p for p in path.iterdir() if p.suffix in ('.csv','.json') and p.name!='manifest.json')
    atomic_json(path/'manifest.json',{'status':'complete','completed_utc':utc(),'precalibration_freeze_sha256':sha(OUT/'precalibration_freeze.json'),
        'artifacts':bound_hashes(files),'December_outcomes_read':True,'January_outcomes_read':False,'models_refitted':0,'quantile_records':len(records)})
    emit('calibration_complete',quantile_records=len(records))

def load_predictions(path):
    frame=pd.read_csv(path,float_precision='round_trip')
    for c in ['target_time','origin_time','tree_latest_source_time','benchmark_latest_source_time']:
        frame[c]=pd.to_datetime(frame[c],utc=True).dt.tz_convert(ZONE)
    frame.index=pd.DatetimeIndex(frame.target_time,name='target_index')
    return frame

def make_january_freeze():
    verify_freeze()
    cal=read(OUT/'calibration/manifest.json');verify_hashes(cal['artifacts'])
    audit=read(OUT/'calibration/independent_validation.json')
    if audit['status']!='passed':raise ValueError('Calibration audit required')
    p=OUT/'january_freeze.json'
    if p.exists():raise ValueError('January freeze already exists')
    atomic_json(p,{'status':'frozen_before_january_outcomes','frozen_utc':utc(),'January_outcomes_read':False,
      'precalibration_freeze_sha256':sha(OUT/'precalibration_freeze.json'),'calibration_manifest_sha256':sha(OUT/'calibration/manifest.json'),
      'calibration_validation_sha256':sha(OUT/'calibration/independent_validation.json'),
      'quantiles_sha256':sha(OUT/'calibration/quantiles.json'),'model_fits_allowed':0,'evaluation_attempts_allowed':1})
    emit('january_frozen')

def masks(frame,h):
    threshold=read(ROOT/'evidence/development_comparison/ramp_thresholds.json')[str(h)]['final']
    r=frame.realised_ramp_mw.to_numpy();day=frame.daylight.to_numpy(bool)
    result={'all_hours':np.ones(len(frame),bool),'daylight':day,'night':~day,
       'ramp_low_all_hours':r<=threshold['low_upper_mw'],
       'ramp_medium_all_hours':(r>threshold['low_upper_mw'])&(r<=threshold['medium_upper_mw']),
       'ramp_high_all_hours':r>threshold['medium_upper_mw']}
    for k,v in list(result.items()):
        if k.startswith('ramp_'):result[k.replace('_all_hours','_daylight')]=v&day
    return result

def make_intervals(frame,h,quantiles,calibration):
    parts=[]
    for q in quantiles:
        if q['horizon_steps']!=h:continue
        model=q['model'];part=frame[['target_time','origin_time','y','daylight','realised_ramp_mw','eligible_common']].copy()
        part['model']=model;part['method']='static';part['prediction']=frame[model];part['alpha_issued']=.1;part['radius_mw']=q['q_mw']
        part['unclipped_lower']=part.prediction-q['q_mw'];part['unclipped_upper']=part.prediction+q['q_mw']
        part['lower']=np.maximum(0,part.unclipped_lower);part['upper']=np.minimum(20,part.unclipped_upper)
        parts.append(part)
    updates=[]
    if h==4:
        choice,_=recipients(h);model=choice['primary_interval_recipient']
        scores=pd.read_csv(calibration/'h4_scores.csv',float_precision='round_trip')[model+'_score'].tolist()
        aci=DelayedACI(scores);actual=frame.y;issued=[]
        for row in frame.itertuples():
            origin=row.origin_time
            available={t:(float(actual.loc[t]) if np.isfinite(actual.loc[t]) else None) for t in aci.pending if t<=origin}
            aci.observe(origin.to_pydatetime(),available)
            if not row.eligible_forecast:continue
            item=aci.issue(origin.to_pydatetime(),float(getattr(row,model)))
            issued.append({'target_time':pd.Timestamp(item.target),'origin_time':pd.Timestamp(item.origin),'y':row.y,'daylight':row.daylight,
              'realised_ramp_mw':row.realised_ramp_mw,'eligible_common':row.eligible_common,'model':model,'method':'ACI','prediction':item.prediction,
              'alpha_issued':item.alpha,'radius_mw':item.radius,'unclipped_lower':item.prediction-item.radius,
              'unclipped_upper':item.prediction+item.radius,'lower':item.lower,'upper':item.upper})
        for target in sorted(list(aci.pending)):
            aci.observe(target,{target:float(actual.loc[target]) if np.isfinite(actual.loc[target]) else None})
        part=pd.DataFrame(issued);part.index=pd.DatetimeIndex(part.target_time,name='target_index');parts.append(part)
        updates=aci.updates
    return pd.concat(parts),updates

def metric_tables(frame,intervals,h):
    frame=frame.loc[frame.eligible_common];rows=[];ivals=[]
    for stratum,mask in masks(frame,h).items():
        f=frame.loc[mask]
        if f.empty:continue
        for model in MODELS:
            rows.append(dict(horizon_steps=h,model=model,stratum=stratum,represented_days=f.index.normalize().nunique(),daylight_rows=int(f.daylight.sum()),night_rows=int((~f.daylight).sum()),**point_metrics(f.y,f[model])))
        for (model,method),part in intervals.groupby(['model','method']):
            v=part.loc[part.index.isin(f.index)]
            if not v.index.equals(f.index):raise ValueError('Interval cohort differs from point cohort')
            ivals.append(dict(horizon_steps=h,model=model,method=method,stratum=stratum,represented_days=v.index.normalize().nunique(),
                             full_range_count=int(((v.lower==0)&(v.upper==20)).sum()),singleton_count=int((v.lower==v.upper).sum()),**interval_metrics(v.y,v.lower,v.upper)))
    return rows,ivals

def bootstrap_pair(frame,candidate,comparator,h,kind):
    """Resample shared days; daily sufficient sums reproduce exact row-level metrics."""
    days=sorted(frame.index.normalize().unique());codes=pd.Categorical(frame.index.normalize(),categories=days).codes
    pairs=[];saved={}
    for block in (3,1,7):
        indices,candidates=paired_day_indices(days,block,2000,1229674+h)
        saved[f'indices_b{block}']=indices
        for stratum,mask in masks(frame,h).items():
            condition_days=[d for d in days if np.any(mask&(frame.index.normalize()==d))]
            base={'horizon_steps':h,'kind':kind,'candidate':candidate[0],'comparator':comparator[0],'stratum':stratum,'block_days':block,
                  'n':int(mask.sum()),'eligible_days':len(condition_days),'resampled_calendar_days':len(days),'candidate_blocks':candidates,'replicates':2000}
            try:_,condition_blocks=paired_day_indices(condition_days,block,1,1229674+h)
            except ValueError:
                pairs.append(dict(base,status='insufficient_condition_days_or_blocks'));continue
            count=np.bincount(codes[mask],minlength=len(days));n=count[indices].sum(axis=1)
            if np.any(n==0):pairs.append(dict(base,status='insufficient_nonempty_replicates'));continue
            sums=[];observed=[]
            for name,values in [candidate,comparator]:
                y=frame.y.to_numpy()
                if kind=='point':
                    err=values-y
                    vectors={'mae_mw':abs(err),'rmse_mw':err**2,'mbe_mw':err,'nmae_percent_capacity':abs(err)*5}
                else:
                    lo,hi=values;w=hi-lo
                    cover=((y>=lo)&(y<=hi)).astype(float)
                    vectors={'picp':cover,'coverage_gap':cover-.9,'mpiw_mw':w,'interval_score_mw':w+20*np.maximum(lo-y,0)+20*np.maximum(y-hi,0)}
                sample={};point={}
                for metric,v in vectors.items():
                    daily=np.bincount(codes[mask],weights=v[mask],minlength=len(days));sample[metric]=daily[indices].sum(axis=1)/n;point[metric]=float(v[mask].mean())
                    if metric=='rmse_mw':sample[metric]=np.sqrt(sample[metric]);point[metric]=math.sqrt(point[metric])
                sums.append(sample);observed.append(point)
            for metric in sums[0]:
                effects=sums[0][metric]-sums[1][metric]
                key=f'{kind}_{candidate[0]}_minus_{comparator[0]}_{stratum}_b{block}_{metric}'
                saved[key]=effects
                lower,upper=np.quantile(effects,[.025,.975],method='linear')
                pairs.append(dict(base,status='complete',condition_candidate_blocks=condition_blocks,metric=metric,
                    observed_effect=observed[0][metric]-observed[1][metric],ci_lower=float(lower),ci_upper=float(upper),effect_sign='candidate minus comparator'))
    return pairs,saved

def january():
    verify_freeze();lock=read(OUT/'january_freeze.json')
    if lock['status']!='frozen_before_january_outcomes':raise ValueError('January lock absent')
    for key,p in [('precalibration_freeze',OUT/'precalibration_freeze.json'),('calibration_manifest',OUT/'calibration/manifest.json'),
                  ('calibration_validation',OUT/'calibration/independent_validation.json'),('quantiles',OUT/'calibration/quantiles.json')]:
        if sha(p)!=lock[key+'_sha256']:raise ValueError('January lock binding changed')
    cal=read(OUT/'calibration/manifest.json');verify_hashes(cal['artifacts'])
    path=OUT/'january';path.mkdir(exist_ok=True)
    if (path/'started.json').exists():raise ValueError('Single January attempt already started; no automatic rerun')
    atomic_json(path/'started.json',{'started_utc':utc(),'january_freeze_sha256':sha(OUT/'january_freeze.json'),'attempt':1})
    month,qc=load_month('january');save_csv(path/'observations.csv',month.reset_index());atomic_json(path/'intake_qc.json',qc)
    december=pd.read_csv(OUT/'calibration/observations.csv',index_col='observation_time',float_precision='round_trip')
    december.index=pd.DatetimeIndex(pd.to_datetime(december.index,utc=True)).tz_convert(ZONE)
    history=pd.concat([load_development(),december,month]);q=read(OUT/'calibration/quantiles.json')
    points=[];interval_metrics_all=[];uncertainty=[];qcs=[]
    for h in (4,12,96):
        emit('january_predicting',horizon=h)
        frame,pqc=frozen_predict(history,JAN,END,h);qcs.append(pqc);save_csv(path/f'h{h}_predictions.csv',frame)
        intervals,updates=make_intervals(frame,h,q,OUT/'calibration');save_csv(path/f'h{h}_intervals.csv',intervals)
        if h==4:atomic_json(path/'aci_feedback.json',updates)
        pm,im=metric_tables(frame,intervals,h);points.extend(pm);interval_metrics_all.extend(im)
        common=frame.loc[frame.eligible_common];draws={}
        for model in MODELS:
            if model=='Ridge':continue
            rows,arrays=bootstrap_pair(common,('Ridge',common.Ridge.to_numpy()),(model,common[model].to_numpy()),h,'point')
            uncertainty.extend(rows);draws.update(arrays)
        variants={f'{model}_{method}':part.loc[part.index.isin(common.index)] for (model,method),part in intervals.groupby(['model','method'])}
        static=sorted([k for k in variants if k.endswith('_static')],key=lambda x:(not x.startswith('Ridge_'),x))
        interval_pairs=list(itertools.combinations(static,2))
        if h==4:
            choice,_=recipients(h);m=choice['primary_interval_recipient'];interval_pairs.append((m+'_ACI',m+'_static'))
        for a,b in interval_pairs:
            av,bv=variants[a],variants[b]
            if not av.index.equals(common.index) or not bv.index.equals(common.index):raise ValueError('Bootstrap interval alignment failed')
            rows,arrays=bootstrap_pair(common,(a,(av.lower.to_numpy(),av.upper.to_numpy())),(b,(bv.lower.to_numpy(),bv.upper.to_numpy())),h,'interval')
            uncertainty.extend(rows);draws.update(arrays)
        np.savez_compressed(path/f'h{h}_bootstrap_replicates.npz',**draws)
        emit('january_horizon_complete',horizon=h,common_rows=len(common),**memory_mb())
    save_csv(path/'point_metrics.csv',pd.DataFrame(points));save_csv(path/'interval_metrics.csv',pd.DataFrame(interval_metrics_all))
    save_csv(path/'paired_bootstrap.csv',pd.DataFrame(uncertainty));atomic_json(path/'prediction_qc.json',qcs)
    verify_freeze();verify_hashes(cal['artifacts'])
    artifacts=bound_hashes(sorted(p for p in path.iterdir() if p.suffix in ('.json','.csv','.npz') and p.name!='manifest.json'))
    atomic_json(path/'manifest.json',{'status':'complete_pending_independent_review','completed_utc':utc(),'january_freeze_sha256':sha(OUT/'january_freeze.json'),
      'artifacts':artifacts,'December_outcomes_read':True,'January_outcomes_read':True,'model_fits':0,'parameter_refits':0,
      'point_metric_rows':len(points),'interval_metric_rows':len(interval_metrics_all),'bootstrap_summary_rows':len(uncertainty),
      'availability_assumption':'zero observation latency simulation; original interval-label semantics unverified'})
    emit('january_evaluation_complete',point_metrics=len(points),interval_metrics=len(interval_metrics_all),bootstrap_rows=len(uncertainty))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['freeze','calibrate','freeze-january','january']);args=p.parse_args()
    enforce_resources()
    with threadpool_limits(limits=1):
        {'freeze':create_freeze,'calibrate':calibrate,'freeze-january':make_january_freeze,'january':january}[args.action]()
