"""Independent arithmetic and native-prefix audit of the locked stage-3 outputs.

Does not import stage3_pipeline, stage3_rules or stage3_features. No fitting,
selection, raw holdout parsing or edits to evaluation artifacts are permitted.
"""
from __future__ import annotations
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse
import csv
import ctypes
from ctypes import wintypes
from datetime import datetime, timezone
from decimal import Decimal, ROUND_CEILING
import itertools
import json
import math
from pathlib import Path
import traceback
from zipfile import ZipFile
import joblib
import numpy as np
import pandas as pd
import pvlib
from statsmodels.tsa.statespace.sarimax import SARIMAX
from threadpoolctl import threadpool_limits
from research_runtime import ROOT,sha,atomic_json,memory_mb
from feature_engine import load_development

OUT=ROOT/'evidence/stage3_20261014'
ZONE='Asia/Shanghai';STEP=pd.Timedelta(minutes=15)
DEC=pd.Timestamp('2018-12-01',tz=ZONE);JAN=pd.Timestamp('2019-01-01',tz=ZONE);END=pd.Timestamp('2019-02-01',tz=ZONE)
MODELS=['persistence','seasonal_naive','SARIMA','ExtraTrees','LightGBM','CatBoost','Ridge']
TREES=['ExtraTrees','LightGBM','CatBoost']

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def emit(label,**kw):print(json.dumps({'event':label,**kw}),flush=True)

class Audit:
    def __init__(self):self.checks=[]
    def check(self,name,condition,**detail):
        record={'check':name,'passed':bool(condition),**detail};self.checks.append(record)
        if not condition:raise AssertionError(name)
    def close(self,name,actual,expected,atol=1e-9,rtol=1e-10):
        a=np.asarray(actual,float);b=np.asarray(expected,float)
        ok=a.shape==b.shape and np.allclose(a,b,atol=atol,rtol=rtol,equal_nan=True)
        finite=np.isfinite(a)&np.isfinite(b) if a.shape==b.shape else np.array([],bool)
        error=float(np.max(np.abs(a[finite]-b[finite]))) if np.any(finite) else 0.
        self.check(name,ok,values=int(a.size),max_absolute_error=error)
    def hashes(self,mapping,prefix):
        for rel,expected in mapping.items():self.check(prefix+': '+rel,sha(ROOT/rel)==expected)

def observations(path):
    f=pd.read_csv(path,float_precision='round_trip')
    f.index=pd.DatetimeIndex(pd.to_datetime(f.pop('observation_time'),utc=True)).tz_convert(ZONE)
    return f

def predictions(path):
    f=pd.read_csv(path,float_precision='round_trip')
    for c in ['target_time','origin_time','tree_latest_source_time','benchmark_latest_source_time']:
        if c in f:f[c]=pd.to_datetime(f[c],utc=True).dt.tz_convert(ZONE)
    f.index=pd.DatetimeIndex(f.target_time,name='target_index')
    return f

def independent_features(history,targets,h):
    """Direct indexed windows; no production shift/rolling feature functions."""
    positions=history.index.get_indexer(targets);origins=positions-h
    if np.any(origins<96):raise ValueError('Insufficient past history')
    power=history.power.to_numpy(float).copy()
    power[(~np.isfinite(power))|(power<0)|(power>20)]=np.nan
    channels={}
    for c in ['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_windspeed']:
        x=history[c].to_numpy(float).copy();x[~np.isfinite(x)]=np.nan
        if c in ['lmd_totalirrad','lmd_diffuseirrad','lmd_windspeed']:x[x<0]=np.nan
        if c=='lmd_pressure':x[x<=0]=np.nan
        channels[c]=x
    wind=history.lmd_winddirection.to_numpy(float).copy()
    wind[(~np.isfinite(wind))|(wind<0)|(wind>360)]=np.nan
    channels['lmd_winddirection_sin']=np.sin(wind*np.pi/180)
    channels['lmd_winddirection_cos']=np.cos(wind*np.pi/180)
    fraction=(targets.hour*60+targets.minute+targets.second/60)/1440
    annual=(targets.dayofyear-1+fraction)/np.where(targets.is_leap_year,366,365)
    solar=pvlib.solarposition.get_solarposition(targets,latitude=38.18306,longitude=117.45722,
        altitude=0.,pressure=101325.,temperature=12.,method='nrel_numpy')
    fields={'time_of_day_sin':np.sin(fraction*2*np.pi),'time_of_day_cos':np.cos(fraction*2*np.pi),
        'fractional_day_of_year_sin':np.sin(annual*2*np.pi),'fractional_day_of_year_cos':np.cos(annual*2*np.pi),
        'solar_elevation_geometric':solar.elevation.to_numpy(),
        'solar_azimuth_sin':np.sin(solar.azimuth.to_numpy()*np.pi/180),
        'solar_azimuth_cos':np.cos(solar.azimuth.to_numpy()*np.pi/180)}
    for lag in (1,2,4,8,12,24,48,96):fields[f'power_lag_{lag}']=power[origins-lag]
    for w in (4,12,96):
        data=power[origins[:,None]-np.arange(w,0,-1)]
        fields[f'power_roll_mean_{w}']=np.mean(data,axis=1)
        fields[f'power_roll_std_{w}']=np.std(data,axis=1,ddof=1)
    for channel,values in channels.items():
        for lag in (1,4,12,96):fields[f'{channel}_lag_{lag}']=values[origins-lag]
        for w in (4,12):fields[f'{channel}_roll_mean_{w}']=np.mean(values[origins[:,None]-np.arange(w,0,-1)],axis=1)
    features=pd.DataFrame(fields,index=targets)
    diagnostics={'y':power[positions],'persistence':power[origins],'seasonal_naive':power[positions-96],
        'realised_ramp_mw':np.abs(power[positions]-power[positions-1]),'daylight':solar.elevation.to_numpy()>0}
    issue=np.isfinite(features).all(axis=1).to_numpy()&np.isfinite(diagnostics['persistence'])&np.isfinite(diagnostics['seasonal_naive'])
    diagnostics['eligible_forecast']=issue;diagnostics['eligible_common']=issue&np.isfinite(diagnostics['y'])
    return features,diagnostics,power

def native_numeric_features(history,targets,h,features,power,audit=None,tag=''):
    """Preserve the training implementation's incremental rolling arithmetic.

    All features are independently checked before using the training arithmetic.
    Last-bit mean differences and near-zero standard-deviation residuals can
    change tree paths at thresholds; bit-level reproduction is therefore needed.
    """
    result=features.copy();origins=history.index.get_indexer(targets)-h
    fraction=(targets.hour+targets.minute/60+targets.second/3600)/24
    annual=(targets.dayofyear-1+fraction)/np.where(targets.is_leap_year,366.,365.)
    for name,x in [('time_of_day',fraction),('fractional_day_of_year',annual)]:
        result[name+'_sin']=np.sin(2*np.pi*x);result[name+'_cos']=np.cos(2*np.pi*x)
    solar=pvlib.solarposition.get_solarposition(targets,latitude=38.18306,longitude=117.45722,
        altitude=0.,pressure=101325.,temperature=12.,method='nrel_numpy')
    result['solar_azimuth_sin']=np.sin(np.deg2rad(solar.azimuth.to_numpy()))
    result['solar_azimuth_cos']=np.cos(np.deg2rad(solar.azimuth.to_numpy()))
    for w in (4,12,96):
        name=f'power_roll_std_{w}'
        native=pd.Series(power).shift(1).rolling(w,min_periods=w).std(ddof=1).to_numpy()[origins]
        if audit is not None:
            audit.close(tag+f' direct-window variance w{w}',features[name].to_numpy()**2,native**2,atol=1e-10,rtol=1e-10)
            audit.check(tag+f' numeric rolling precision recorded w{w}',True,
                maximum_standard_deviation_difference_mw=float(np.nanmax(np.abs(features[name].to_numpy()-native))))
        result[name]=native
        result[f'power_roll_mean_{w}']=pd.Series(power).shift(1).rolling(w,min_periods=w).mean().to_numpy()[origins]
    weather=history[['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_windspeed','lmd_winddirection']].astype(float).replace([np.inf,-np.inf],np.nan)
    for c in ('lmd_totalirrad','lmd_diffuseirrad','lmd_windspeed'):weather[c]=weather[c].where(weather[c]>=0)
    weather['lmd_pressure']=weather.lmd_pressure.where(weather.lmd_pressure>0)
    wind=weather.pop('lmd_winddirection');wind=wind.where(wind.between(0,360))
    weather['lmd_winddirection_sin']=np.sin(np.deg2rad(wind));weather['lmd_winddirection_cos']=np.cos(np.deg2rad(wind))
    for c in weather:
        for lag in (1,4,12,96):result[f'{c}_lag_{lag}']=weather[c].to_numpy()[origins-lag]
        for w in (4,12):result[f'{c}_roll_mean_{w}']=weather[c].shift(1).rolling(w,min_periods=w).mean().to_numpy()[origins]
    if audit is not None:
        other=[c for c in result if not c.startswith('power_roll_std')]
        audit.close(tag+' independent direct features excluding variance',result[other],features[other],atol=1e-10,rtol=1e-10)
    return result

def independently_decode_window(lines,begin,end):
    """Second source parser; timestamp gate precedes decoding any numeric fields."""
    names=next(lines).decode('utf-8-sig').strip().split(',')
    wanted=['power','lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_winddirection','lmd_windspeed']
    locations=[names.index(c) for c in wanted];unique={};conflicts=set();identical=0;malformed=[]
    for line in lines:
        if not line.strip():continue
        first,_,_=line.partition(b',');stamp=pd.to_datetime(first.decode('ascii'),utc=True).tz_convert(ZONE)
        if stamp<begin or stamp>=end:continue
        if stamp in unique:
            if unique[stamp]==line:identical+=1
            else:conflicts.add(stamp)
        else:unique[stamp]=line
    rows=[];times=[]
    for stamp,line in sorted(unique.items()):
        if stamp in conflicts:continue
        fields=next(csv.reader([line.decode('utf-8').strip()]))
        if len(fields)!=len(names):malformed.append(stamp.isoformat());continue
        row=[]
        for column in locations:
            try:x=float(fields[column])
            except ValueError:x=float('nan')
            row.append(x if math.isfinite(x) else float('nan'))
        rows.append(row);times.append(stamp)
    expected=pd.date_range(begin,end,freq=STEP,inclusive='left')
    frame=pd.DataFrame(rows,index=pd.DatetimeIndex(times),columns=wanted).reindex(expected)
    return frame,{'source_unique_timestamps':len(unique),'identical_duplicates_collapsed':identical,
        'conflicting_timestamps':[t.isoformat() for t in sorted(conflicts)],'malformed_timestamps':malformed,
        'missing_source_rows':sum(t not in unique for t in expected)}

def verify_source(a,path,begin,end):
    archive=ROOT/'data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip'
    a.check(path.name+' source archive hash',sha(archive)==read(OUT/'precalibration_freeze.json')['archive_sha256'])
    with ZipFile(archive) as z:
        with z.open('station01.csv') as stream:independent,counts=independently_decode_window(iter(stream),begin,end)
    saved=observations(path/'observations.csv');qc=read(path/'intake_qc.json')
    a.check(path.name+' exact saved observation grid',saved.index.equals(independent.index))
    a.close(path.name+' raw-source numeric fidelity',saved[independent.columns],independent,atol=0,rtol=0)
    for key,value in counts.items():a.check(path.name+' intake '+key,qc[key]==value)
    a.check(path.name+' no NWP or imputation',qc['nwp_numeric_values_parsed'] is False and qc['target_imputation'] is False)
    for col in independent:a.check(path.name+' nonfinite '+col,qc['nonfinite_by_column'][col]==int((~np.isfinite(independent[col])).sum()))
    a.check(path.name+' invalid target count',qc['invalid_power_rows']==int((~np.isfinite(independent.power)|~independent.power.between(0,20)).sum()))

def verify_forecasts(a,path,history,h,begin,end,native=True):
    f=predictions(path/f'h{h}_predictions.csv');tag=f'{path.name} h{h}'
    expected=pd.date_range(begin,end,freq=STEP,inclusive='left')
    a.check(tag+' regular target grid',f.index.equals(expected))
    a.check(tag+' target/origin alignment',bool((f.origin_time==f.target_time-h*STEP).all()))
    a.check(tag+' tree past-source timing',bool((f.tree_latest_source_time==f.origin_time-STEP).all()))
    a.check(tag+' benchmark timing',bool((f.benchmark_latest_source_time==f.origin_time).all()))
    a.check(tag+' station and horizon identity',bool((f.station=='Station01').all() and (f.horizon_steps==h).all()))
    features,diagnostics,power=independent_features(history,f.index,h)
    features=native_numeric_features(history,f.index,h,features,power,a,tag)
    for c,values in diagnostics.items():a.close(tag+' independent '+c,f[c],values)
    valid=diagnostics['eligible_forecast']
    for model in MODELS:
        a.close(tag+' clipping '+model,f[model],np.clip(f[model+'_raw'],0,20))
        a.check(tag+' finite common '+model,bool(np.isfinite(f.loc[f.eligible_common,model]).all()))
    for tree in TREES:
        p=ROOT/f'evidence/development_models/models/{tree}_h{h}_final.joblib';meta=read(p.with_suffix('.json'))
        a.check(tag+' frozen tree provenance '+tree,pd.Timestamp(meta['fit_label_max_time'])<f.origin_time.min() and sha(p)==meta['model_sha256'])
        m=joblib.load(p);x=features.loc[valid,meta['features']]
        result=m.predict(x,thread_count=8) if tree=='CatBoost' else m.predict(x)
        a.close(tag+' native tree independent windows '+tree,f.loc[valid,tree+'_raw'],result,atol=1e-8)
        del m
    c=next(x for x in read(ROOT/'evidence/development_stacking/coefficients.json') if x['horizon_steps']==h and x['fold']=='final_pre_December')
    a.check(tag+' Ridge strict prior labels',pd.Timestamp(c['fit_label_max_time'])<f.origin_time.min())
    dot=np.array([math.fsum(float(v)*float(w) for v,w in zip(row,c['raw_mw_coefficients']))+c['raw_mw_intercept'] for row in f.loc[valid,TREES].to_numpy()])
    a.close(tag+' independent Ridge scalar equation',f.loc[valid,'Ridge_raw'],dot)
    if h==96:a.close(tag+' identical 24h naive equations',f.persistence,f.seasonal_naive,atol=0,rtol=0)
    selection=read(ROOT/f'evidence/sarima/final_selection_h{h}.json');fit=selection['fitted']
    a.check(tag+' SARIMA frozen fit and selection dates',max(pd.Timestamp(fit['max_training_label']),pd.Timestamp(selection['selection_label_max_time']))<f.origin_time.min())
    if native:
        order,seasonal=fit['signature']['candidate']
        for i in (0,len(f)//2,len(f)-1):
            origin=f.origin_time.iloc[i];last=history.index.get_loc(origin)
            model=SARIMAX(power[:last+1],order=tuple(order),seasonal_order=tuple(seasonal),trend='n',
                enforce_stationarity=True,enforce_invertibility=True,simple_differencing=False)
            result=model.filter(np.asarray(fit['params']),cov_type='none',low_memory=True)
            value=float(np.asarray(result.get_forecast(steps=h).predicted_mean)[-1])
            a.close(tag+f' native SARIMA prefix row {i}',f.SARIMA_raw.iloc[i],value,atol=1e-9)
            del result,model
            emit('native_prefix_verified',phase=path.name,horizon=h,row=i)
    qc=next(x for x in read(path/'prediction_qc.json') if x['horizon_steps']==h)
    for key,value in [('planned_grid_rows',len(f)),('issued_forecast_rows',int(valid.sum())),('common_rows',int(f.eligible_common.sum())),('excluded_rows',int((~f.eligible_common).sum()))]:
        a.check(tag+' QC '+key,qc[key]==value)
    a.check(tag+' no refits',qc['models_refitted']==0)
    a.check(tag+' resource memory',qc['rss_mb']<=16*1024)
    for m in MODELS:
        count=int(((f[m+'_raw']!=f[m])&valid).sum())
        a.check(tag+' raw clipping count '+m,qc['raw_clipped_counts'][m]==count)
        a.check(tag+' no forecast losses '+m,qc['prediction_failures_on_planned_cohort'][m]==0)
    return f

def exact_radius(scores,alpha):
    if not scores or not 0<=alpha<=1 or not all(math.isfinite(x) and x>=0 for x in scores):raise ValueError('Invalid radius inputs')
    if alpha==1:return 0.,0
    rank=int((Decimal(len(scores)+1)*(Decimal(1)-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    return (math.inf if rank>len(scores) else sorted(scores)[rank-1]),rank

def verify_calibration(a,path,frames):
    qs=read(path/'quantiles.json');keys={(x['horizon_steps'],x['model']) for x in qs}
    expected={(4,'SARIMA'),(4,'ExtraTrees'),(4,'Ridge'),(12,'ExtraTrees'),(12,'Ridge'),(96,'ExtraTrees'),(96,'Ridge')}
    a.check('calibration seven unique frozen recipients',len(qs)==7 and keys==expected)
    for h,f in frames.items():
        pool=f.loc[f.eligible_common & (f.index<JAN-h*STEP)]
        saved=predictions(path/f'h{h}_scores.csv')
        a.check(f'h{h} exact strict calibration cohort',saved.index.equals(pool.index))
        a.check(f'h{h} enough calibration days',len(pool)>=100 and pool.index.normalize().nunique()>=7)
        for q in [q for q in qs if q['horizon_steps']==h]:
            m=q['model'];tag=f'calibration h{h} {m}'
            residual=np.abs(pool.y.to_numpy()-pool[m].to_numpy());radius,rank=exact_radius(residual.tolist(),.1)
            a.close(tag+' scores from clipped forecasts',saved[m+'_score'],residual)
            a.close(tag+' exact ranked radius',q['q_mw'],radius)
            a.check(tag+' finite-sample rank',q['rank']==rank)
            a.check(tag+' sample metadata',q['n']==len(pool) and q['days']==pool.index.normalize().nunique())
            a.check(tag+' latest label and cutoff',pd.Timestamp(q['maximum_label'])==pool.index.max() and pd.Timestamp(q['cutoff_exclusive'])==JAN-h*STEP and pool.index.max()<JAN-h*STEP)
            a.check(tag+' tail purged',q['excluded_tail_grid_rows']==h)
    return qs

def strata(f,h):
    t=read(ROOT/'evidence/development_comparison/ramp_thresholds.json')[str(h)]['final']
    ramp=f.realised_ramp_mw.to_numpy();day=f.daylight.to_numpy(bool)
    masks={'all_hours':np.ones(len(f),bool),'daylight':day,'night':~day,
        'ramp_low_all_hours':np.less_equal(ramp,t['low_upper_mw']),
        'ramp_medium_all_hours':np.greater(ramp,t['low_upper_mw'])&np.less_equal(ramp,t['medium_upper_mw']),
        'ramp_high_all_hours':np.greater(ramp,t['medium_upper_mw'])}
    for key in list(masks):
        if key.endswith('_all_hours'):masks[key.replace('_all_hours','_daylight')]=masks[key]&day
    return masks

def scalar_point(y,pred):
    error=[float(p)-float(t) for t,p in zip(y,pred)];n=len(error)
    absolute=math.fsum(abs(e) for e in error)/n
    return {'mae_mw':absolute,'rmse_mw':math.sqrt(math.fsum(e*e for e in error)/n),
        'mbe_mw':math.fsum(error)/n,'nmae_percent_capacity':absolute*5}

def scalar_interval(y,lower,upper):
    triples=list(zip(y,lower,upper));n=len(triples)
    cover=sum(lo<=v<=hi for v,lo,hi in triples)/n
    widths=[float(hi)-float(lo) for v,lo,hi in triples]
    scores=[hi-lo+(20*(lo-v) if v<lo else 20*(v-hi) if v>hi else 0) for v,lo,hi in triples]
    return {'picp':cover,'coverage_gap':cover-.9,'mpiw_mw':math.fsum(widths)/n,'interval_score_mw':math.fsum(scores)/n}

def verify_intervals_and_metrics(a,path,frames,quantiles):
    point=pd.read_csv(path/'point_metrics.csv',float_precision='round_trip')
    scores=pd.read_csv(path/'interval_metrics.csv',float_precision='round_trip')
    expected_points=[];expected_intervals=[];variants={}
    for h,f in frames.items():
        table=predictions(path/f'h{h}_intervals.csv');variants[h]={}
        expected_variants={(q['model'],'static') for q in quantiles if q['horizon_steps']==h}
        if h==4:expected_variants.add(('SARIMA','ACI'))
        a.check(f'h{h} exact interval variants',set(table.groupby(['model','method']).groups)==expected_variants)
        for (model,method),v in table.groupby(['model','method'],sort=False):
            tag=f'h{h} {model} {method}';variants[h][model+'_'+method]=v
            expected=f.loc[f.eligible_forecast] if method=='ACI' else f
            a.check(tag+' issuance targets',v.index.equals(expected.index))
            a.close(tag+' target values',v.y,expected.y)
            a.close(tag+' eligible cohort',v.eligible_common,expected.eligible_common)
            a.close(tag+' point forecast',v.prediction,expected[model])
            a.close(tag+' raw lower',v.unclipped_lower,v.prediction-v.radius_mw)
            a.close(tag+' raw upper',v.unclipped_upper,v.prediction+v.radius_mw)
            a.close(tag+' bounded lower',v.lower,np.maximum(0,v.unclipped_lower))
            a.close(tag+' bounded upper',v.upper,np.minimum(20,v.unclipped_upper))
            a.check(tag+' ordered and physically bounded',bool(((v.lower>=0)&(v.upper<=20)&(v.lower<=v.upper)).loc[v.eligible_common].all()))
            if method=='static':
                q=next(q for q in quantiles if q['horizon_steps']==h and q['model']==model)
                a.close(tag+' frozen December radius',v.radius_mw,np.full(len(v),q['q_mw']))
                a.close(tag+' alpha .1',v.alpha_issued,np.full(len(v),.1))
        common=f.loc[f.eligible_common]
        for stratum,mask in strata(common,h).items():
            sub=common.loc[mask]
            if sub.empty:continue
            for model in MODELS:
                expected_points.append((h,model,stratum))
                r=point.loc[(point.horizon_steps==h)&(point.model==model)&(point.stratum==stratum)]
                a.check(f'h{h} {model} {stratum} point unique row',len(r)==1)
                r=r.iloc[0];a.check(f'h{h} {model} {stratum} denominator',r.n==len(sub) and r.represented_days==sub.index.normalize().nunique())
                for metric,value in scalar_point(sub.y,sub[model]).items():a.close(f'h{h} {model} {stratum} {metric}',r[metric],value)
            for label,v in variants[h].items():
                model,method=label.rsplit('_',1);v=v.loc[v.index.isin(sub.index)]
                a.check(f'h{h} {label} {stratum} paired rows',v.index.equals(sub.index))
                expected_intervals.append((h,model,method,stratum))
                r=scores.loc[(scores.horizon_steps==h)&(scores.model==model)&(scores.method==method)&(scores.stratum==stratum)]
                a.check(f'h{h} {label} {stratum} unique metric',len(r)==1)
                r=r.iloc[0];a.check(f'h{h} {label} {stratum} denominator',r.n==len(v) and r.represented_days==v.index.normalize().nunique())
                a.check(f'h{h} {label} {stratum} degeneracy counts',r.full_range_count==int(((v.lower==0)&(v.upper==20)).sum()) and r.singleton_count==int((v.lower==v.upper).sum()))
                for metric,value in scalar_interval(v.y,v.lower,v.upper).items():a.close(f'h{h} {label} {stratum} {metric}',r[metric],value)
    a.check('point metric complete keyset',len(point)==len(expected_points) and set(zip(point.horizon_steps,point.model,point.stratum))==set(expected_points))
    a.check('interval metric complete keyset',len(scores)==len(expected_intervals) and set(zip(scores.horizon_steps,scores.model,scores.method,scores.stratum))==set(expected_intervals))
    return variants

def replay_aci(a,frame,issued,feedback,pool):
    """Independent event replay using scalar alpha and a list of pending targets."""
    alpha=.1;pending=[];expected_updates=[];issued_by_time={r.target_time:r for r in issued.itertuples()}
    def mature(now):
        nonlocal alpha,pending
        for target in sorted(t for t in pending if t<=now):
            r=issued_by_time[target];actual=frame.loc[target,'y'];before=alpha
            if not math.isfinite(actual):status='missing_no_update';miss=None;hit=False
            else:
                status='updated';miss=int(actual<r.lower or actual>r.upper)
                unbounded=alpha+.005*(.1-miss);hit=unbounded<0 or unbounded>1;alpha=max(0.,min(1.,unbounded))
            expected_updates.append({'target':target,'observed_at':now,'status':status,'miss':miss,'projection_hit':hit,'alpha_before':before,'alpha_after':alpha})
            pending.remove(target)
    for row in frame.itertuples():
        mature(row.origin_time)
        if not row.eligible_forecast:continue
        item=issued_by_time[row.target_time];tag='ACI '+row.target_time.isoformat()
        radius,_=exact_radius(pool,alpha)
        a.close(tag+' causal alpha',item.alpha_issued,alpha,atol=1e-13,rtol=0)
        a.close(tag+' fixed December radius',item.radius_mw,radius)
        a.check(tag+' four-step target',item.target_time==item.origin_time+4*STEP)
        pending.append(row.target_time)
    for t in sorted(pending.copy()):mature(t)
    a.check('ACI exactly one feedback per issued target',len(feedback)==len(expected_updates)==len(issued) and len({x['target'] for x in feedback})==len(issued))
    for actual,expected in zip(feedback,expected_updates):
        tag='ACI feedback '+expected['target'].isoformat()
        a.check(tag+' maturity and identity',pd.Timestamp(actual['target'])==expected['target'] and pd.Timestamp(actual['observed_at'])==expected['observed_at'] and expected['observed_at']>=expected['target'])
        a.check(tag+' status',all(actual[k]==expected[k] for k in ('status','miss','projection_hit')))
        a.close(tag+' alpha before',actual['alpha_before'],expected['alpha_before'],atol=1e-13,rtol=0)
        a.close(tag+' alpha after',actual['alpha_after'],expected['alpha_after'],atol=1e-13,rtol=0)

def independent_day_draws(days,block,h):
    starts=[i for i in range(len(days)-block+1) if all(days[i+j]==days[i]+pd.Timedelta(days=j) for j in range(block))]
    if len(days)<10 or len(starts)<5:raise ValueError('Insufficient days or blocks')
    rng=np.random.Generator(np.random.PCG64(1229674+h))
    chosen=rng.choice(np.asarray(starts),size=(2000,math.ceil(len(days)/block)),replace=True)
    rows=np.array([[i+j for i in row for j in range(block)][:len(days)] for row in chosen],dtype=np.int64)
    return rows,len(starts)

def verify_bootstrap(a,path,frames,variants):
    summary=pd.read_csv(path/'paired_bootstrap.csv',float_precision='round_trip')
    expected_count=0
    for h,f in frames.items():
        f=f.loc[f.eligible_common];dates=f.index.normalize();days=sorted(dates.unique());masks=strata(f,h)
        point_pairs=[('point','Ridge',m) for m in MODELS if m!='Ridge']
        static=sorted([v for v in variants[h] if v.endswith('_static')],key=lambda s:(not s.startswith('Ridge_'),s))
        pairs=point_pairs+[('interval',x,y) for x,y in itertools.combinations(static,2)]
        if h==4:pairs.append(('interval','SARIMA_ACI','SARIMA_static'))
        data=np.load(path/f'h{h}_bootstrap_replicates.npz',allow_pickle=False);expected_arrays=set()
        for block in (3,1,7):
            draws,candidates=independent_day_draws(days,block,h);key=f'indices_b{block}';expected_arrays.add(key)
            a.close(f'h{h} b{block} exact paired seeded day draws',data[key],draws,atol=0,rtol=0)
            for stratum,mask in masks.items():
                condition_days=[d for d in days if bool(np.any(mask&(dates==d)))]
                condition_blocks=sum(all(condition_days[i+j]==condition_days[i]+pd.Timedelta(days=j) for j in range(block)) for i in range(max(0,len(condition_days)-block+1)))
                sufficient=len(condition_days)>=10 and condition_blocks>=5
                samples={r:np.concatenate([np.flatnonzero(mask&(dates==days[d])) for d in draws[r]]) for r in (0,999,1999)}
                for kind,candidate,comparator in pairs:
                    selected=summary.loc[(summary.horizon_steps==h)&(summary.block_days==block)&(summary.stratum==stratum)&(summary.kind==kind)&(summary.candidate==candidate)&(summary.comparator==comparator)]
                    tag=f'h{h} b{block} {stratum} {candidate}-{comparator}'
                    metrics=['mae_mw','rmse_mw','mbe_mw','nmae_percent_capacity'] if kind=='point' else ['picp','coverage_gap','mpiw_mw','interval_score_mw']
                    if not sufficient:
                        expected_count+=1
                        a.check(tag+' explicit insufficiency',len(selected)==1 and selected.status.iloc[0]=='insufficient_condition_days_or_blocks');continue
                    expected_count+=4
                    a.check(tag+' complete metric records',len(selected)==4 and set(selected.metric)==set(metrics) and (selected.status=='complete').all())
                    a.check(tag+' sampling denominators',bool(((selected.n==int(mask.sum()))&(selected.eligible_days==len(condition_days))&(selected.resampled_calendar_days==len(days))&(selected.candidate_blocks==candidates)&(selected.condition_candidate_blocks==condition_blocks)&(selected.replicates==2000)).all()))
                    observed=[];recomputed=[]
                    for label in (candidate,comparator):
                        if kind=='point':
                            values=f[label].to_numpy();observed.append(scalar_point(f.y.to_numpy()[mask],values[mask]))
                            recomputed.append({i:scalar_point(f.y.to_numpy()[rows],values[rows]) for i,rows in samples.items()})
                        else:
                            v=variants[h][label].loc[f.index];lo=v.lower.to_numpy();hi=v.upper.to_numpy()
                            observed.append(scalar_interval(f.y.to_numpy()[mask],lo[mask],hi[mask]))
                            recomputed.append({i:scalar_interval(f.y.to_numpy()[rows],lo[rows],hi[rows]) for i,rows in samples.items()})
                    for metric in metrics:
                        record=selected.loc[selected.metric==metric].iloc[0]
                        key=f'{kind}_{candidate}_minus_{comparator}_{stratum}_b{block}_{metric}';expected_arrays.add(key)
                        effects=data[key];a.check(tag+' '+metric+' finite 2000 draws',effects.shape==(2000,) and np.isfinite(effects).all())
                        # Linear percentile interpolation written explicitly, separate from np.quantile.
                        ordered=sorted(float(x) for x in effects);bounds=[]
                        for probability in (.025,.975):
                            index=(len(ordered)-1)*probability;low=math.floor(index);fraction=index-low
                            bounds.append(ordered[low]+fraction*(ordered[low+1]-ordered[low]))
                        a.close(tag+' '+metric+' percentile bounds',[record.ci_lower,record.ci_upper],bounds)
                        a.close(tag+' '+metric+' observed difference',record.observed_effect,observed[0][metric]-observed[1][metric])
                        a.check(tag+' '+metric+' sign label',record.effect_sign=='candidate minus comparator')
                        for i in samples:
                            a.close(tag+f' {metric} explicit row-array draw {i}',effects[i],recomputed[0][i][metric]-recomputed[1][i][metric])
            emit('bootstrap_verified',horizon=h,block=block)
        a.check(f'h{h} exact saved bootstrap array inventory',set(data.files)==expected_arrays);data.close()
    a.check('bootstrap complete summary inventory',len(summary)==expected_count)

def resource_limit():
    if os.name=='nt':
        k=ctypes.WinDLL('kernel32',use_last_error=True);k.GetCurrentProcess.restype=wintypes.HANDLE
        k.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
        if not k.SetProcessAffinityMask(k.GetCurrentProcess(),(1<<min(8,os.cpu_count()))-1):raise OSError(ctypes.get_last_error())
    if memory_mb()['rss_mb']>16*1024:raise MemoryError('16 GB review ceiling')

def main(phase):
    path=OUT/phase;a=Audit();destination=path/'independent_validation.json'
    if destination.exists():raise ValueError('Audit receipt exists; preserve it and investigate before rerunning')
    record={'phase':phase,'started_utc':datetime.now(timezone.utc).isoformat(),'script_sha256':sha(Path(__file__)),
        'December_outcomes_read':True,'January_outcomes_read':phase=='january','model_fits':0,
        'independence':'Separate source parser, direct-window features and variance checks, scalar metrics, Decimal rank, list-based ACI replay, explicit row-array bootstrap samples; native pandas arithmetic retained for tree numeric fidelity; native saved estimators and SARIMAX prefix API.',
        'scope':'All forecast/metric/interval rows; all seeded draw indices and CI arithmetic; bootstrap effect row reconstruction for draws 0, 999 and 1999; native SARIMA first/middle/last per horizon.'}
    try:
        resource_limit();freeze=read(OUT/'precalibration_freeze.json');a.hashes(freeze['artifact_hashes'],'precalibration frozen')
        manifest=read(path/'manifest.json');a.hashes(manifest['artifacts'],phase+' artifact')
        a.check('precalibration self binding',sha(Path(__file__))==freeze['artifact_hashes']['research\\verify_stage3.py'] if 'research\\verify_stage3.py' in freeze['artifact_hashes'] else sha(Path(__file__))==freeze['artifact_hashes']['research/verify_stage3.py'])
        record['input_manifest_sha256']=sha(path/'manifest.json');record['precalibration_freeze_sha256']=sha(OUT/'precalibration_freeze.json')
        december=observations(OUT/'calibration/observations.csv');history=pd.concat([load_development(),december])
        if phase=='january':
            lock=read(OUT/'january_freeze.json')
            for key,rel in [('precalibration_freeze','precalibration_freeze.json'),('calibration_manifest','calibration/manifest.json'),('calibration_validation','calibration/independent_validation.json'),('quantiles','calibration/quantiles.json')]:
                a.check('January frozen '+key,sha(OUT/rel)==lock[key+'_sha256'])
            a.check('single January attempt',read(path/'started.json')['attempt']==1)
            a.hashes(read(OUT/'calibration/manifest.json')['artifacts'],'calibration retained')
            history=pd.concat([history,observations(path/'observations.csv')]);begin,end=JAN,END
        else:begin,end=DEC,JAN
        verify_source(a,path,begin,end)
        a.check('allowed history endpoint',history.index.max()==end-STEP and history.index.equals(pd.date_range(history.index.min(),end,freq=STEP,inclusive='left')))
        frames={}
        for h in (4,12,96):
            frames[h]=verify_forecasts(a,path,history,h,begin,end)
            emit('forecast_audit_complete',phase=phase,horizon=h,checks=len(a.checks));resource_limit()
        if phase=='calibration':verify_calibration(a,path,frames)
        else:
            q=read(OUT/'calibration/quantiles.json');variants=verify_intervals_and_metrics(a,path,frames,q)
            pool=pd.read_csv(OUT/'calibration/h4_scores.csv',float_precision='round_trip').SARIMA_score.tolist()
            replay_aci(a,frames[4],variants[4]['SARIMA_ACI'],read(path/'aci_feedback.json'),pool)
            emit('metrics_and_aci_verified',checks=len(a.checks));verify_bootstrap(a,path,frames,variants)
        a.hashes(freeze['artifact_hashes'],'final frozen');a.hashes(manifest['artifacts'],'final output')
        record['status']='passed'
    except Exception as exc:
        record.update(status='failed',error=f'{type(exc).__name__}: {exc}',traceback=traceback.format_exc())
        raise
    finally:
        record.update(completed_utc=datetime.now(timezone.utc).isoformat(),checks_passed=sum(x['passed'] for x in a.checks),
            checks_failed=sum(not x['passed'] for x in a.checks),checks=a.checks,**memory_mb())
        atomic_json(destination,record)
        emit('independent_audit',phase=phase,status=record.get('status'),passed=record['checks_passed'],failed=record['checks_failed'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=['calibration','january']);args=p.parse_args()
    with threadpool_limits(limits=1):main(args.phase)
