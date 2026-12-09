"""Reproducible development-only nested trees, fixed ablations and final selection.

No calibration/test loading. Every model call selects named predictor columns.
Saved outer OOF and retrospective final-search evidence have separate identities.
"""
from __future__ import annotations
from research_runtime import ROOT, THREADS, atomic_json, environment, memory_mb, model_slot, sha
import argparse
import gc
import hashlib
import itertools
import json
import random
import time
import warnings
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor
from feature_engine import build_features, feature_groups

PROTOCOL_PATH=ROOT/'protocol/protocol.json'
P=json.loads(PROTOCOL_PATH.read_text(encoding='utf-8'))
FAMILIES=['ExtraTrees','LightGBM','CatBoost']
GROUPS=['F1','F2','F3']
TZ='Asia/Shanghai'
OUT=ROOT/'evidence/development_models'
RUN_ID='development_trees_v1'

def stamp(s): return pd.Timestamp(s,tz=TZ)

def metrics(y,pred):
    error=np.asarray(pred,dtype=float)-np.asarray(y,dtype=float)
    if not len(error) or not np.isfinite(error).all():
        raise ValueError('Need nonempty finite common-cohort predictions')
    return {'n':len(error),'mae_mw':float(np.abs(error).mean()),
            'rmse_mw':float(np.sqrt(np.square(error).mean())),
            'nmae_percent_capacity':float(5*np.abs(error).mean()),
            'mbe_mw':float(error.mean())}

def candidates(family,h):
    default=P['tree_fixed_defaults'][family]
    space=P['tree_search_spaces'][family]
    combinations=[dict(zip(space,v)) for v in itertools.product(*space.values())]
    combinations=[x for x in combinations if any(default[k]!=v for k,v in x.items())]
    chosen=random.Random(P['search']['base_seed']+h).sample(combinations,15)
    return [dict(default)]+[dict(default,**x) for x in chosen]

def make_model(family,config):
    settings=dict(config)
    seed=P['search']['base_seed']
    if family=='ExtraTrees':return ExtraTreesRegressor(**settings,random_state=seed,n_jobs=THREADS)
    if family=='LightGBM':return LGBMRegressor(**settings,random_state=seed,n_jobs=THREADS)
    if family=='CatBoost':return CatBoostRegressor(**settings,random_seed=seed,thread_count=THREADS)
    raise ValueError(family)

def inner_blocks(outer_start,h):
    cutoff=outer_start-pd.Timedelta(minutes=15*h)
    return [(cutoff-pd.Timedelta(days=18-6*i),cutoff-pd.Timedelta(days=12-6*i)) for i in range(3)]

def monthly_blocks(h,final=False):
    limits=[stamp(x) for x in ('2018-09-01','2018-10-01','2018-11-01','2018-12-01')]
    cutoff=limits[-1]-pd.Timedelta(minutes=15*h)
    return [(b,min(e,cutoff) if final else e) for b,e in zip(limits[:-1],limits[1:])]

def partitions(frame,b,e,h):
    cutoff=b-pd.Timedelta(minutes=15*h)
    train=frame.loc[frame.index<cutoff]
    valid=frame.loc[(frame.index>=b)&(frame.index<e)]
    if len(train)<7*96 or len(valid)<3*96:
        raise ValueError(f'Insufficient common eligible train/validation {len(train)}/{len(valid)}')
    if train.index.max()>=valid.origin_time.min():raise AssertionError('Training label leakage')
    return train,valid,cutoff

def choose_group(records):
    finite=[r for r in records if r['status']=='ok']
    if not finite:raise RuntimeError('All feature groups failed')
    best=min(r['mean_mae'] for r in finite)
    ties=[r for r in finite if r['mean_mae']<=best+1e-6]
    return min(ties,key=lambda r:(GROUPS.index(r['group']),r['std_mae']))['group']

def choose_candidate(records):
    good=[r for r in records if r['status']=='ok']
    if not good:raise RuntimeError('All 16 candidates failed; comparison incomplete')
    return min(good,key=lambda r:(r['mean_mae'],r['std_mae'],r['candidate_id']))['candidate_id']

class Runner:
    def __init__(self,out=OUT):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.cache=self.out/'cache';self.cache.mkdir(exist_ok=True)
        self.models=self.out/'models';self.models.mkdir(exist_ok=True)
        self.hashes={str(p.relative_to(ROOT)):sha(p) for p in (PROTOCOL_PATH,Path(__file__),ROOT/'research/feature_engine.py',ROOT/'research/research_runtime.py',ROOT/'data/development/station01_aug_nov2018_grid.csv',ROOT/'research/requirements.lock.txt')}
        self.signature=hashlib.sha256(json.dumps(self.hashes,sort_keys=True).encode()).hexdigest()
        manifest=self.out/'run_manifest.json'
        if manifest.exists() and json.loads(manifest.read_text())['source_signature']!=self.signature:
            raise RuntimeError('Source hash changed: use a new output folder; do not mix runs')
        if not manifest.exists():
            atomic_json(manifest,{'run_id':RUN_ID,'status':'running','started_at_utc':pd.Timestamp.now(tz='UTC'),
                        'source_hashes':self.hashes,'source_signature':self.signature,'environment':environment(),
                        'calibration_test_outcomes_read':False,
                        'information_assumption':'Zero observation release latency simulation; native interval-label and actual delivery timing unverified.',
                        'F4_enabled':False})
        self.calls=0;self.cache_hits=0

    def fit_predict(self,frame,family,group,config,h,b,e,save_as=None):
        train,valid,cutoff=partitions(frame,b,e,h)
        key_obj={'signature':self.signature,'family':family,'group':group,'config':config,'h':h,'b':str(b),'e':str(e)}
        key=hashlib.sha256(json.dumps(key_obj,sort_keys=True).encode()).hexdigest()
        meta_path=self.cache/(key+'.json');array_path=self.cache/(key+'.npz')
        model_path=self.models/(save_as+'.joblib') if save_as else None
        if meta_path.exists() and (not model_path or model_path.exists()):
            meta=json.loads(meta_path.read_text())
            if meta['status']=='failed':return meta,None
            model_valid=(model_path is None or (meta.get('model_path')==str(model_path.relative_to(ROOT)) and meta.get('model_sha256')==sha(model_path)))
            if model_valid and array_path.exists() and sha(array_path)==meta['prediction_sha256']:
                self.cache_hits+=1
                return meta,np.load(array_path)['raw']
        start=time.perf_counter()
        meta=dict(key_obj,cache_key=key,fit_cutoff_exclusive=str(cutoff),fit_label_max_time=str(train.index.max()),
                  train_rows=len(train),validation_rows=len(valid),validation_label_max_time=str(valid.index.max()),
                  features=feature_groups[group],status='running')
        try:
            with model_slot(f'{family} h{h} {b}'):
                model=make_model(family,config)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    tick=time.perf_counter();model.fit(train[feature_groups[group]],train.y)
                    meta['fit_seconds']=time.perf_counter()-tick
                    tick=time.perf_counter();raw=np.asarray(model.predict(valid[feature_groups[group]]),dtype=float)
                    meta['predict_seconds']=time.perf_counter()-tick
                if raw.shape!=(len(valid),) or not np.isfinite(raw).all():raise ValueError('Invalid prediction coverage')
                meta['warnings']=sorted(set(str(w.message) for w in caught))
                meta['metrics']=metrics(valid.y,np.clip(raw,0,20))
                meta['raw_clip_count']=int(((raw<0)|(raw>20)).sum())
                if model_path:
                    joblib.dump(model,model_path,compress=3)
                    meta['model_path']=str(model_path.relative_to(ROOT));meta['model_sha256']=sha(model_path)
                meta.update(memory_mb());del model;gc.collect()
            np.savez_compressed(array_path,raw=raw)
            meta['prediction_sha256']=sha(array_path)
            meta['status']='ok'
        except Exception as exc:
            meta['status']='failed';meta['error']=repr(exc);raw=None
        meta['elapsed_seconds']=time.perf_counter()-start
        atomic_json(meta_path,meta)
        self.calls+=1
        atomic_json(self.out/'progress.json',{'latest':{k:meta.get(k) for k in ('family','group','h','b','status','fit_seconds','error')},'new_evaluations_this_process':self.calls,'cache_hits':self.cache_hits,'updated_utc':pd.Timestamp.now(tz='UTC'),**memory_mb()})
        if self.calls%10==0 or meta['status']!='ok':
            print(json.dumps({'evaluations':self.calls,'cached':self.cache_hits,'family':family,'h':h,'group':group,'status':meta['status'],'seconds':round(meta['elapsed_seconds'],2)}),flush=True)
        return meta,raw

    def cv(self,frame,family,group,config,h,blocks,candidate_id=None):
        details=[]
        for b,e in blocks:
            record,_=self.fit_predict(frame,family,group,config,h,b,e)
            details.append(record)
        good=all(r['status']=='ok' for r in details)
        values=[r['metrics']['mae_mw'] for r in details] if good else []
        return {'group':group,'candidate_id':candidate_id,'config':config,'status':'ok' if good else 'failed',
                'mean_mae':float(np.mean(values)) if good else None,'std_mae':float(np.std(values)) if good else None,
                'block_results':details}

    def final_fit(self,frame,family,group,config,h):
        cutoff=stamp('2018-12-01')-pd.Timedelta(minutes=15*h)
        train=frame.loc[frame.index<cutoff]
        path=self.models/f'{family}_h{h}_final.joblib'
        meta_path=path.with_suffix('.json')
        if path.exists() and meta_path.exists():
            meta=json.loads(meta_path.read_text())
            if (meta['source_signature']==self.signature and meta['model_sha256']==sha(path)
                and (meta['family'],meta['h'],meta['group'],meta['config'])==(family,h,group,config)):return meta
        try:
            with model_slot('final '+family):
                tick=time.perf_counter();model=make_model(family,config)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter('always')
                    model.fit(train[feature_groups[group]],train.y)
                final_warnings=sorted(set(str(w.message) for w in caught))
                seconds=time.perf_counter()-tick;joblib.dump(model,path,compress=3)
                del model;gc.collect()
        except Exception as exc:
            atomic_json(meta_path.with_suffix('.failure.json'),{'status':'failed','family':family,'h':h,'group':group,'config':config,
                        'source_signature':self.signature,'error':repr(exc),'fit_cutoff_exclusive':str(cutoff)})
            raise
        meta={'source_signature':self.signature,'family':family,'h':h,'group':group,'config':config,
              'fit_cutoff_exclusive':str(cutoff),'fit_label_max_time':str(train.index.max()),'train_rows':len(train),
              'features':feature_groups[group],'fit_seconds':seconds,'model_sha256':sha(path),'status':'ok','warnings':final_warnings,**memory_mb()}
        atomic_json(meta_path,meta);return meta

    def run_one(self,h,family):
        frame=build_features(h)
        pools=candidates(family,h)
        atomic_json(self.out/f'{family}_h{h}_candidate_pool.json',pools)
        oof=[];ablation=[];selections=[]
        for b,e in monthly_blocks(h):
            month=b.strftime('%Y-%m');inner=inner_blocks(b,h)
            group_records=[self.cv(frame,family,g,P['tree_fixed_defaults'][family],h,inner) for g in GROUPS]
            group=choose_group(group_records)
            searches=[self.cv(frame,family,group,c,h,inner,i) for i,c in enumerate(pools)]
            winner=choose_candidate(searches)
            record,raw=self.fit_predict(frame,family,group,pools[winner],h,b,e,save_as=f'{family}_h{h}_{month}_oof')
            if record['status']!='ok':raise RuntimeError(f'Outer OOF fit failed {record}')
            _,valid,cutoff=partitions(frame,b,e,h)
            selection_max=max(x['validation_label_max_time'] for r in searches for x in r['block_results'])
            assert pd.Timestamp(selection_max)<valid.origin_time.min()
            prediction=valid[['target_time','origin_time','y','persistence','seasonal_naive','daylight','realised_ramp_mw']].copy()
            prediction['raw']=raw;prediction['prediction']=np.clip(raw,0,20)
            for k,v in {'family':family,'horizon_steps':h,'group':group,'candidate_id':winner,'fold':month,'run_id':RUN_ID,
                        'fit_label_max_time':record['fit_label_max_time'],'selection_label_max_time':selection_max}.items():prediction[k]=v
            oof.append(prediction)
            selections.append({'fold':month,'group_selection':group_records,'group':group,'search':searches,'winner_id':winner,'outer_result':record})
            for g in GROUPS:
                rec,raw_a=self.fit_predict(frame,family,g,P['tree_fixed_defaults'][family],h,b,e)
                if rec['status']!='ok':raise RuntimeError('Fixed ablation failure; cannot silently shrink cohort')
                a=valid[['target_time','origin_time','y']].copy();a['raw']=raw_a;a['prediction']=np.clip(raw_a,0,20)
                a['family']=family;a['horizon_steps']=h;a['group']=g;a['fold']=month
                a['fit_label_max_time']=rec['fit_label_max_time'];ablation.append(a)
            pd.concat(oof).to_csv(self.out/f'{family}_h{h}_honest_oof.csv',index=False)
            pd.concat(ablation).to_csv(self.out/f'{family}_h{h}_fixed_ablations.csv',index=False)
            atomic_json(self.out/f'{family}_h{h}_nested_selection.json',selections)
            print(f'COMPLETE honest OOF {family} h{h} {month}, group {group}, candidate {winner}',flush=True)
        # Final feature selection uses fixed outer ablations truncated BEFORE the December origin.
        cutoff=stamp('2018-12-01')-pd.Timedelta(minutes=15*h)
        ab=pd.concat(ablation);ab=ab.loc[ab.target_time<cutoff]
        group_records=[]
        for g in GROUPS:
            rows=ab.loc[ab.group==g]
            vals=[metrics(v.y,v.prediction)['mae_mw'] for _,v in rows.groupby('fold')]
            group_records.append({'group':g,'mean_mae':float(np.mean(vals)),'std_mae':float(np.std(vals)),'status':'ok'})
        group=choose_group(group_records)
        search=[self.cv(frame,family,group,c,h,monthly_blocks(h,final=True),i) for i,c in enumerate(pools)]
        winner=choose_candidate(search)
        final=self.final_fit(frame,family,group,pools[winner],h)
        atomic_json(self.out/f'{family}_h{h}_final_selection.json',{'status':'complete','source_signature':self.signature,'group_selection':group_records,'group':group,
                    'search':search,'winner_id':winner,'final_fit':final,
                    'scope':'Retrospective development selection, never a replacement for honest nested OOF',
                    'selection_cutoff_exclusive':str(cutoff),'selection_label_max_time':str(ab.target_time.max())})
        print(f'COMPLETE FINAL {family} h{h} group {group} candidate {winner}',flush=True)

def main():
    p=argparse.ArgumentParser();p.add_argument('--horizons',nargs='+',type=int,default=[4,12,96]);p.add_argument('--families',nargs='+',choices=FAMILIES,default=FAMILIES);p.add_argument('--out',type=Path,default=OUT)
    args=p.parse_args()
    if any(h not in (4,12,96) for h in args.horizons):raise ValueError('Unapproved horizon')
    run=Runner(args.out)
    for h in args.horizons:
        for family in args.families:run.run_one(h,family)
    manifest=json.loads((run.out/'run_manifest.json').read_text())
    complete=True
    output_hashes={}
    for h in (4,12,96):
        for f in FAMILIES:
            required=[run.out/f'{f}_h{h}_{suffix}' for suffix in ('final_selection.json','honest_oof.csv','fixed_ablations.csv','nested_selection.json')]
            if not all(p.exists() for p in required):complete=False;continue
            selected=json.loads(required[0].read_text())
            if selected.get('status')!='complete' or selected.get('source_signature')!=run.signature:complete=False
            output_hashes.update({str(p.relative_to(ROOT)):sha(p) for p in required})
    manifest.update(status='complete' if complete else 'partial',last_finished_at_utc=str(pd.Timestamp.now(tz='UTC')),output_hashes=output_hashes,**memory_mb())
    atomic_json(run.out/'run_manifest.json',manifest)

if __name__=='__main__':main()
