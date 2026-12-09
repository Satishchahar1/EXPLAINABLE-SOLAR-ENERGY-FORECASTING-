"""Explicit, resumable command-line stages for the supplementary experiment."""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import sys
import time
import uuid

import numpy as np
import pandas as pd

import neural_extension as ne


def emit(event,**fields):
    print(json.dumps({'event':event,**fields},default=str),flush=True)


def environment(device):
    result={'python':sys.version,'platform':platform.platform(),'device':device,'packages':{}}
    for package in ('numpy','pandas','pvlib','torch','scikit-learn','joblib','statsmodels','psutil'):
        try: result['packages'][package]=importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: result['packages'][package]=None
    if device=='cuda':
        torch=ne._torch(); result['cuda_version']=torch.version.cuda
        result['gpu']=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    return result


class Runner:
    def __init__(self,args):
        self.args=args; self.protocol_path=Path(args.protocol).resolve(); self.protocol=ne.load_protocol(self.protocol_path)
        self.protocol_validation=ne.validate_protocol(self.protocol)
        self.output=Path(args.output).resolve(); self.output.mkdir(parents=True,exist_ok=True)
        self.device=args.device or self.protocol.get('device','cpu')
        if self.device!=self.protocol['device']:
            raise ValueError('Command device differs from protocol; freeze protocol device before this run')
        self.environment=environment(self.device)
        sources={str(p):ne.file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
        sources[str(self.protocol_path)]=ne.file_hash(self.protocol_path)
        development=ne.THESIS/'data/development/station01_aug_nov2018_grid.csv'
        sources[str(development)]=ne.file_hash(development)
        preservation=Path(self.protocol['baseline_freeze'])
        baseline=ne.read_json(preservation)
        ne.verify_artifact_hashes(baseline['artifact_hashes'],baseline.get('path_base',ne.THESIS))
        sources[str(preservation)]=ne.file_hash(preservation)
        self.signature_obj={'sources':sources,'device':self.device,'environment':self.environment}
        self.signature=ne.object_hash(self.signature_obj)
        manifest=self.output/'run_manifest.json'
        if manifest.exists():
            saved=ne.read_json(manifest)
            if saved['signature']!=self.signature:
                raise ValueError('Code/data/protocol/device/environment changed: use a new output directory')
            self.run_id=saved['run_id']
        else:
            self.run_id=self.protocol.get('run_id','supplementary_'+uuid.uuid4().hex)
            ne.atomic_json(manifest,{'run_id':self.run_id,'signature':self.signature,
                **self.signature_obj,'created_utc':datetime.now(timezone.utc).isoformat(),
                'later_outcomes_read':False,'comparison_status':'SUPPLEMENTARY',
                'prior_February_May_exposure':'UNKNOWN','unseen_test_claim_permitted':False,
                'resources':{'simultaneous_fits':1,'cpu_threads':8,'rss_limit_gb':16},
                'protocol_validation':self.protocol_validation,
                'architecture_status':'TSMixer adapted scalar-horizon architecture; not a paper replication'})

    def job_signature(self,kind,**fields):
        self.assert_sources()
        return ne.object_hash({'run_signature':self.signature,'kind':kind,**fields})

    def assert_sources(self):
        if hasattr(self,'signature_obj'):
            ne.verify_artifact_hashes(self.signature_obj['sources'])

    def stage_record(self,stage,artifacts,**fields):
        self.assert_sources()
        ne.atomic_json(self.output/(stage+'_manifest.json'),{'status':'complete','run_id':self.run_id,
            'run_signature':self.signature,'completed_utc':datetime.now(timezone.utc).isoformat(),
            'artifact_hashes':{str(p.resolve()):ne.file_hash(p) for p in artifacts},**fields})

    def verify_stage(self,stage):
        result=ne.read_json(self.output/(stage+'_manifest.json'))
        if result['status']!='complete' or result['run_signature']!=self.signature:
            raise ValueError('Stage signature differs: '+stage)
        ne.verify_artifact_hashes(result['artifact_hashes'])
        if 'freeze_path' in result and ne.file_hash(result['freeze_path'])!=result['freeze_sha256']:
            raise ValueError('Stage freeze changed: '+stage)
        return result

    def development(self):
        return ne.read_development()

    def require_development_only(self):
        if any((self.output/period/'access_started.json').exists() for period in ('calibration','evaluation')):
            raise ValueError('Later-period access has started: all model fitting, tuning and pilot work is locked')

    def inspect(self):
        data=self.development(); counts=[]
        for horizon in self.args.horizons:
            for group in ('F2','F3'):
                samples=ne.make_samples(data,horizon,group)
                for month in ('2018-09-01','2018-10-01','2018-11-01'):
                    cuts=ne.training_cutoffs(month,horizon)
                    train=samples.eligible&(samples.target_times<cuts['optimization_end'])
                    stop=samples.eligible&(samples.target_times>=cuts['stop_start'])&(samples.target_times<cuts['stop_end'])
                    end=min(ne.stamp(month)+pd.offsets.MonthBegin(1),ne.stamp('2018-12-01')-horizon*ne.STEP)
                    valid=samples.eligible&(samples.target_times>=cuts['outer_start'])&(samples.target_times<end)
                    counts.append({'horizon':horizon,'feature_set':group,'outer':month,
                        'cutoffs':cuts,'optimization_rows':int(train.sum()),'stopping_rows':int(stop.sum()),
                        'outer_rows':int(valid.sum()),'stopping_days':int(samples.target_times[stop].normalize().nunique()),
                        'optimization_minimum_met':bool(train.sum()>=672),'stopping_minimum_met':bool(stop.sum()>=288)})
        ne.atomic_json(self.output/'inspection.json',{'signature':self.signature,'cohorts':counts,
            'candidate_fold_evaluations':len(self.args.families)*len(self.args.horizons)*8*3,
            'maximum_optimization_plus_refit_jobs':len(self.args.families)*len(self.args.horizons)*8*3*2,
            'final_fit_jobs':len(self.args.families)*len(self.args.horizons)*3,'later_outcomes_read':False})
        emit('inspection_complete',path=str(self.output/'inspection.json'),cohorts=counts)

    def devpilot(self):
        self.require_development_only()
        data=self.development(); results=[]
        config=next(c for c in ne.candidate_grid() if c['feature_set']=='F3' and c['width']==64 and c['lr']==.001)
        samples=ne.make_samples(data,4,config['feature_set'])
        torch=ne._torch(); devices=['cpu']+(['cuda'] if torch.cuda.is_available() else [])
        for family in self.args.families:
            for device in devices:
                for month in ('2018-09-01','2018-12-01'):
                    cuts=ne.training_cutoffs(month,4)
                    training=samples.take(samples.eligible&(samples.target_times<cuts['optimization_end']))
                    stopping=samples.take(samples.eligible&(samples.target_times>=cuts['stop_start'])&(samples.target_times<cuts['stop_end']))
                    signature=self.job_signature('pilot',family=family,device=device,month=month,config=config,epochs=5)
                    result_path=self.output/f'pilot_{family}_{device}_{month[:7]}.json'
                    checkpoint=self.output/f'pilot_{family}_{device}_{month[:7]}.pt'
                    if result_path.exists():
                        cached=ne.read_json(result_path)
                        if cached.get('signature')!=signature: raise ValueError('Pilot result signature changed')
                        if cached.get('status')=='complete':
                            if cached.get('checkpoint_sha256')!=ne.file_hash(checkpoint):
                                raise ValueError('Pilot checkpoint changed')
                            results.append(cached); continue
                    try:
                        model,scaler,record=ne.fit_model(training,config,family,ne.SEEDS[0],device,
                            fixed_epochs=5,checkpoint=checkpoint,signature=signature)
                        tick=time.perf_counter(); pred=ne.predict_model(model,stopping,scaler,device)
                        record.update(family=family,status='complete',predict_seconds=time.perf_counter()-tick,
                            stopping_metrics=ne.point_metrics(stopping.y,np.clip(pred,0,20)),scope='pilot_only_not_selection',
                            size='early' if month=='2018-09-01' else 'late',config=config,
                            cuda_peak_allocated_mb=torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else None)
                        record['checkpoint_sha256']=ne.file_hash(checkpoint)
                        del model
                        if device=='cuda': torch.cuda.empty_cache()
                    except Exception as error:
                        record={'family':family,'device':device,'status':'failed','error':repr(error),'month':month}
                    record['signature']=signature; ne.atomic_json(result_path,record)
                    results.append(record); ne.atomic_json(self.output/'device_pilot.json',results)
        emit('pilot_complete',results=results,cuda_available=torch.cuda.is_available(),
             next_step='Freeze chosen device in protocol before starting full tune in a fresh output directory')

    def tune(self):
        self.require_development_only()
        data=self.development(); summaries=[]; completed_jobs=0
        for family in self.args.families:
            for horizon in self.args.horizons:
                candidates=[]
                sample_cache={g:ne.make_samples(data,horizon,g) for g in ('F2','F3')}
                common=sample_cache['F2'].eligible&sample_cache['F3'].eligible
                for config in ne.candidate_grid():
                    if self.args.candidates and config['candidate_id'] not in self.args.candidates: continue
                    folds=[]
                    for month in ('2018-09-01','2018-10-01','2018-11-01'):
                        samples=sample_cache[config['feature_set']]; cuts=ne.training_cutoffs(month,horizon)
                        end=min(ne.stamp(month)+pd.offsets.MonthBegin(1),ne.stamp('2018-12-01')-horizon*ne.STEP)
                        base=f'{family}_h{horizon}_{config["candidate_id"]}_{month[:7]}'
                        folder=self.output/'tuning'/base; folder.mkdir(parents=True,exist_ok=True)
                        result_path=folder/'result.json'; signature=self.job_signature('tune',family=family,horizon=horizon,config=config,month=month)
                        if result_path.exists():
                            record=ne.read_json(result_path)
                            if record['signature']!=signature: raise ValueError('Tuning cache signature mismatch')
                            ne.verify_artifact_hashes(record['artifact_hashes']); folds.append(record); continue
                        train=samples.take(common&(samples.target_times<cuts['optimization_end']))
                        stop=samples.take(common&(samples.target_times>=cuts['stop_start'])&(samples.target_times<cuts['stop_end']))
                        valid=samples.take(common&(samples.target_times>=cuts['outer_start'])&(samples.target_times<end))
                        if not len(valid.y): raise ValueError('No eligible outer rows')
                        stop_record_path=folder/'early_stopping.json'
                        if stop_record_path.exists():
                            stop_record=ne.read_json(stop_record_path)
                            if stop_record['signature']!=signature: raise ValueError('Early stopping cache signature mismatch')
                        else:
                            model,scaler,stop_record=ne.fit_model(train,config,family,ne.SEEDS[0],self.device,
                                stopping=stop,checkpoint=folder/'optimization.pt',signature=signature+'_optimization')
                            stop_record.update(signature=signature,cutoffs=cuts)
                            ne.atomic_json(stop_record_path,stop_record); del model
                        refit=samples.take(common&(samples.target_times<cuts['refit_end']))
                        self.assert_sources()
                        model,scaler,refit_record=ne.fit_model(refit,config,family,ne.SEEDS[0],self.device,
                            fixed_epochs=stop_record['best_epoch'],checkpoint=folder/'refit.pt',signature=signature+'_refit')
                        raw=ne.predict_model(model,valid,scaler,self.device)
                        predictions=pd.DataFrame({'target_time':valid.target_times,'origin_time':valid.origin_times,
                            'latest_source_time':valid.origin_times-ne.STEP,'y':valid.y,'raw':raw,'prediction':np.clip(raw,0,20)})
                        pred_path=folder/'outer_predictions.csv'; ne.atomic_csv(pred_path,predictions)
                        record={'status':'complete','signature':signature,'family':family,'horizon':horizon,'candidate_id':config['candidate_id'],
                            'outer_month':month[:7],'cutoffs':cuts,'best_epoch':stop_record['best_epoch'],
                            'parameters':refit_record['parameters'],'optimization':stop_record,'refit':refit_record,
                            'metrics':ne.point_metrics(valid.y,np.clip(raw,0,20)),
                            'artifact_hashes':{str(pred_path):ne.file_hash(pred_path),str(stop_record_path):ne.file_hash(stop_record_path)},
                            'outer_label_max':valid.target_times.max().isoformat(),
                            'comparison_status':'development_selection_evidence_not_unbiased_winner_assessment'}
                        ne.atomic_json(result_path,record); folds.append(record); del model; completed_jobs+=1
                        emit('candidate_fold_complete',family=family,horizon=horizon,candidate=config['candidate_id'],month=month[:7],metrics=record['metrics'])
                        if self.args.max_evaluations and completed_jobs>=self.args.max_evaluations:
                            emit('bounded_tuning_stop',new_evaluations=completed_jobs,resume='Repeat identical command to resume'); return
                    candidate={'status':'complete','candidate_id':config['candidate_id'],'config':config,'folds':folds,
                        'mean_mae':float(np.mean([r['metrics']['mae_mw'] for r in folds])),
                        'median_epochs':float(np.median([r['best_epoch'] for r in folds])),
                        'parameters':folds[0]['parameters']}
                    candidates.append(candidate)
                if len(candidates)==8:
                    winner=ne.choose_candidate(candidates)
                    selection={'family':family,'horizon':horizon,'winner':winner,'candidates':candidates,
                        'final_epochs':int(np.floor(winner['median_epochs']+.5)),
                        'selection_cutoff_exclusive':str(ne.stamp('2018-12-01')-horizon*ne.STEP),
                        'signature':self.signature,'winner_metrics_optimistically_selected':True,
                        'selection_rule':'mean monthly clipped MAE; 1e-6 tie: fewer parameters, median epochs, candidate id'}
                    path=self.output/f'selection_{family}_h{horizon}.json'; ne.atomic_json(path,selection); summaries.append(path)
        if len(summaries)==len(self.args.families)*len(self.args.horizons):
            self.stage_record('tuning',summaries,later_outcomes_read=False)
        emit('tuning_complete',selections=len(summaries))

    def final(self):
        self.require_development_only()
        self.verify_stage('tuning'); data=self.development(); artifacts=[]
        for family in self.args.families:
            for horizon in self.args.horizons:
                selection=ne.read_json(self.output/f'selection_{family}_h{horizon}.json')
                if selection['signature']!=self.signature: raise ValueError('Selection signature mismatch')
                config=selection['winner']['config']; samples=ne.make_samples(data,horizon,config['feature_set'])
                common=ne.make_samples(data,horizon,'F3').eligible
                cutoff=ne.stamp('2018-12-01')-horizon*ne.STEP
                training=samples.take(common&(samples.target_times<cutoff))
                for seed in ne.SEEDS:
                    stem=f'{family}_h{horizon}_seed{seed}'; folder=self.output/'final'; folder.mkdir(exist_ok=True)
                    metadata=folder/(stem+'.json'); model_path=folder/(stem+'.pt')
                    signature=self.job_signature('final',family=family,horizon=horizon,seed=seed,config=config,epochs=selection['final_epochs'])
                    if metadata.exists():
                        saved=ne.read_json(metadata)
                        if saved['signature']!=signature or ne.file_hash(model_path)!=saved['model_sha256']:
                            raise ValueError('Final cache differs')
                        artifacts.extend([metadata,model_path]); continue
                    model,scaler,record=ne.fit_model(training,config,family,seed,self.device,
                        fixed_epochs=selection['final_epochs'],checkpoint=folder/(stem+'_resume.pt'),signature=signature)
                    temporary=model_path.with_suffix('.tmp'); ne._torch().save(model.state_dict(),temporary); os.replace(temporary,model_path)
                    record.update(signature=signature,run_signature=self.signature,family=family,horizon=horizon,config=config,
                        epochs=selection['final_epochs'],fit_label_cutoff_exclusive=str(cutoff),model_sha256=ne.file_hash(model_path),
                        selection_sha256=ne.file_hash(self.output/f'selection_{family}_h{horizon}.json'),
                        primary_seed=seed==ne.SEEDS[0],scaler=scaler.to_dict(),later_outcomes_read=False)
                    ne.atomic_json(metadata,record); artifacts.extend([metadata,model_path]); del model
                    emit('final_fit_complete',family=family,horizon=horizon,seed=seed,epochs=record['epochs'])
        self.stage_record('final',artifacts,later_outcomes_read=False,final_seeds=list(ne.SEEDS))

    def infer(self):
        if not self.args.freeze: raise ValueError('--freeze is required')
        freeze=ne.verify_later_freeze(self.args.freeze,self.protocol_path,allow_later_data=self.args.allow_later_data)
        self.verify_stage('final')
        frozen_paths={str((Path(p) if Path(p).is_absolute() else ne.THESIS/Path(p)).resolve()):digest
            for p,digest in freeze['artifact_hashes'].items()}
        final_manifest=self.output/'final_manifest.json'
        if frozen_paths.get(str(final_manifest))!=ne.file_hash(final_manifest):
            raise ValueError('Later freeze must bind this complete final model manifest')
        period=self.args.period
        if period=='evaluation': self.verify_stage('calibration')
        archive=Path(self.args.archive or ne.THESIS/'data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip')
        expected=freeze.get('archive_sha256','0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e')
        folder=self.output/period; folder.mkdir(exist_ok=True)
        # Start journal precedes the first read of later numeric outcomes, including failed/restarted attempts.
        started=folder/'access_started.json'
        if not started.exists():
            ne.atomic_json(started,{'started_utc':datetime.now(timezone.utc).isoformat(),'freeze_sha256':ne.file_hash(self.args.freeze),
                'run_signature':self.signature,'period':period,'January_used_as_history_only':period=='evaluation',
                'prior_February_May_exposure':'UNKNOWN','claim_status':'SUPPLEMENTARY'})
        else:
            previous=ne.read_json(started)
            if previous['run_signature']!=self.signature or previous['freeze_sha256']!=ne.file_hash(self.args.freeze):
                raise ValueError('Later access journal differs')
        history,intake=ne.load_later_history(archive,expected,period,freeze_path=self.args.freeze,
            protocol_path=self.protocol_path,allow_later_data=self.args.allow_later_data)
        begin,end=(ne.stamp('2018-12-01'),ne.stamp('2019-01-01')) if period=='calibration' else (ne.stamp('2019-02-01'),ne.stamp('2019-06-01'))
        artifacts=[]; quantiles=[]; torch=ne._torch(); ne.configure_runtime(ne.SEEDS[0],self.device)
        for horizon in self.args.horizons:
            pred_path=folder/f'h{horizon}_predictions.csv'; qc_path=folder/f'h{horizon}_qc.json'
            if pred_path.exists() and qc_path.exists():
                qc=ne.read_json(qc_path)
                if qc['run_signature']!=self.signature or qc['predictions_sha256']!=ne.file_hash(pred_path):
                    raise ValueError('Inference cache mismatch')
                if period=='calibration': quantiles.extend(qc['quantiles'])
                artifacts.extend([pred_path,qc_path]); continue
            result,provenance=ne.frozen_baseline_predict(history,horizon,begin,end)
            common=result.baseline_inputs_valid.to_numpy().copy(); models=['persistence','seasonal_naive','SARIMA']+list(ne.FAMILIES)+['Ridge']
            for family in self.args.families:
                for seed in ne.SEEDS:
                    stem=f'{family}_h{horizon}_seed{seed}'; meta=ne.read_json(self.output/'final'/(stem+'.json'))
                    model_path=self.output/'final'/(stem+'.pt')
                    if meta['run_signature']!=self.signature or ne.file_hash(model_path)!=meta['model_sha256']:
                        raise ValueError('Frozen final model differs')
                    if ne.stamp(meta['fit_label_max_time'])>=begin-horizon*ne.STEP: raise ValueError('Neural fit label leakage')
                    samples=ne.make_samples(history,horizon,meta['config']['feature_set'],begin,end)
                    if not samples.target_times.equals(result.index): raise ValueError('Neural/baseline grids differ')
                    common &= samples.input_valid
                    model=ne.make_model(family,meta['config']['feature_set'],meta['config']['width']).to(self.device)
                    model.load_state_dict(torch.load(model_path,map_location=self.device,weights_only=True))
                    scaler=ne.Standardizer.from_dict(meta['scaler'])
                    raw=ne.predict_model(model,samples,scaler,self.device)
                    name=family if seed==ne.SEEDS[0] else f'{family}_seed{seed}'
                    result[name+'_raw']=raw; result[name]=np.clip(raw,0,20); models.append(name)
                    provenance.append({'model':name,'artifact_sha256':meta['model_sha256'],'seed':seed,
                        'fit_label_max_time':meta['fit_label_max_time'],'feature_set':meta['config']['feature_set']})
                    del model
            result['target_time']=result.index; result['origin_time']=result.index-horizon*ne.STEP
            result['latest_source_time']=result.origin_time-ne.STEP
            result['issued_common']=common
            result['score_common']=common&np.isfinite(result.y.to_numpy())
            # Models may issue on wider inputs; retain per-model predictions and report common issuance explicitly.
            failures={model:int((common&~np.isfinite(result[model])).sum()) for model in models}
            if any(failures.values()): raise ValueError('Prediction failures on declared common cohort: '+str(failures))
            local_quantiles=[]
            if period=='calibration':
                pool=result.loc[result.score_common&(result.index<end-horizon*ne.STEP)]
                if len(pool)<100 or pool.index.normalize().nunique()<7: raise ValueError('Insufficient common calibration cohort')
                for model in models:
                    radius=ne.conformal_radius(np.abs(pool.y-pool[model]))
                    record={'horizon':horizon,'model':model,'n':len(pool),'days':int(pool.index.normalize().nunique()),
                        'radius_mw':radius,'rank':ne.conformal_rank(len(pool)),'alpha':.1,
                        'cutoff_exclusive':str(end-horizon*ne.STEP),'maximum_label':str(pool.index.max())}
                    local_quantiles.append(record); quantiles.append(record)
            else:
                calibration=ne.read_json(self.output/'calibration'/'quantiles.json')
                for model in models:
                    q=next(x for x in calibration if x['horizon']==horizon and x['model']==model)
                    finite=np.isfinite(result[model]); result[model+'_lower']=np.nan; result[model+'_upper']=np.nan
                    lower,upper=ne.interval_bounds(result.loc[finite,model],q['radius_mw'])
                    result.loc[finite,model+'_lower']=lower; result.loc[finite,model+'_upper']=upper
            ne.atomic_csv(pred_path,result.reset_index(drop=True))
            qc={'run_signature':self.signature,'period':period,'horizon':horizon,'planned_rows':len(result),
                'common_issued':int(common.sum()),'common_scored':int(result.score_common.sum()),
                'invalid_target_rows':int((~np.isfinite(result.y)).sum()),'common_input_exclusions':int((~common).sum()),
                'predictions_sha256':ne.file_hash(pred_path),'model_provenance':provenance,'models':models,
                'prediction_failures_on_common':failures,'quantiles':local_quantiles,
                'clipped_counts':{m:int(((result[m+'_raw']!=result[m])&np.isfinite(result[m+'_raw'])).sum()) for m in models},
                'intake_qc':intake,'comparison_status':'SUPPLEMENTARY','prior_February_May_exposure':'UNKNOWN',
                'no_NWP':True,'imputation':False,'January_used_as_history_only':period=='evaluation',**ne.resource_snapshot()}
            ne.atomic_json(qc_path,qc); artifacts.extend([pred_path,qc_path]); emit('inference_complete',period=period,horizon=horizon,qc=qc)
        if period=='calibration':
            qpath=folder/'quantiles.json'; ne.atomic_json(qpath,quantiles); artifacts.append(qpath)
        ne.verify_later_freeze(self.args.freeze,self.protocol_path,allow_later_data=True)
        self.stage_record(period,artifacts,freeze_sha256=ne.file_hash(self.args.freeze),
            freeze_path=str(Path(self.args.freeze).resolve()),models_refitted=0)

    def evaluate(self):
        self.verify_stage('evaluation'); self.verify_stage('calibration')
        metrics=[]; bootstrap=[]; sensitivity=[]
        choices=ne.read_json(ne.THESIS/'evidence/development_comparison/model_choices.json')
        thresholds=ne.read_json(ne.THESIS/'evidence/development_comparison/ramp_thresholds.json')
        for horizon in self.args.horizons:
            frame=pd.read_csv(self.output/'evaluation'/f'h{horizon}_predictions.csv',float_precision='round_trip')
            frame.index=pd.DatetimeIndex(pd.to_datetime(frame.target_time,utc=True)).tz_convert(ne.ZONE)
            for column in ('score_common','issued_common','daylight'):
                if frame[column].dtype==object: frame[column]=frame[column].map({'True':True,'False':False})
            frame=frame.loc[frame.score_common].copy()
            qc=ne.read_json(self.output/'evaluation'/f'h{horizon}_qc.json'); models=qc['models']
            threshold=thresholds[str(horizon)]['final']; ramp=frame.realised_ramp_mw.to_numpy(); day=frame.daylight.to_numpy(bool)
            strata={'all_hours':np.ones(len(frame),bool),'daylight':day,'night':~day,
                'ramp_low':ramp<=threshold['low_upper_mw'],
                'ramp_medium':(ramp>threshold['low_upper_mw'])&(ramp<=threshold['medium_upper_mw']),
                'ramp_high':ramp>threshold['medium_upper_mw']}
            for name in ('ramp_low','ramp_medium','ramp_high'): strata[name+'_daylight']=strata[name]&day
            periods=[('pooled',np.ones(len(frame),bool))]+[(month,frame.index.strftime('%Y-%m')==month) for month in ('2019-02','2019-03','2019-04','2019-05')]
            for period,period_mask in periods:
                for stratum,stratum_mask in strata.items():
                    selected=frame.loc[period_mask&stratum_mask]
                    for model in models:
                        record={'horizon':horizon,'period':period,'stratum':stratum,'model':model,'n':len(selected)}
                        if len(selected):
                            record.update(ne.point_metrics(selected.y,selected[model]))
                            record['raw_metrics']=ne.point_metrics(selected.y,selected[model+'_raw'])
                            record['interval']=ne.interval_metrics(selected.y,selected[model+'_lower'],selected[model+'_upper'])
                        metrics.append(record)
            strongest=next(x['strongest_tree'] for x in choices if x['horizon_steps']==horizon)
            for family in self.args.families:
                for stratum in ('all_hours','daylight'):
                    selected=frame.loc[strata[stratum]]
                    for comparator in ('Ridge',strongest):
                        for days in (3,1,7):
                            result=ne.paired_block_bootstrap(selected.index,selected.y,selected[family],selected[comparator],days)
                            bootstrap.append({'horizon':horizon,'stratum':stratum,'candidate':family,'comparator':comparator,**result})
                seed_metrics=[ne.point_metrics(frame.y,frame[family if seed==ne.SEEDS[0] else f'{family}_seed{seed}']) for seed in ne.SEEDS]
                sensitivity.append({'horizon':horizon,'family':family,'primary_seed':ne.SEEDS[0],
                    'seeds':list(ne.SEEDS),'metrics':seed_metrics,'mae_range_mw':[min(x['mae_mw'] for x in seed_metrics),max(x['mae_mw'] for x in seed_metrics)]})
        artifacts=[]
        for name,value in [('metrics',metrics),('paired_bootstrap',bootstrap),('seed_sensitivity',sensitivity)]:
            path=self.output/(name+'.json'); ne.atomic_json(path,value); artifacts.append(path)
        self.stage_record('evaluation_summary',artifacts,comparison_status='SUPPLEMENTARY',
            prior_February_May_exposure='UNKNOWN',unseen_test_claim_permitted=False,
            calibration='fixed December common pool; January excluded',ACI_XAI='original study only')
        emit('evaluation_summary_complete',metric_records=len(metrics),bootstrap_records=len(bootstrap),seed_records=len(sensitivity))


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['inspect','devpilot','tune','final','infer','evaluate'])
    parser.add_argument('--protocol',default=str(ne.EXTENSION/'protocol.json'))
    parser.add_argument('--output',default=str(ne.EXTENSION/'evidence'/'neural_run_v2'))
    parser.add_argument('--device',choices=['cpu','cuda'])
    parser.add_argument('--horizons',type=int,nargs='+',choices=ne.HORIZONS,default=list(ne.HORIZONS))
    parser.add_argument('--families',nargs='+',choices=ne.NEURALS,default=list(ne.NEURALS))
    parser.add_argument('--candidates',nargs='+',choices=[c['candidate_id'] for c in ne.candidate_grid()])
    parser.add_argument('--max-evaluations',type=int,default=0,help='Stop after this many newly completed candidate-fold evaluations; zero means all')
    parser.add_argument('--freeze'); parser.add_argument('--allow-later-data',action='store_true')
    parser.add_argument('--archive'); parser.add_argument('--period',choices=['calibration','evaluation'],default='calibration')
    args=parser.parse_args(argv)
    runner=Runner(args)
    getattr(runner,args.stage)()


if __name__=='__main__':
    main()
