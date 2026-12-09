"""Read-only independent numerical audit of completed development artifacts.

No runner scoring helper is imported; no model is fitted or unpickled. This
module opens only feature exports and development evidence, never raw archive,
December calibration or January test partitions. In-progress units are pending.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/stage2_audit'
FAMILIES=('ExtraTrees','LightGBM','CatBoost')
HORIZONS=(4,12,96)
ZONE='Asia/Shanghai'
STEP=pd.Timedelta(minutes=15)
TOL=1e-10


def digest(path): return sha256(Path(path).read_bytes()).hexdigest()
def load_json(path): return json.loads(Path(path).read_text(encoding='utf-8'))
def timestamp(value): return pd.Timestamp(value,tz=ZONE)


def independent_metrics(y,prediction):
    y=np.asarray(y,dtype=np.float64);prediction=np.asarray(prediction,dtype=np.float64)
    if y.ndim!=1 or y.shape!=prediction.shape or not len(y):raise ValueError('Metric arrays need identical nonempty one-dimensional shape')
    if not np.isfinite(y).all() or not np.isfinite(prediction).all():raise ValueError('Metric arrays contain nonfinite values')
    errors=prediction-y
    return dict(n=len(y),mae_mw=float(np.sum(np.abs(errors))/len(y)),
                rmse_mw=float(np.sqrt(np.sum(errors*errors)/len(y))),
                mbe_mw=float(np.sum(errors)/len(y)),
                nmae_percent_capacity=float(100*np.sum(np.abs(errors))/(20*len(y))))


def indexed_csv(path):
    frame=pd.read_csv(path)
    frame.index=pd.DatetimeIndex(pd.to_datetime(frame.target_time,utc=True)).tz_convert(ZONE)
    return frame


class Audit:
    def __init__(self):
        self.checks=[];self.pending=[];self.metrics=[];self.sources={};self.features={}
        self.cache_count=0;self.successful_trees=[];self.sections={}

    def check(self,condition,label,detail=None):
        item={'check':label,'passed':bool(condition)}
        if detail is not None:item['detail']=detail
        self.checks.append(item)
        if not condition:raise AssertionError(label+(': '+str(detail) if detail is not None else ''))

    def close(self,actual,expected,label):
        actual=np.asarray(actual,dtype=float);expected=np.asarray(expected,dtype=float)
        okay=actual.shape==expected.shape and np.allclose(actual,expected,rtol=0,atol=TOL,equal_nan=False)
        self.check(okay,label)

    def source(self,path):
        path=Path(path)
        self.sources[str(path.relative_to(ROOT))]=digest(path)

    def feature(self,h):
        if h not in self.features:
            manifest=load_json(ROOT/'evidence/features/feature_manifest.json')
            path=ROOT/f'evidence/features/development_features_h{h}.csv'
            self.check(digest(path)==manifest['horizons'][str(h)]['files']['csv']['sha256'],f'feature h{h} export hash')
            frame=indexed_csv(path)
            self.check(frame.index.is_unique and frame.index.is_monotonic_increasing,f'feature h{h} ordered unique targets')
            self.check(len(frame)==11712-96-h,f'feature h{h} complete cohort count')
            self.check((frame.index>=timestamp('2018-08-01')).all() and (frame.index<timestamp('2018-12-01')).all(),f'feature h{h} development scope')
            self.features[h]=frame;self.source(path)
        return self.features[h]

    def check_forecast(self,frame,expected,h,label,raw='raw',pred='prediction',actual='y'):
        self.check(frame.index.equals(expected.index),label+' exact predeclared target keys')
        self.check(frame.index.is_unique and frame.index.is_monotonic_increasing,label+' no duplicate/reordered keys')
        origins=pd.DatetimeIndex(pd.to_datetime(frame.origin_time,utc=True)).tz_convert(ZONE)
        self.check(origins.equals(frame.index-h*STEP),label+' origin equals target minus horizon')
        self.close(frame[actual],expected.y,label+' observed targets agree')
        self.check(np.isfinite(frame[[raw,pred]].to_numpy()).all(),label+' finite full forecast coverage')
        self.close(frame[pred],np.clip(frame[raw],0,20),label+' capacity clipping exact')
        for field in ('fit_label_max_time','selection_label_max_time'):
            if field in frame:
                times=pd.DatetimeIndex(pd.to_datetime(frame[field],utc=True)).tz_convert(ZONE)
                self.check((times<origins).all(),label+' strictly past '+field)

    def metric_match(self,observed,recomputed,label):
        for name,value in recomputed.items():
            alias='nmae_percent' if name=='nmae_percent_capacity' and 'nmae_percent' in observed else name
            self.close([observed[alias]],[value],label+' '+name)

    def cv_record(self,record,label):
        self.check(len(record['block_results'])==3,label+' three blocks')
        success=all(block['status']=='ok' for block in record['block_results'])
        self.check((record['status']=='ok')==success,label+' candidate status follows all blocks')
        if success:
            errors=[block['metrics']['mae_mw'] for block in record['block_results']]
            self.close([record['mean_mae'],record['std_mae']],[np.mean(errors),np.std(errors)],label+' unweighted fold mean and std')

    def selected_tree(self,selection,label):
        groups=[item for item in selection['group_selection'] if item['status']=='ok' and np.isfinite(item['mean_mae'])]
        best_score=min(item['mean_mae'] for item in groups)
        eligible=[item for item in groups if item['mean_mae']<=best_score+1e-6]
        chosen_group=min(eligible,key=lambda item:(['F1','F2','F3'].index(item['group']),item['std_mae']))['group']
        self.check(selection['group']==chosen_group,label+' prespecified simpler-group tolerance tie rule')
        candidates=[item for item in selection['search'] if item['status']=='ok' and np.isfinite(item['mean_mae'])]
        winner=min(candidates,key=lambda item:(item['mean_mae'],item['std_mae'],item['candidate_id']))
        self.check(selection['winner_id']==winner['candidate_id'],label+' independent candidate ordering')
        fitted=selection.get('outer_result',selection.get('final_fit'))
        self.check(fitted['group']==chosen_group and fitted['config']==winner['config'],label+' fitted group/config matches selected candidate')

    def tree_cache(self,directory,signature):
        for path in sorted((directory/'cache').glob('*.json')):
            record=load_json(path);h=record['h'];frame=self.feature(h)
            self.check(record['signature']==signature,path.stem+' cache source identity')
            if record['status']!='ok':
                self.check(record['status']=='failed' and bool(record.get('error')),path.stem+' failure disclosed')
                continue
            b=pd.Timestamp(record['b']);e=pd.Timestamp(record['e'])
            train=frame.loc[frame.index<b-h*STEP];valid=frame.loc[(frame.index>=b)&(frame.index<e)]
            self.check(record['train_rows']==len(train) and record['validation_rows']==len(valid),path.stem+' exact cache cohorts')
            self.check(pd.Timestamp(record['fit_label_max_time'])==train.index.max()<valid.index.min()-h*STEP,path.stem+' cache training cutoff')
            array_path=path.with_suffix('.npz')
            self.check(digest(array_path)==record['prediction_sha256'],path.stem+' prediction cache hash')
            with np.load(array_path,allow_pickle=False) as archive:raw=archive['raw']
            recomputed=independent_metrics(valid.y,np.clip(raw,0,20))
            self.metric_match(record['metrics'],recomputed,path.stem+' cached metrics')
            self.check(int(((raw<0)|(raw>20)).sum())==record['raw_clip_count'],path.stem+' clipped row count')
            if 'model_path' in record:
                self.check(digest(ROOT/record['model_path'])==record['model_sha256'],path.stem+' saved model hash')
            self.cache_count+=1

    def trees(self):
        directory=ROOT/'evidence/development_models';manifest_path=directory/'run_manifest.json'
        if not manifest_path.exists():self.pending.append('tree run manifest');return
        manifest=load_json(manifest_path);signature=manifest['source_signature']
        expected_signature=sha256(json.dumps(manifest['source_hashes'],sort_keys=True).encode()).hexdigest()
        self.check(signature==expected_signature,'tree source-signature arithmetic')
        for relative,expected_hash in manifest['source_hashes'].items():
            self.check(digest(ROOT/relative)==expected_hash,'tree frozen source '+relative)
        # Audit stable completed family/horizon artifacts first. Cache scan only
        # occurs after the parent marks the full run complete to avoid race reads.
        for h in HORIZONS:
            feature=self.feature(h);expected=feature.loc[feature.index>=timestamp('2018-09-01')]
            for family in FAMILIES:
                prefix=f'{family}_h{h}';selection_path=directory/(prefix+'_final_selection.json')
                if not selection_path.exists():self.pending.append(prefix);continue
                selection=load_json(selection_path)
                self.check(selection.get('status')=='complete' and selection['source_signature']==signature,prefix+' final completion identity')
                path=directory/(prefix+'_honest_oof.csv');frame=indexed_csv(path);self.source(path)
                self.check_forecast(frame,expected,h,prefix)
                self.check(set(frame.family)=={family} and set(frame.horizon_steps)=={h},prefix+' family/horizon identity')
                for month,part in frame.groupby('fold'):
                    self.check(set(part.index.strftime('%Y-%m'))=={month},prefix+' '+month+' target-calendar fold')
                    self.metrics.append(dict(scope='honest_tree',horizon_steps=h,model=family,fold=month,**independent_metrics(part.y,part.prediction)))
                nested=load_json(directory/(prefix+'_nested_selection.json'))
                self.check([item['fold'] for item in nested]==['2018-09','2018-10','2018-11'],prefix+' three honest folds')
                for fold in nested:
                    self.check(len(fold['search'])==16,prefix+' '+fold['fold']+' 16 candidates')
                    for record in fold['search']+fold['group_selection']:self.cv_record(record,prefix+' '+fold['fold'])
                    self.selected_tree(fold,prefix+' '+fold['fold'])
                path=directory/(prefix+'_fixed_ablations.csv');ab=indexed_csv(path);self.source(path)
                self.check(len(ab)==3*len(expected),prefix+' fixed ablation total rows')
                for group,part in ab.groupby('group'):
                    self.check_forecast(part,expected,h,prefix+' '+group)
                    for month,rows in part.groupby('fold'):
                        self.metrics.append(dict(scope='fixed_ablation',horizon_steps=h,model=family,fold=month,group=group,**independent_metrics(rows.y,rows.prediction)))
                self.check(set(ab.group)=={'F1','F2','F3'},prefix+' fixed groups all present')
                cutoff=timestamp('2018-12-01')-h*STEP
                self.check(pd.Timestamp(selection['selection_cutoff_exclusive'])==cutoff and pd.Timestamp(selection['selection_label_max_time'])<cutoff,prefix+' final selector cutoff')
                for group_record in selection['group_selection']:
                    group_rows=ab.loc[(ab.group==group_record['group'])&(ab.index<cutoff)]
                    scores=[independent_metrics(rows.y,rows.prediction)['mae_mw'] for _,rows in group_rows.groupby('fold')]
                    self.close([group_record['mean_mae'],group_record['std_mae']],[np.mean(scores),np.std(scores)],prefix+' final '+group_record['group']+' purged ablation selection arithmetic')
                self.selected_tree(selection,prefix+' final')
                final=selection['final_fit'];train=feature.loc[feature.index<cutoff]
                self.check(final['status']=='ok' and final['source_signature']==signature,prefix+' final model provenance')
                self.check(final['train_rows']==len(train) and pd.Timestamp(final['fit_label_max_time'])==train.index.max(),prefix+' final fit exact cutoff/count')
                self.check(digest(directory/'models'/(prefix+'_final.joblib'))==final['model_sha256'],prefix+' final model hash')
                for record in selection['search']:self.cv_record(record,prefix+' final search')
                self.successful_trees.append(prefix);self.source(selection_path)
        if manifest['status']=='complete':
            self.check(len(self.successful_trees)==9,'tree completion all nine units')
            for relative,expected_hash in manifest['output_hashes'].items():self.check(digest(ROOT/relative)==expected_hash,'tree output hash '+relative)
            self.tree_cache(directory,signature)
        else:self.pending.append('tree full run completion/cache audit')
        self.sections['trees']={'manifest_status':manifest['status'],'completed_units':len(self.successful_trees),'required_units':9,'successful_cache_records_recomputed':self.cache_count}

    def stacking(self):
        directory=ROOT/'evidence/development_stacking';path=directory/'run_manifest.json'
        if not path.exists():self.pending.append('stacking run');return
        manifest=load_json(path)
        self.check(manifest['status']=='complete','stacking declared complete')
        for relative,expected_hash in {**manifest['sources'],**manifest['artifacts']}.items():self.check(digest(ROOT/relative)==expected_hash,'stacking source/output '+relative)
        metrics=load_json(directory/'metrics.json');coefficients=load_json(directory/'coefficients.json')
        for h in HORIZONS:
            expected=self.feature(h).loc[lambda x:x.index>=timestamp('2018-10-01')]
            path=directory/f'h{h}_independent_meta_predictions.csv';frame=indexed_csv(path);self.source(path)
            self.check_forecast(frame,expected,h,f'Ridge h{h}',raw='Ridge_raw',pred='Ridge')
            origins=pd.to_datetime(frame.origin_time,utc=True)
            self.check((pd.to_datetime(frame.meta_fit_label_max_time,utc=True)<origins).all(),f'Ridge h{h} meta training strictly earlier')
            self.check(set(frame.fold)=={'2018-10','2018-11'},f'Ridge h{h} no September independent score')
            for month,part in frame.groupby('fold'):
                models=['persistence','seasonal_naive',*FAMILIES,'Ridge',*['Ridge_without_'+f for f in FAMILIES]]
                for model in models:
                    result=independent_metrics(part.y,part[model])
                    stored=[r for r in metrics if r['horizon_steps']==h and r['fold']==month and r['model']==model]
                    self.check(len(stored)==1,f'Ridge metrics unique h{h} {month} {model}')
                    self.metric_match(stored[0],result,f'Ridge metric h{h} {month} {model}')
                    self.metrics.append(dict(scope='independent_meta_common',horizon_steps=h,model=model,fold=month,**result))
                for coefficient in [r for r in coefficients if r['horizon_steps']==h and r['fold']==month]:
                    raw_coef=np.asarray(coefficient['standardized_coefficients'])/np.asarray(coefficient['scaler_scales'])
                    raw_intercept=coefficient['standardized_intercept']-np.dot(raw_coef,coefficient['scaler_means'])
                    self.close(raw_coef,coefficient['raw_mw_coefficients'],f'Ridge h{h} {month} coefficient back transform')
                    self.close([raw_intercept],[coefficient['raw_mw_intercept']],f'Ridge h{h} {month} intercept back transform')
                    raw=part[coefficient['columns']].to_numpy()@raw_coef+raw_intercept
                    name='Ridge_without_'+coefficient['removed_component'] if 'removed_component' in coefficient else 'Ridge'
                    self.close(np.clip(raw,0,20),part[name],f'Ridge h{h} {month} {name} saved coefficient predictions')
        self.sections['stacking']={'status':'complete','metric_records_recomputed':len(metrics),'coefficient_records':len(coefficients)}

    def sarima(self):
        directory=ROOT/'evidence/sarima'
        total_rows=0;completed=0
        for h in HORIZONS:
            manifest_path=directory/f'h{h}_honest_manifest.json'
            final_path=directory/f'h{h}_final_manifest.json'
            if not manifest_path.exists() or not final_path.exists():self.pending.append(f'SARIMA h{h} honest/final');continue
            manifest=load_json(manifest_path);final_manifest=load_json(final_path)
            self.check(manifest['complete'] and final_manifest['complete'],f'SARIMA h{h} declared honest/final completion')
            self.check([item['label'] for item in manifest['results']]==[f'honest_h{h}_{month}' for month in ('201809','201810','201811')],f'SARIMA h{h} exactly three chronological honest folds')
            self.check(manifest['identity']==final_manifest['identity'],f'SARIMA h{h} matching honest/final source identity')
            identity=manifest['identity']
            for relative,expected_hash in identity['implementation_sha256'].items():self.check(digest(ROOT/relative)==expected_hash,'SARIMA implementation '+relative)
            self.check(digest(ROOT/'protocol/protocol.json')==identity['protocol_sha256'],f'SARIMA h{h} protocol hash')
            prediction_path=directory/f'h{h}_honest_oof.csv'
            self.check(digest(prediction_path)==manifest['prediction_sha256'],f'SARIMA h{h} honest predictions hash')
            feature=self.feature(h);expected=feature.loc[feature.index>=timestamp('2018-09-01')]
            frame=indexed_csv(prediction_path);self.source(prediction_path)
            self.check_forecast(frame,expected,h,f'SARIMA h{h}')
            self.check(frame.eligible.all() and frame.predeclared_cohort.all(),f'SARIMA h{h} no silent denominator loss')
            self.check(set(frame.station)=={'Station01'} and set(frame.horizon_steps)=={h},f'SARIMA h{h} station/horizon identity')
            for item in manifest['results']:
                rows=frame.loc[frame.fold==item['label']]
                result=independent_metrics(rows.y,rows.prediction)
                self.metric_match(item['scores'],result,'SARIMA '+item['label'])
                self.metrics.append(dict(scope='honest_sarima',horizon_steps=h,model='SARIMA',fold=rows.index[0].strftime('%Y-%m'),**result))
                fit=load_json(directory/'fit_cache'/(item['fit_cache_key']+'.json'))
                self.check(fit['status']=='converged' and fit['attempts'][-1]['converged'],'SARIMA '+item['label']+' convergence')
                self.check(np.isfinite(fit['params']).all(),'SARIMA '+item['label']+' finite fitted parameters')
                self.check(pd.Timestamp(fit['max_training_label'])<rows.index.min()-h*STEP,'SARIMA '+item['label']+' fit boundary')
            selection_path=directory/f'final_selection_h{h}.json'
            self.check(digest(selection_path)==final_manifest['selection_sha256'],f'SARIMA h{h} final selection hash')
            selection=load_json(selection_path);cutoff=timestamp('2018-12-01')-h*STEP
            self.check(pd.Timestamp(selection['fit_cutoff_exclusive'])==cutoff,f'SARIMA h{h} final fit cutoff')
            self.check(pd.Timestamp(selection['selection_label_max_time'])<cutoff,f'SARIMA h{h} final selection label cutoff')
            self.check(selection['fitted']['status']=='converged',f'SARIMA h{h} final convergence')
            for month in ('201809','201810','201811'):
                search=load_json(directory/f'honest_h{h}_{month}_selection.json')
                self.check(sorted(candidate['candidate_id'] for candidate in search['candidates'])==list(range(8)),f'SARIMA h{h} {month} fixed eight distinct candidates')
                for candidate in search['candidates']:
                    if candidate['status']=='eligible':
                        self.check(len(candidate['blocks'])==3,f'SARIMA h{h} {month} all three inner blocks')
                        maes=[block['scores']['mae_mw'] for block in candidate['blocks']]
                        self.close([candidate['mean_mae_mw'],candidate['std_mae_mw']],[np.mean(maes),np.std(maes)],f'SARIMA h{h} {month} inner fold aggregate')
            total_rows+=len(frame);completed+=1;self.source(selection_path)
        aggregate_path=directory/'honest_completed.json'
        if completed==3:
            aggregate=load_json(aggregate_path)
            self.check(aggregate['complete'] and aggregate['fold_count']==9 and set(aggregate['completed_horizons'])==set(HORIZONS),'SARIMA full aggregate completion')
            self.check(digest(directory/'honest_oof_predictions.csv')==aggregate['aggregate_sha256'],'SARIMA aggregate prediction hash')
            self.native_forecast_reproduction(directory)
        self.sections['sarima']={'completed_horizons':completed,'required_horizons':3,'honest_rows_recomputed':total_rows}

    def native_forecast_reproduction(self,directory):
        path=directory/'native_forecast_reproduction_20261013.json'
        if not path.exists():self.pending.append('SARIMA native prefix-filter forecast reproduction');return
        report=load_json(path)
        self.check(report['status']=='passed' and report['expected_checks']==27 and len(report['checks'])==27,'SARIMA native reproduction all 27 checks')
        self.check(report['source_sha256']==digest(ROOT/'research/check_saved_sarima_forecasts.py'),'SARIMA native reproduction reviewed source identity')
        self.check(report['development_sha256']==digest(ROOT/'data/development/station01_aug_nov2018_grid.csv'),'SARIMA native reproduction development identity')
        self.check(report['estimator_refits']==0 and report['holdout_values_parsed'] is False
                   and report['atol_mw']==1e-9 and report['rtol']==1e-10,'SARIMA native reproduction unchanged tolerance and scope')
        for relative,expected_hash in report['artifact_hashes'].items():
            self.check(digest(ROOT/relative)==expected_hash,'SARIMA native reproduction artifact '+relative)
            self.source(ROOT/relative)
        expected_rows={}
        required_artifacts={directory/'honest_completed.json'}
        for h in HORIZONS:
            required_artifacts.update((directory/f'h{h}_honest_oof.csv',directory/f'h{h}_honest_manifest.json'))
            frame=indexed_csv(directory/f'h{h}_honest_oof.csv')
            for fold,rows in frame.groupby('fold',sort=True):
                for position in (0,len(rows)//2,len(rows)-1):
                    row=rows.iloc[position]
                    expected_rows[(h,fold,row.name)]=row
                    required_artifacts.add(directory/'fit_cache'/(row.fit_cache_key+'.json'))
        self.check({str(p.relative_to(ROOT)) for p in required_artifacts}==set(report['artifact_hashes']),
                   'SARIMA native reproduction binds every read prediction/parameter artifact')
        observed={}
        errors=[]
        for row in report['checks']:
            key=(row['horizon'],row['fold'],pd.Timestamp(row['target_time']))
            self.check(key not in observed and key in expected_rows,'SARIMA native reproduction unique planned first/middle/last target')
            observed[key]=row
            source=expected_rows[key]
            origin=pd.Timestamp(row['origin_time'])
            self.check(origin==pd.Timestamp(source.origin_time)==key[2]-key[0]*STEP
                       and pd.Timestamp(row['max_history_time'])==origin,'SARIMA native reproduction exact causal history boundary')
            self.check(row['history_rows']==int((origin-timestamp('2018-08-01'))/STEP)+1,
                       'SARIMA native reproduction complete causal prefix length')
            self.check(row['frozen_fit_cache_key']==source.fit_cache_key,'SARIMA native reproduction frozen parameter identity')
            self.close([row['saved_batch_raw_mw']],[source.raw],'SARIMA native reproduction same saved raw forecast')
            error=abs(row['native_get_forecast_raw_mw']-source.raw)
            self.close([row['absolute_error_mw']],[error],'SARIMA native reproduction error arithmetic')
            self.check(row['passed'] is True and np.isfinite(row['native_get_forecast_raw_mw'])
                       and np.isclose(row['native_get_forecast_raw_mw'],source.raw,atol=1e-9,rtol=1e-10),'SARIMA native reproduction numerical equality')
            errors.append(error)
        self.check(set(observed)==set(expected_rows),'SARIMA native reproduction exact sampled cohort')
        self.close([report['max_absolute_error_mw']],[max(errors)],'SARIMA native reproduction maximum error arithmetic')
        self.source(path);self.source(ROOT/'research/check_saved_sarima_forecasts.py')
        self.sections['sarima_native_reproduction']={'status':'passed','checks':27,
            'scope':'First/middle/last saved row per fold independently prefix-filtered with frozen parameters; no refitting. This is bounded sampled prediction evidence.'}

    def comparison(self):
        directory=ROOT/'evidence/development_comparison';path=directory/'run_manifest.json'
        if not path.exists():self.pending.append('common comparison/strata run');return
        manifest=load_json(path)
        self.check(manifest['status']=='complete','comparison declared completion')
        for relative,expected_hash in {**manifest['source_hashes'],**manifest['artifacts']}.items():self.check(digest(ROOT/relative)==expected_hash,'comparison file hash '+relative)
        saved=pd.read_csv(directory/'stratified_metrics.csv')
        choices=load_json(directory/'model_choices.json');thresholds=load_json(directory/'ramp_thresholds.json')
        model_order=['persistence','seasonal_naive','SARIMA',*FAMILIES,'Ridge']
        recomputed_count=0
        for h in HORIZONS:
            feature=self.feature(h);expected=feature.loc[feature.index>=timestamp('2018-09-01')]
            path=directory/f'h{h}_common_predictions.csv';frame=indexed_csv(path);self.source(path)
            self.check(frame.index.equals(expected.index),f'comparison h{h} common cohort exact')
            self.close(frame.y,expected.y,f'comparison h{h} targets exact')
            for model in model_order:
                if model in FAMILIES:
                    source=indexed_csv(ROOT/f'evidence/development_models/{model}_h{h}_honest_oof.csv')['prediction']
                elif model=='SARIMA':source=indexed_csv(ROOT/f'evidence/sarima/h{h}_honest_oof.csv')['prediction']
                elif model=='Ridge':source=indexed_csv(ROOT/f'evidence/development_stacking/h{h}_independent_meta_predictions.csv')['Ridge']
                else:source=expected[model]
                self.close(frame.loc[source.index,model],source,f'comparison h{h} {model} source exact')
            for month,rows in frame.groupby(frame.index.strftime('%Y-%m')):
                cutoff=timestamp(month+'-01')-h*STEP
                train=feature.loc[(feature.index<cutoff)&feature.daylight&feature.realised_ramp_mw.notna()]
                q1,q2=np.quantile(train.realised_ramp_mw.to_numpy(),[1/3,2/3],method='linear')
                threshold=thresholds[str(h)][month]
                self.close([threshold['low_upper_mw'],threshold['medium_upper_mw']],[q1,q2],f'comparison h{h} {month} training-only ramp quantiles')
                self.check(threshold['fit_rows']==len(train) and pd.Timestamp(threshold['fit_label_max_time'])==train.index.max(),f'comparison h{h} {month} threshold provenance')
                ramp=rows.realised_ramp_mw;day=rows.daylight.to_numpy(dtype=bool)
                masks={'all_hours':np.ones(len(rows),dtype=bool),'daylight':day,'night':~day,
                       'ramp_low_all_hours':(ramp<=q1).to_numpy(),
                       'ramp_medium_all_hours':((ramp>q1)&(ramp<=q2)).to_numpy(),
                       'ramp_high_all_hours':(ramp>q2).to_numpy()}
                masks.update({name.replace('_all_hours','_daylight'):mask&day for name,mask in list(masks.items()) if name.startswith('ramp_')})
                for model in (model_order[:-1] if month=='2018-09' else model_order):
                    for stratum,mask in masks.items():
                        subset=rows.iloc[np.flatnonzero(mask)]
                        stored=saved.loc[(saved.horizon_steps==h)&(saved.fold==month)&(saved.model==model)&(saved.stratum==stratum)]
                        self.check(len(stored)==1,f'strata unique h{h} {month} {model} {stratum}')
                        record=stored.iloc[0]
                        self.check(record['n']==len(subset) and record.represented_days==subset.index.normalize().nunique(),f'strata counts h{h} {month} {model} {stratum}')
                        if len(subset):self.metric_match(record,independent_metrics(subset.y,subset[model]),f'strata arithmetic h{h} {month} {model} {stratum}')
                        else:self.check(pd.isna(record.mae_mw) and pd.isna(record.rmse_mw),f'empty stratum disclosed h{h} {month} {model} {stratum}')
                        recomputed_count+=1
            cutoff=timestamp('2018-12-01')-h*STEP
            allowed=frame.loc[frame.index<cutoff]
            family_scores={model:float(np.mean([independent_metrics(rows.y,rows[model])['mae_mw'] for _,rows in allowed.groupby(allowed.index.month)])) for model in FAMILIES}
            strongest=min(FAMILIES,key=lambda model:(family_scores[model],FAMILIES.index(model)))
            choice=next(item for item in choices if item['horizon_steps']==h)
            self.check(choice['strongest_tree']==strongest,f'choice h{h} strongest tree from permitted labels')
            for model,score in family_scores.items():self.close([choice['three_month_purged_fold_mean_mae_for_selection'][model]],[score],f'choice h{h} {model} purged score')
            allowed=allowed.loc[allowed.index>=timestamp('2018-10-01')]
            candidates=['persistence','seasonal_naive','SARIMA',strongest,'Ridge']
            scores={model:float(np.mean([independent_metrics(rows.y,rows[model])['mae_mw'] for _,rows in allowed.groupby(allowed.index.month)])) for model in candidates}
            selected=min(candidates,key=lambda model:(scores[model],model_order.index(model)))
            self.check(choice['primary_interval_recipient']==selected,f'choice h{h} recipient independent ranking')
            self.check(choice['recipient_rows']==len(allowed) and pd.Timestamp(choice['selection_label_max_time'])==allowed.index.max()<cutoff,f'choice h{h} exact purged cohort')
            for model,score in scores.items():self.close([choice['recipient_selection_mean_monthly_mae'][model]],[score],f'choice h{h} {model} recipient score')
            for month,rows in frame.loc[frame.index>=timestamp('2018-10-01')].groupby(frame.loc[frame.index>=timestamp('2018-10-01')].index.strftime('%Y-%m')):
                for model in model_order:self.metrics.append(dict(scope='seven_model_common',horizon_steps=h,model=model,fold=month,**independent_metrics(rows.y,rows[model])))
        self.check(recomputed_count==len(saved),'comparison all stratified metrics independently recomputed')
        self.sections['comparison']={'status':'complete','stratified_metric_records_recomputed':recomputed_count,'model_choices_recomputed':3}

    def explanations(self):
        directory=ROOT/'evidence/development_explanations_v2';path=directory/'run_manifest.json'
        if not path.exists() or load_json(path)['status']!='complete':self.pending.append('SHAP/blocked-permutation run');return
        manifest=load_json(path)
        review_path=ROOT/manifest['adapter_review_path'];review=load_json(review_path)
        self.check(digest(review_path)==manifest['adapter_review_sha256'],'explanation independent adapter clearance hash')
        self.check(review['status']=='passed' and review['adapter_sha256']==digest(ROOT/'research/native_tree_shap.py')
                   and review['runner_sha256']==digest(ROOT/'research/explanation_runner.py'),'explanation exact reviewed adapter and runner')
        self.source(review_path)
        for relative,expected_hash in manifest['source_hashes'].items():self.check(digest(ROOT/relative)==expected_hash,'explanation source '+relative)
        for relative,expected_hash in manifest['artifact_hashes'].items():self.check(digest(directory/relative)==expected_hash,'explanation artifact '+relative)
        execution_path=directory/'parallel_execution_context_20261013.json'
        execution=load_json(execution_path)
        required_partitions={f'h{h}_{month}' for h in HORIZONS for month in ('2018-09','2018-10','2018-11')}
        self.check(execution['status']=='dispatch_complete_and_all_partitions_individually_audited'
                   and execution['all_coordinator_and_worker_writers_exited'] is True
                   and execution['final_coordinator_exit_code']==0
                   and execution['completed_partitions']==execution['required_partitions']==9
                   and set(execution['partitions'])==required_partitions,'explanation complete execution provenance index')
        self.check(execution['scientific_settings_changed'] is False and execution['calibration_outcomes_read'] is False
                   and execution['january_outcomes_read'] is False,'explanation execution scope unchanged')
        for relative,expected_hash in execution['source_and_control_artifact_hashes'].items():
            self.check(digest(ROOT/relative)==expected_hash,'explanation preserved control evidence '+relative)
            self.source(ROOT/relative)
        for partition,record in execution['partitions'].items():
            self.check(digest(directory/partition/'result.json')==record['result_sha256'],'explanation indexed partition '+partition)
            context=directory/partition/'execution_context.json'
            self.check((digest(context) if context.exists() else None)==record['execution_context_sha256'],
                       'explanation indexed exact historical execution context '+partition)
        self.source(execution_path)
        partitions=0;explained_rows=0;permutation_records=0
        for h in HORIZONS:
            feature=self.feature(h)
            for month in ('2018-09','2018-10','2018-11'):
                folder=directory/f'h{h}_{month}';plan=load_json(folder/'plan.json');result=load_json(folder/'result.json')
                self.check(result['status']=='complete',f'explanation h{h} {month} partition complete')
                context_path=folder/'execution_context.json'
                if context_path.exists():self.parallel_explanation_provenance(context_path,f'h{h}_{month}')
                arrays=np.load(folder/'shap_values.npz',allow_pickle=False)
                values=arrays['values'];base=arrays['base_values'];raw=arrays['raw'];features=arrays['features'].tolist()
                ids=pd.DatetimeIndex(pd.to_datetime(arrays['target_ids'],utc=True)).tz_convert(ZONE)
                planned_ids=pd.DatetimeIndex(pd.to_datetime(plan['sample_target_ids'],utc=True)).tz_convert(ZONE)
                background=pd.DatetimeIndex(pd.to_datetime(plan['background_target_ids'],utc=True)).tz_convert(ZONE)
                self.check(ids.equals(planned_ids) and ids.is_unique and len(ids)<=2048,f'explanation h{h} {month} exact uniform sample identity')
                self.check(background.is_unique and len(background)<=256 and (background<timestamp(month+'-01')-h*STEP).all(),f'explanation h{h} {month} earlier background')
                earlier=feature.loc[feature.index<timestamp(month+'-01')-h*STEP]
                outer=feature.loc[(feature.index>=timestamp(month+'-01'))&(feature.index<timestamp(month+'-01')+pd.offsets.MonthBegin(1))]
                for selected,source,limit,name in [(ids,outer,2048,'sample'),(background,earlier,256,'background')]:
                    positions=np.sort(np.random.default_rng(20261012+h).choice(len(source),min(limit,len(source)),replace=False))
                    self.check(selected.equals(source.index[positions]),f'explanation h{h} {month} exact seeded uniform {name}')
                adapter=load_json(folder/'adapter_validation.json');metadata=adapter['metadata']
                self.check(adapter['status']=='passed' and adapter['adapter_sha256']==digest(ROOT/'research/native_tree_shap.py'),f'explanation h{h} {month} adapter identity')
                self.check(metadata['adapter']=='native_branch_rank_v1' and metadata['family']==plan['family']
                           and metadata['feature_names_unchanged'] is True and metadata['raw_output_units']=='MW',f'explanation h{h} {month} native adapter schema')
                checks={record['label']:record for record in adapter['equivalence_checks']}
                required={'entire_permitted_earlier_training':len(earlier),'entire_outer_month':len(outer),
                          'random_featurewise_background_sample_coalitions':1024}
                self.check(set(checks)==set(required),f'explanation h{h} {month} all native equivalence populations')
                for label,count in required.items():
                    record=checks[label]
                    self.check(record['passed'] is True and record['rows']==count and record['atol']==record['rtol']==1e-10
                               and np.isfinite(record['max_abs_error_mw']) and record['max_abs_error_mw']>=0,f'explanation h{h} {month} native equivalence {label}')
                self.check(metadata['background_equivalence']['passed'] is True and metadata['background_equivalence']['rows']==len(background),f'explanation h{h} {month} native background equivalence')
                self.close(base,np.full(len(ids),metadata['encoded_expected_value_mw']),f'explanation h{h} {month} base value is encoded background mean')
                self.check(features==plan['features'],f'explanation h{h} {month} exact feature schema')
                self.close(arrays['feature_values'],feature.loc[ids,features],f'explanation h{h} {month} saved feature values')
                source=indexed_csv(ROOT/f'evidence/development_models/{plan["family"]}_h{h}_honest_oof.csv')
                self.close(raw,source.loc[ids,'raw'],f'explanation h{h} {month} same raw outer forecasts')
                errors=np.abs(base+values.sum(axis=1)-raw)
                self.check(np.allclose(base+values.sum(axis=1),raw,atol=1e-5,rtol=1e-5),f'explanation h{h} {month} raw SHAP additivity')
                self.close([result['additivity']['max_abs_error_mw'],result['additivity']['mean_abs_error_mw']],[errors.max(),errors.mean()],f'explanation h{h} {month} additivity report arithmetic')
                rankings=load_json(folder/'shap_rankings.json');sample=feature.loc[ids]
                threshold=plan['thresholds'];q1=threshold['low_upper_mw'];q2=threshold['medium_upper_mw']
                def masks(rows):
                    day=rows.daylight.to_numpy(bool);ramp=rows.realised_ramp_mw
                    answer={'all_hours':np.ones(len(rows),bool),'daylight':day,'night':~day,
                            'ramp_low_all_hours':(ramp<=q1).to_numpy(),
                            'ramp_medium_all_hours':((ramp>q1)&(ramp<=q2)).to_numpy(),
                            'ramp_high_all_hours':(ramp>q2).to_numpy()}
                    answer.update({name.replace('_all_hours','_daylight'):mask&day for name,mask in list(answer.items()) if name.startswith('ramp_')})
                    return answer
                for stratum,mask in masks(sample).items():
                    record=rankings[stratum];rows=sample.iloc[np.flatnonzero(mask)]
                    self.check(record['rows']==len(rows) and record['represented_days']==rows.index.normalize().nunique(),f'SHAP h{h} {month} {stratum} counts')
                    adequate=len(rows)>=30 and rows.index.normalize().nunique()>=5
                    self.check(record['ranking_status']==('adequate_for_descriptive_ranking' if adequate else 'insufficient_for_stable_ranking'),f'SHAP h{h} {month} {stratum} sufficiency')
                    if len(rows):
                        importance=np.abs(values[mask]).sum(axis=0)/len(rows)
                        self.close([record['features'][f]['mean_abs_shap_mw'] for f in features],importance,f'SHAP h{h} {month} {stratum} global means')
                        ranks=pd.Series(importance).rank(ascending=False,method='average').to_numpy()
                        self.close([record['features'][f]['rank'] for f in features],ranks,f'SHAP h{h} {month} {stratum} average-tie ranks')
                        for group,aggregate in record['incremental_groups'].items():
                            selected=[features.index(name) for name in aggregate['features']]
                            self.close([aggregate['sum_feature_mean_abs_shap_mw']],[importance[selected].sum()],f'SHAP h{h} {month} {stratum} {group} aggregate')
                full=feature.loc[(feature.index>=timestamp(month+'-01'))&(feature.index<timestamp(month+'-01')+pd.offsets.MonthBegin(1))]
                mappings=np.asarray(plan['day_permutations_source_day_indices'])
                n_days=full.index.normalize().nunique()
                self.check(mappings.shape==(20,n_days) and all(np.array_equal(np.sort(m),np.arange(n_days)) and not np.array_equal(m,np.arange(n_days)) for m in mappings),f'permutation h{h} {month} 20 nonidentity full-day bijections')
                self.check(len(full)==96*n_days==plan['complete_day_rows'] and plan['excluded_incomplete_day_rows']==0,f'permutation h{h} {month} all complete calendar days')
                original_error=np.abs(source.loc[full.index,'prediction'].to_numpy()-full.y.to_numpy())
                for record in load_json(folder/'blocked_permutation.json'):
                    mask=masks(full)[record['stratum']];replicates=np.asarray(record['delta_mae_replicates_mw'])
                    self.check(record['rows']==int(mask.sum()),f'permutation h{h} {month} stratum denominator')
                    if mask.any():
                        self.close([record['baseline_mae_mw']],[original_error[mask].sum()/mask.sum()],f'permutation h{h} {month} baseline recomputation')
                        self.check(len(replicates)==20,f'permutation h{h} {month} all 20 replicates')
                        expected=[replicates.mean(),replicates.std(ddof=1),*np.quantile(replicates,[.05,.95])]
                        self.close([record['mean_delta_mae_mw'],record['std_delta_mae_mw'],record['p05_delta_mae_mw'],record['p95_delta_mae_mw']],expected,f'permutation h{h} {month} replicate summaries')
                    else:self.check(len(replicates)==0 and record['mean_delta_mae_mw'] is None,f'permutation h{h} {month} empty condition explicit')
                    permutation_records+=1
                partitions+=1;explained_rows+=len(ids);self.source(folder/'result.json')
        self.check(partitions==9,'explanations all nine partitions audited')
        self.sections['explanations']={'status':'complete','partitions':partitions,'explained_rows':explained_rows,'permutation_summary_records':permutation_records,
                                      'limit':'Saved SHAP additivity/rank and permutation-summary arithmetic verified; perturbation model calls are not repeated.'}

    def parallel_explanation_provenance(self,path,partition):
        context=load_json(path)
        control=ROOT/'evidence/development_explanation_parallel_20261013'
        reviews=[candidate for candidate in control.glob('launcher_independent_review*.json')
                 if digest(candidate)==context['launcher_review_sha256']]
        self.check(bool(reviews),'parallel explanation preserved exact independent clearance '+partition)
        review_path=reviews[0]
        review=load_json(review_path)
        self.check(review['status']=='passed' and context['launcher_review_sha256']==digest(review_path),'parallel explanation exact independent clearance '+partition)
        candidates=[ROOT/'research/parallel_explanation_runner.py',*(control/'source_snapshots').glob('parallel_explanation_runner*.py')]
        launchers=[candidate for candidate in candidates if digest(candidate)==context['launcher_sha256']]
        self.check(bool(launchers) and context['launcher_sha256']==review['launcher_sha256'],'parallel explanation reviewed dispatcher current or preserved '+partition)
        amendments=[candidate for candidate in (ROOT/'protocol').glob('Execution_Resource_Amendment*.txt')
                    if digest(candidate)==context['resource_amendment_sha256']]
        self.check(bool(amendments) and context['resource_amendment_sha256']==review['resource_amendment_sha256'],
                   'parallel explanation unchanged reviewed resource amendment '+partition)
        amendment=amendments[0]
        monitors=[candidate for candidate in (ROOT/'research').glob('monitor_development_resources_v*.ps1')
                  if digest(candidate)==review['monitor_sha256']]
        self.check(bool(monitors),'parallel explanation preserved reviewed resource monitor '+partition)
        monitor=monitors[0]
        gates=[candidate for candidate in (ROOT/'evidence/resume_20261013').glob('*gate*.json')
               if digest(candidate)==context['resource_gate_sha256']]
        self.check(len(gates)==1,'parallel explanation unique saved immutable gate '+partition)
        gate=load_json(gates[0])
        self.check(gate['status']=='authorized' and gate['launcher_sha256']==context['launcher_sha256']
                   and gate['launcher_review_sha256']==digest(review_path) and gate['monitor_sha256']==digest(monitor),
                   'parallel explanation source-bound authorization '+partition)
        cpu=context['cpu']
        self.check(context['partition']==partition and cpu in range(16,24) and cpu in gate['allowed_cpus']
                   and context['processor_affinity']==1<<cpu and context['maximum_simultaneous_logical_cpus']==1,
                   'parallel explanation declared single-CPU partition allocation '+partition)
        self.check(context['scientific_settings_changed'] is False and context['maximum_explained_rows']==2048
                   and context['maximum_background_rows']==256 and context['permutations']==20
                   and context['seed']==20261012 and context['calibration_outcomes_read'] is False
                   and context['january_outcomes_read'] is False,'parallel explanation unchanged scientific settings '+partition)
        for relative,expected_hash in context['implementation_source_hashes'].items():
            self.check(digest(ROOT/relative)==expected_hash,'parallel explanation original implementation '+relative)
        for artifact in (path,review_path,gates[0],amendment,monitor,launchers[0]):
            self.source(artifact)

    def run(self):
        for label,method in [('trees',self.trees),('stacking',self.stacking),('sarima',self.sarima),('comparison',self.comparison),('explanations',self.explanations)]:
            try:method()
            except Exception as error:
                if not self.checks or self.checks[-1]['passed']:
                    self.checks.append({'check':label+' audit execution','passed':False,'detail':repr(error)})
                self.sections[label]={'status':'failed','error':repr(error)}
        failed=[c for c in self.checks if not c['passed']]
        report={'created_utc':datetime.now(timezone.utc).isoformat(),'status':'failed' if failed else ('partial' if self.pending else 'passed'),
                'scope':'Development tree, Ridge, SARIMA and common-comparison evidence only; no model fitting or holdout loading',
                'metric_absolute_tolerance':TOL,'checks_passed':sum(c['passed'] for c in self.checks),
                'checks_failed':len(failed),'pending':self.pending,'sections':self.sections,'source_hashes':self.sources,
                'audit_script_sha256':digest(__file__),'checks':self.checks,
                'calibration_outcomes_read':False,'test_outcomes_read':False,
                'excluded_inference':'No January generalization, statistical significance, conformal coverage or causal mechanism is established.'}
        affinity=ROOT/'evidence/resume_20261013/tree_cpu_affinity.json'
        if affinity.exists():
            report['resource_execution_note']={'tree_affinity_evidence':str(affinity.relative_to(ROOT)),
                'tree_affinity_sha256':digest(affinity),
                'interpretation':'Tree process bounded to eight logical CPUs during resume; v2 CatBoost explanation prediction explicitly uses eight threads. Recorded CPU samples are bounded observations, not proof of peak utilization.'}
        OUT.mkdir(parents=True,exist_ok=True)
        (OUT/'independent_review.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n',encoding='utf-8')
        if self.metrics:pd.DataFrame(self.metrics).to_csv(OUT/'independently_recomputed_metrics.csv',index=False)
        return report


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--require-complete',action='store_true');args=parser.parse_args()
    result=Audit().run()
    print(json.dumps({k:result[k] for k in ('status','checks_passed','checks_failed','pending','sections')},indent=2))
    if result['status']=='failed' or (args.require_complete and result['status']!='passed'):raise SystemExit(1)
