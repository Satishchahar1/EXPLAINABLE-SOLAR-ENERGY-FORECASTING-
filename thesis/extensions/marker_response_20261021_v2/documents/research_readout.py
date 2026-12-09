"""Build deterministic research tables and figures after completed-run verification.

Run with the isolated neural Python environment. Before every required manifest
is complete, this command writes only research_status.json and prints PENDING.
It never trains models, opens the raw archive or anticipates pending results.
Generated evidence requires independent metric review; it is not assessed prose.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile


HERE=Path(__file__).resolve().parent
EXTENSION=HERE.parent
THESIS=EXTENSION.parents[1]
STAGES=('tuning','final','calibration','evaluation','evaluation_summary')
HORIZONS=(4,12,96)
SEEDS=(1229674,1229675,1229676)
FAMILIES=('LSTM','TSMixer')
BASELINES=('persistence','seasonal_naive','SARIMA','ExtraTrees','LightGBM','CatBoost','Ridge')
PRIMARY=BASELINES+FAMILIES
EXPECTED_MODELS=BASELINES+('LSTM','LSTM_seed1229675','LSTM_seed1229676',
                         'TSMixer','TSMixer_seed1229675','TSMixer_seed1229676')


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_text(path,text):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    descriptor,temp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.',suffix='.tmp')
    try:
        with os.fdopen(descriptor,'w',encoding='utf-8',newline='\n') as stream: stream.write(text)
        os.replace(temp,path)
    finally:
        if Path(temp).exists(): Path(temp).unlink()


def atomic_json(path,value):
    atomic_text(path,json.dumps(value,sort_keys=True,indent=2,allow_nan=False,default=str)+'\n')


def resolve_source(value,base=THESIS):
    path=Path(value)
    return path.resolve() if path.is_absolute() else (base/path).resolve()


def verify_hashes(hashes,base=THESIS):
    if not isinstance(hashes,dict) or not hashes: raise ValueError('Nonempty artifact hashes required')
    result={}
    for value,expected in hashes.items():
        path=resolve_source(value,base)
        if not path.is_file() or digest(path)!=expected: raise ValueError('Artifact hash mismatch: '+str(path))
        result[str(path)]=expected
    return result


def completion_gate(run,output):
    """Inspect only manifest metadata until every stage claims completion."""
    statuses={}; missing=[]
    for stage in STAGES:
        path=run/(stage+'_manifest.json')
        if not path.is_file(): statuses[stage]='missing'; missing.append(str(path)); continue
        value=read(path); statuses[stage]=value.get('status','missing_status')
        if value.get('status')!='complete': missing.append(str(path))
    if not (run/'run_manifest.json').is_file(): missing.append(str(run/'run_manifest.json'))
    if missing:
        status={'status':'PENDING_MANIFESTS','run_directory':str(run),'stage_statuses':statuses,
            'required_incomplete_or_missing':missing,'numeric_results_opened':False,
            'tables_or_plots_generated':False,'independent_acceptance':'not_evaluated'}
        atomic_json(output/'research_status.json',status)
        print(json.dumps(status,sort_keys=True)); return None
    identity=read(run/'run_manifest.json'); signature=identity['signature']; inputs={}
    if identity.get('comparison_status')!='SUPPLEMENTARY' or identity.get('unseen_test_claim_permitted') is not False:
        raise ValueError('Run must retain the supplementary comparison and no unseen-test claim')
    inputs[str((run/'run_manifest.json').resolve())]=digest(run/'run_manifest.json')
    # Verify all stages before opening any numerical prediction/metric artifact.
    for stage in STAGES:
        path=run/(stage+'_manifest.json'); value=read(path)
        if value.get('run_signature')!=signature: raise ValueError('Run signature differs: '+stage)
        inputs.update(verify_hashes(value['artifact_hashes']))
        inputs[str(path.resolve())]=digest(path)
        if 'freeze_path' in value:
            frozen=Path(value['freeze_path'])
            if digest(frozen)!=value['freeze_sha256']: raise ValueError('Later-period freeze changed')
            inputs[str(frozen.resolve())]=digest(frozen)
            inputs.update(verify_hashes(read(frozen)['artifact_hashes']))
    inputs.update(verify_hashes(identity['sources']))
    return identity,inputs


def bounded_runtime():
    cpus=min(8,max(1,math.floor(.8*(os.cpu_count() or 1))))
    for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[key]=str(cpus)
    import psutil
    process=psutil.Process()
    if hasattr(process,'cpu_affinity'):
        allowed=process.cpu_affinity(); process.cpu_affinity(allowed[:min(cpus,len(allowed))])
    if process.memory_info().rss>16*1024**3: raise MemoryError('Readout exceeds 16 GB RSS')
    return process


def bool_column(series):
    if str(series.dtype)=='bool': return series
    mapped=series.map({True:True,False:False,'True':True,'False':False})
    if mapped.isna().any(): raise ValueError('Invalid boolean observation flag')
    return mapped.astype(bool)


def flatten_metrics(records):
    rows=[]
    for value in records:
        row={k:v for k,v in value.items() if k not in ('raw_metrics','interval')}
        row.update({'raw_'+k:v for k,v in value.get('raw_metrics',{}).items() if k!='n'})
        row.update({'interval_'+k:v for k,v in value.get('interval',{}).items() if k!='n'})
        rows.append(row)
    return rows


def flatten_bootstrap(records):
    rows=[]
    for value in records:
        row={k:v for k,v in value.items() if not k.endswith('_ci95_mw')}
        for metric in ('mae','rmse'):
            low,high=value[metric+'_ci95_mw']
            row[metric+'_ci95_lower_mw']=low; row[metric+'_ci95_upper_mw']=high
            row[metric+'_ci_sign']=('favors_neural' if high<0 else 'favors_comparator' if low>0 else 'includes_zero')
        rows.append(row)
    return rows


def write_csv(path,rows,pd):
    frame=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows)
    atomic_text(path,frame.to_csv(index=False,float_format='%.17g',lineterminator='\n'))


def training_rows(run,inputs):
    rows=[]; selection_rows=[]; totals=[]
    for family in FAMILIES:
        for horizon in HORIZONS:
            path=run/f'selection_{family}_h{horizon}.json'
            if str(path.resolve()) not in inputs: raise ValueError('Selection missing from verified manifests')
            value=read(path); winner=value['winner']; config=winner['config']
            optimization_seconds=sum(f['optimization']['fit_seconds'] for c in value['candidates'] for f in c['folds'])
            refit_seconds=sum(f['refit']['fit_seconds'] for c in value['candidates'] for f in c['folds'])
            totals.append({'family':family,'horizon':horizon,'candidate_fold_evaluations':sum(len(c['folds']) for c in value['candidates']),
                'optimization_seconds':optimization_seconds,'outer_refit_seconds':refit_seconds,
                'development_total_fit_seconds':optimization_seconds+refit_seconds})
            selection_rows.append({'family':family,'horizon':horizon,'candidate_id':winner['candidate_id'],
                **config,'selected_epochs':value['final_epochs'],'selected_parameters':winner['parameters'],
                'selected_mean_monthly_mae_mw':winner['mean_mae'],'selection_cutoff_exclusive':value['selection_cutoff_exclusive'],
                'selection_score_status':'optimistically_selected_development_score'})
            for seed in SEEDS:
                path=run/'final'/f'{family}_h{horizon}_seed{seed}.json'
                if str(path.resolve()) not in inputs: raise ValueError('Final metadata not manifest-bound')
                value=read(path)
                rows.append({'family':family,'horizon':horizon,'seed':seed,'primary_seed':seed==SEEDS[0],
                    'feature_set':value['config']['feature_set'],'width':value['config']['width'],
                    'learning_rate':value['config']['lr'],'epochs':value['epochs'],'parameters':value['parameters'],
                    'train_rows':value['fit_rows'],'fit_seconds':value['fit_seconds'],'device':value['device'],
                    'fit_label_max_time':value['fit_label_max_time'],
                    'fit_label_cutoff_exclusive':value['fit_label_cutoff_exclusive'],
                    'model_sha256':value['model_sha256'],'unique_scaler_observations':value['scaler']['unique_training_observations']})
    return rows,selection_rows,totals


def cohort_rows(run,inputs,pd,np):
    rows=[]
    for period in ('calibration','evaluation'):
        for horizon in HORIZONS:
            qpath=run/period/f'h{horizon}_qc.json'; path=run/period/f'h{horizon}_predictions.csv'
            if str(qpath.resolve()) not in inputs or str(path.resolve()) not in inputs:
                raise ValueError('Predictions or cohort QC not bound to verified manifest')
            qc=read(qpath); frame=pd.read_csv(path,float_precision='round_trip')
            if qc['predictions_sha256']!=digest(path): raise ValueError('Prediction QC hash mismatch')
            if set(qc['models'])!=set(EXPECTED_MODELS): raise ValueError('Complete prespecified model set required')
            times=pd.DatetimeIndex(pd.to_datetime(frame.target_time,utc=True)).tz_convert('Asia/Shanghai')
            if not times.is_unique or not times.is_monotonic_increasing: raise ValueError('Prediction time grid is not unique/ordered')
            begin,end=('2018-12-01','2019-01-01') if period=='calibration' else ('2019-02-01','2019-06-01')
            expected=pd.date_range(begin,end,freq='15min',inclusive='left',tz='Asia/Shanghai')
            if not times.equals(expected): raise ValueError('Incomplete declared prediction grid')
            issued=bool_column(frame.issued_common); scored=bool_column(frame.score_common)
            invalid=~np.isfinite(frame.y.to_numpy())
            if np.any(scored.to_numpy()!=(issued.to_numpy()&~invalid)):
                raise ValueError('Scoring cohort differs from common issuance and valid targets')
            if int(issued.sum())!=qc['common_issued'] or int(scored.sum())!=qc['common_scored']:
                raise ValueError('Cohort counts disagree with saved QC')
            if qc['planned_rows']!=len(frame) or qc['invalid_target_rows']!=int(invalid.sum()):
                raise ValueError('QC planned/target-validity counts differ')
            if any(qc['prediction_failures_on_common'].values()): raise ValueError('Saved prediction failures are nonzero')
            for model in qc['models']:
                if not np.isfinite(frame.loc[issued,[model,model+'_raw']]).all().all():
                    raise ValueError('Missing model prediction on declared common issuance cohort')
            for label,mask in [('pooled',np.ones(len(frame),bool))]+[(month,times.strftime('%Y-%m')==month) for month in sorted(set(times.strftime('%Y-%m')))]:
                valid_mask=np.asarray(mask)
                rows.append({'period':period,'horizon':horizon,'month':label,'planned_rows':int(valid_mask.sum()),
                    'common_issued':int((valid_mask&issued).sum()),'common_scored':int((valid_mask&scored).sum()),
                    'input_exclusions':int((valid_mask&~issued).sum()),'invalid_targets':int((valid_mask&invalid).sum()),
                    'issued_invalid_targets':int((valid_mask&issued&invalid).sum()),
                    'scored_days':int(times[valid_mask&scored].normalize().nunique())})
    return rows


def original_january(inputs,preservation,pd):
    snapshot=read(preservation); inputs[str(preservation.resolve())]=digest(preservation)
    originals=verify_hashes(snapshot['artifact_hashes'],Path(snapshot.get('path_base',str(THESIS))))
    inputs.update(originals)
    folder=THESIS/'evidence/stage3_20261014/january'
    required=[folder/'point_metrics.csv',folder/'interval_metrics.csv',folder/'independent_validation.json',
              THESIS/'evidence/stage3_20261014/stage3_completion.json']
    if any(str(path.resolve()) not in originals for path in required):
        raise ValueError('Original January evidence not covered by preservation snapshot')
    return {'status':'preserved_separate_original_experiment','preservation_manifest':str(preservation),
        'original_completion_status':read(required[-1]).get('status'),
        'original_independent_validation_status':read(required[2]).get('status'),
        'comparison_with_extension':'No pooling or direct January-versus-February-May ranking; different periods and availability rules',
        'ACI_XAI':'Original experiment only; no neural ACI or explanation claim'},pd.read_csv(required[0]),pd.read_csv(required[1])


def scientific_plots(metrics,bootstraps,seeds,cohorts,output,pd,np):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'savefig.dpi':180,'figure.dpi':120,'axes.titlesize':11})
    primary=metrics[metrics.model.isin(PRIMARY)]
    colors={model:('#2563a6' if model=='LSTM' else '#d97919' if model=='TSMixer' else '#9aa2ad') for model in PRIMARY}
    generated=[]
    def save(fig,name):
        path=output/name; fig.savefig(path,bbox_inches='tight',metadata={'Software':'LJMU supplementary research evidence'})
        plt.close(fig); generated.append(path)
    fig,axes=plt.subplots(1,3,figsize=(17,5))
    for ax,h in zip(axes,HORIZONS):
        subset=primary[(primary.horizon==h)&(primary.period=='pooled')&(primary.stratum=='all_hours')].set_index('model')
        values=[subset.loc[m,'mae_mw'] for m in PRIMARY]; positions=np.arange(len(PRIMARY))
        ax.bar(positions,values,color=[colors[m] for m in PRIMARY])
        for family in FAMILIES:
            spread=next(r['mae_range_mw'] for r in seeds if r['family']==family and r['horizon']==h)
            position=PRIMARY.index(family); ax.vlines(position,*spread,color='black',linewidth=1.5)
            ax.hlines(spread,position-.13,position+.13,color='black',linewidth=1.2)
        ax.set_xticks(positions,PRIMARY,rotation=45,ha='right'); ax.set_ylabel('MAE (MW)')
        ax.set_title(f'h={h} ({h/4:g} hours); common cohort n={int(subset.iloc[0]["n"]):,}')
        ax.grid(axis='y',alpha=.2)
    fig.suptitle('Supplementary February-May 2019: pooled all-hours MAE\nNeural bars use the fixed primary seed; whiskers show all three prespecified seed values',y=1.06)
    fig.tight_layout(); save(fig,'research_pooled_mae.png')
    fig,axes=plt.subplots(2,3,figsize=(16,8),sharex=True)
    months=['2019-02','2019-03','2019-04','2019-05']
    for column,h in enumerate(HORIZONS):
        strongest=sorted({r['comparator'] for r in bootstraps if r['horizon']==h and r['comparator']!='Ridge'})
        models=['Ridge']+strongest+list(FAMILIES)
        for row,stratum in enumerate(('all_hours','daylight')):
            ax=axes[row,column]
            for model in models:
                subset=primary[(primary.horizon==h)&(primary.stratum==stratum)&primary.period.isin(months)&(primary.model==model)].set_index('period')
                ax.plot(months,[subset.loc[m,'mae_mw'] for m in months],marker='o',label=model)
            ax.set_title(f'h={h}; {stratum.replace("_"," ")}'); ax.set_ylabel('MAE (MW)'); ax.grid(alpha=.2)
            ax.tick_params(axis='x',rotation=25); ax.legend(fontsize=8)
    fig.suptitle('Monthly supplementary comparisons; primary neural seeds fixed before evaluation')
    fig.tight_layout(); save(fig,'research_monthly_mae.png')
    fig,axes=plt.subplots(1,3,figsize=(16,4.8))
    for ax,h in zip(axes,HORIZONS):
        selected=[r for r in bootstraps if r['horizon']==h and r['stratum']=='all_hours' and r['block_days']==3]
        for pos,record in enumerate(selected):
            low,high=record['mae_ci95_mw']; color='#2563a6' if record['candidate']=='LSTM' else '#d97919'
            ax.plot([low,high],[pos,pos],color=color,linewidth=2); ax.scatter(record['mae_difference_mw'],pos,color=color,s=30,zorder=3)
        ax.axvline(0,color='black',linestyle='--',linewidth=.8)
        ax.set_yticks(np.arange(len(selected)),[r['candidate']+' - '+r['comparator'] for r in selected])
        ax.set_xlabel('MAE difference (MW); neural minus comparator'); ax.set_title(f'h={h}'); ax.grid(axis='x',alpha=.2)
    fig.suptitle('Pooled all-hours paired 3-day block bootstrap: nominal 95% percentile intervals (2,000 replicates)\nUnadjusted comparisons; negative favors neural; crossing zero does not establish a direction',y=1.06)
    fig.tight_layout(); save(fig,'research_paired_ci.png')
    fig,axes=plt.subplots(2,3,figsize=(17,8))
    for column,h in enumerate(HORIZONS):
        selected=primary[(primary.horizon==h)&(primary.period=='pooled')&(primary.stratum=='all_hours')].set_index('model')
        for row,metric,ylabel in [(0,'interval_picp','Empirical coverage'),(1,'interval_mpiw_mw','Mean interval width (MW)')]:
            ax=axes[row,column]; ax.bar(np.arange(len(PRIMARY)),[selected.loc[m,metric] for m in PRIMARY],color=[colors[m] for m in PRIMARY])
            ax.set_xticks(np.arange(len(PRIMARY)),PRIMARY,rotation=45,ha='right'); ax.set_ylabel(ylabel); ax.set_title(f'h={h}')
            if row==0: ax.axhline(.9,color='black',linestyle='--',linewidth=1); ax.set_ylim(0,1)
            ax.grid(axis='y',alpha=.2)
    fig.suptitle('Fixed December conformal calibration applied to supplementary February-May 2019')
    fig.tight_layout(); save(fig,'research_coverage_width.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    for ax,h in zip(axes,HORIZONS):
        subset=primary[(primary.horizon==h)&(primary.period=='pooled')&primary.stratum.isin(['ramp_low','ramp_medium','ramp_high'])]
        for model in ('Ridge',)+FAMILIES:
            points=subset[subset.model==model].set_index('stratum')
            ax.plot(['low','medium','high'],[points.loc['ramp_'+s,'mae_mw'] for s in ('low','medium','high')],marker='o',label=model)
        ax.set_title(f'h={h}'); ax.set_xlabel('Frozen development ramp stratum'); ax.set_ylabel('MAE (MW)'); ax.legend(); ax.grid(alpha=.2)
    fig.suptitle('Supplementary pooled all-hours ramp strata; realized ramps used only for retrospective scoring')
    fig.tight_layout(); save(fig,'research_ramp_mae.png')
    fig,axes=plt.subplots(1,3,figsize=(15,4.5))
    cohort_frame=pd.DataFrame(cohorts)
    for ax,h in zip(axes,HORIZONS):
        subset=cohort_frame[(cohort_frame.period=='evaluation')&(cohort_frame.horizon==h)&(cohort_frame.month!='pooled')]
        x=np.arange(len(subset)); ax.bar(x,subset.common_scored,label='Scored common rows',color='#2563a6')
        ax.bar(x,subset.issued_invalid_targets,bottom=subset.common_scored,label='Issued with invalid target',color='#d97919')
        ax.bar(x,subset.input_exclusions,bottom=subset.common_scored+subset.issued_invalid_targets,label='Input exclusions',color='#b8bec6')
        ax.set_xticks(x,subset.month,rotation=25); ax.set_title(f'h={h}'); ax.set_ylabel('Quarter-hour target rows'); ax.legend(fontsize=8)
    fig.suptitle('Declared grid, common forecast issuance and scoring availability')
    fig.tight_layout(); save(fig,'research_cohort_counts.png')
    return generated


def build(args):
    run=Path(args.run).resolve(); output=Path(args.output).resolve()
    output.mkdir(parents=True,exist_ok=True)
    gated=completion_gate(run,output)
    if gated is None: return 2
    identity,inputs=gated; process=bounded_runtime()
    import numpy as np
    import pandas as pd
    migration_path=EXTENSION/'evidence/migration/migration_provenance.json'
    migration=read(migration_path) if migration_path.is_file() else None
    if migration is not None:
        inputs[str(migration_path.resolve())]=digest(migration_path)
    # All numerical reads below occur only after all manifests and hashes verify.
    for name in ('metrics.json','paired_bootstrap.json','seed_sensitivity.json'):
        if str((run/name).resolve()) not in inputs: raise ValueError('Unbound numerical summary: '+name)
    metrics=read(run/'metrics.json'); bootstraps=read(run/'paired_bootstrap.json'); seeds=read(run/'seed_sensitivity.json')
    expected_metric_keys={(h,period,stratum,model) for h in HORIZONS
        for period in ('pooled','2019-02','2019-03','2019-04','2019-05')
        for stratum in ('all_hours','daylight','night','ramp_low','ramp_medium','ramp_high',
                        'ramp_low_daylight','ramp_medium_daylight','ramp_high_daylight')
        for model in EXPECTED_MODELS}
    actual_metric_keys=[(r['horizon'],r['period'],r['stratum'],r['model']) for r in metrics]
    if set(actual_metric_keys)!=expected_metric_keys or len(actual_metric_keys)!=len(expected_metric_keys):
        raise ValueError('Complete unique horizon/month/stratum/model metric grid required')
    if len(bootstraps)!=72 or len({(r['horizon'],r['stratum'],r['candidate'],r['comparator'],r['block_days']) for r in bootstraps})!=72:
        raise ValueError('All 72 prespecified paired bootstrap summaries required')
    if any(r['replicates']!=2000 or r['block_days'] not in (1,3,7) for r in bootstraps):
        raise ValueError('Bootstrap settings differ from the prespecified comparison')
    if len(seeds)!=6 or {(r['horizon'],r['family']) for r in seeds}!={(h,f) for h in HORIZONS for f in FAMILIES}:
        raise ValueError('All six horizon/family seed summaries required')
    if any(r['primary_seed']!=SEEDS[0] or r['seeds']!=list(SEEDS) or len(r['metrics'])!=3 for r in seeds):
        raise ValueError('Prespecified primary and robustness seeds required')
    points=flatten_metrics(metrics); paired=flatten_bootstrap(bootstraps)
    if {r['horizon'] for r in metrics}!=set(HORIZONS): raise ValueError('All three horizons required')
    for h in HORIZONS:
        selected=[r for r in metrics if r['horizon']==h and r['period']=='pooled' and r['stratum']=='all_hours']
        if {r['model'] for r in selected}!=set(EXPECTED_MODELS): raise ValueError('Complete primary and sensitivity models required')
        if len({r['n'] for r in selected})!=1: raise ValueError('Metrics do not share a common cohort')
        if not selected or selected[0]['n']<=0: raise ValueError('Nonempty scored common cohorts required')
    cohorts=cohort_rows(run,inputs,pd,np)
    for h in HORIZONS:
        count=next(r['common_scored'] for r in cohorts if r['period']=='evaluation' and r['horizon']==h and r['month']=='pooled')
        if any(r['n']!=count for r in metrics if r['horizon']==h and r['period']=='pooled' and r['stratum']=='all_hours'):
            raise ValueError('Metric n differs from declared scored cohort')
    training,selection,timing=training_rows(run,inputs)
    if str((run/'calibration/quantiles.json').resolve()) not in inputs: raise ValueError('Unbound calibration quantiles')
    quantiles=read(run/'calibration/quantiles.json')
    if len(quantiles)!=39 or {(r['horizon'],r['model']) for r in quantiles}!={(h,m) for h in HORIZONS for m in EXPECTED_MODELS}:
        raise ValueError('All 39 shared-cohort calibration quantiles required')
    original,jan_points,jan_intervals=original_january(inputs,Path(args.preservation).resolve(),pd)
    products=[]
    tables={'research_point_metrics.csv':points,'research_paired_ci.csv':paired,'research_cohorts.csv':cohorts,
        'research_training.csv':training,'research_selected_configurations.csv':selection,'research_tuning_timing.csv':timing,
        'research_calibration.csv':quantiles,'research_original_january_points.csv':jan_points,
        'research_original_january_intervals.csv':jan_intervals}
    seed_rows=[]
    for value in seeds:
        for seed,metric in zip(value['seeds'],value['metrics'],strict=True):
            seed_rows.append({'family':value['family'],'horizon':value['horizon'],'seed':seed,
                'primary_seed':seed==value['primary_seed'],**metric,'mae_range_lower_mw':value['mae_range_mw'][0],
                'mae_range_upper_mw':value['mae_range_mw'][1]})
    tables['research_seed_sensitivity.csv']=seed_rows
    # Plot only nonempty, verified numerical summaries; pending runs never enter this branch.
    for name,rows in tables.items():
        path=output/name; write_csv(path,rows,pd); products.append(path)
    products+=scientific_plots(pd.DataFrame(points),bootstraps,seeds,cohorts,output,pd,np)
    if process.memory_info().rss>16*1024**3: raise MemoryError('Readout exceeds 16 GB RSS')
    content={'status':'GENERATED_REQUIRES_INDEPENDENT_REVIEW','run_id':identity['run_id'],'run_signature':identity['signature'],
        'run_directory':str(run),'comparison_status':'SUPPLEMENTARY','prior_February_May_exposure':'UNKNOWN',
        'unseen_test_claim_permitted':False,'independent_acceptance':'not_automatically_assigned',
        'primary_seed':SEEDS[0],'robustness_seeds':list(SEEDS[1:]),'point_metrics':metrics,'paired_bootstrap':bootstraps,
        'seed_sensitivity':seeds,'cohorts':cohorts,'selected_configurations':selection,'final_training':training,
        'development_timing':timing,'calibration':quantiles,'original_january':original,
        'execution_lineage':migration,
        'statistical_limitations':[
            'Paired intervals are individual nominal 95% intervals, unadjusted across models, horizons and strata; they do not provide family-wise error-controlled confirmatory claims.'
        ],
        'architecture_limitations':[
            'For F2 adapted TSMixer, the single-channel LayerNorm makes the feature-mixing branch input-independent at inference (a learned constant). The time-mixing and residual paths remain data-dependent. Width 32/64 changes that branch parameterization; it does not provide multichannel feature mixing. Source: src/neural_extension.py:326-331. This remains an adapted architecture, not an exact Chen et al. replication.'
        ],
        'source_hashes':dict(sorted(inputs.items())),'builder_sha256':digest(__file__),
        'resources':{'cpu_threads_ceiling':8,'cpu_fraction_ceiling':.8,'rss_ceiling_gb':16},
        'products':{str(path.resolve()):digest(path) for path in products}}
    json_path=output/'research_readout.json'; atomic_json(json_path,content); products.append(json_path)
    lines=['RESEARCH EVIDENCE READOUT - INDEPENDENT REVIEW REQUIRED',
        'Run: '+identity['run_id'],'Signature: '+identity['signature'],
        'Supplementary February-May 2019 comparison; prior exposure UNKNOWN. No unseen-test claim.',
        'Primary seed 1229674; prespecified robustness seeds 1229675 and 1229676. No test-score seed selection.',
        'All reported metrics use declared common scored cohorts. Issuance and target-validity exclusions are separate.',
        'Original January results remain a separate preserved experiment; no pooling or cross-period ranking.',
        'ACI and explanation findings belong to the original experiment only.','',
        'EXECUTION TIMING: displayed development timing is the accepted v2 search only. The additional first v1 search and its CUDA-resume repair audit are recorded separately in evidence/migration/migration_provenance.json; v1 work is never relabelled as the accepted v2 run. Historical v1 pilot timing is referenced; no new v2 pilot is claimed.','',
        'ARCHITECTURE LIMIT: F2 adapted TSMixer has one channel; its channel LayerNorm makes the feature branch an input-independent learned constant at inference. Time-mixing/residual paths remain data-dependent; width changes branch parameterization, not multichannel mixing. Source: src/neural_extension.py:326-331. Adaptation, not exact Chen replication.','',
        'POOLED PRIMARY ALL-HOURS METRICS (MW; normalized MAE in percent of 20 MW capacity)',
        'horizon,model,n,MAE,RMSE,bias,nMAE_percent,coverage,mean_interval_width']
    for row in points:
        if row['period']=='pooled' and row['stratum']=='all_hours' and row['model'] in PRIMARY:
            lines.append(','.join(str(row[key]) for key in ('horizon','model','n','mae_mw','rmse_mw','mbe_mw',
                'nmae_percent_capacity','interval_picp','interval_mpiw_mw')))
    lines+=['','PAIRED NOMINAL 95% CI SIGN: neural minus comparator; negative favors neural; crossing zero has no established direction.',
        'MULTIPLICITY LIMIT: intervals are individual and unadjusted across models, horizons and strata; they do not provide family-wise error-controlled confirmatory claims.']
    for row in paired:
        if row['block_days']==3 and row['stratum']=='all_hours':
            lines.append(f"h={row['horizon']} {row['candidate']} - {row['comparator']}: MAE={row['mae_difference_mw']:.9g}; "
                         f"CI=[{row['mae_ci95_lower_mw']:.9g}, {row['mae_ci95_upper_mw']:.9g}]; {row['mae_ci_sign']}")
    lines+=['','TABLES AND FIGURES']+[str(path.resolve()) for path in products]
    text_path=output/'research_readout.txt'; atomic_text(text_path,'\n'.join(lines)+'\n'); products.append(text_path)
    status={'status':'GENERATED_REQUIRES_INDEPENDENT_REVIEW','run_signature':identity['signature'],
        'numeric_results_opened':True,'tables_or_plots_generated':True,'independent_acceptance':'not_automatically_assigned',
        'output_hashes':{str(path.resolve()):digest(path) for path in products}}
    atomic_json(output/'research_status.json',status); print(json.dumps(status,sort_keys=True)); return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=str(EXTENSION/'evidence/neural_run_v2'))
    parser.add_argument('--output',default=str(HERE))
    parser.add_argument('--preservation',default=str(EXTENSION/'evidence/baseline_preservation.json'))
    args=parser.parse_args(argv)
    try: return build(args)
    except Exception as error:
        output=Path(args.output).resolve(); output.mkdir(parents=True,exist_ok=True)
        value={'status':'FAILED_VERIFICATION','error':str(error),'independent_acceptance':'not_assigned',
            'tables_and_plots_must_not_be_accepted':True}
        atomic_json(output/'research_status.json',value); print(json.dumps(value,sort_keys=True)); return 1


if __name__=='__main__':
    raise SystemExit(main())
