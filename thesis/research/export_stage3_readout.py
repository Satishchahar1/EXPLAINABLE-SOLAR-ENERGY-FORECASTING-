"""Post-evaluation technical tables and scientific figures; never fits a model."""
import os
for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[key]='1'
from datetime import datetime,timezone
from pathlib import Path
import json
import hashlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from research_runtime import ROOT,sha,atomic_json

BASE=ROOT/'evidence/stage3_20261014';OUT=BASE/'readout';OUT.mkdir(exist_ok=True)
J=BASE/'january';C=BASE/'calibration'
read=lambda p:json.loads(p.read_text(encoding='utf-8'))
audits={phase:read(BASE/phase/'independent_validation.json') for phase in ('calibration','january')}
assert all(a['status']=='passed' and a['checks_failed']==0 for a in audits.values())
point=pd.read_csv(J/'point_metrics.csv',float_precision='round_trip')
interval=pd.read_csv(J/'interval_metrics.csv',float_precision='round_trip')
bootstrap=pd.read_csv(J/'paired_bootstrap.csv',float_precision='round_trip')
q=read(C/'quantiles.json');updates=read(J/'aci_feedback.json')
aci=pd.read_csv(J/'h4_intervals.csv',float_precision='round_trip');aci=aci.loc[aci.method=='ACI'].copy()
aci['target_time']=pd.to_datetime(aci.target_time,utc=True).dt.tz_convert('Asia/Shanghai')
aci['origin_time']=pd.to_datetime(aci.origin_time,utc=True).dt.tz_convert('Asia/Shanghai')
models=['persistence','seasonal_naive','SARIMA','ExtraTrees','LightGBM','CatBoost','Ridge']
names={'persistence':'Persistence','seasonal_naive':'Seasonal naive','SARIMA':'SARIMA','ExtraTrees':'Extra Trees','LightGBM':'LightGBM','CatBoost':'CatBoost','Ridge':'Ridge stack'}
hlabel={4:'1 h',12:'3 h',96:'24 h'}
f3=lambda x:f'{x:.3f}'
sgn=lambda x:f'{x:+.4f}'
pct=lambda x:f'{100*x:.2f}%'
def pm(h,m,s='all_hours'):return point.loc[(point.horizon_steps==h)&(point.model==m)&(point.stratum==s)].iloc[0]
def im(h,m,method='static',s='all_hours'):return interval.loc[(interval.horizon_steps==h)&(interval.model==m)&(interval.method==method)&(interval.stratum==s)].iloc[0]
def effect(h,comparator,block=3):return bootstrap.loc[(bootstrap.horizon_steps==h)&(bootstrap.kind=='point')&(bootstrap.candidate=='Ridge')&(bootstrap.comparator==comparator)&(bootstrap.metric=='mae_mw')&(bootstrap.stratum=='all_hours')&(bootstrap.block_days==block)].iloc[0]

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#78838C','text.color':'#20303C',
    'axes.labelcolor':'#20303C','xtick.color':'#44535F','ytick.color':'#44535F','svg.fonttype':'none'})
blue='#1F5B86';amber='#B7771D';grey='#53616C'
figures=[]
def savefig(fig,name,source,caption):
    for suffix in ('png','svg'):fig.savefig(OUT/(name+'.'+suffix),dpi=220,facecolor='white',bbox_inches='tight')
    plt.close(fig)
    figures.append({'id':name,'png':str(OUT/(name+'.png')),'svg':str(OUT/(name+'.svg')),'source':source,'caption':caption})

# Common x-axis permits absolute comparison across all three forecast horizons.
fig,axes=plt.subplots(1,3,figsize=(10.6,4.15),sharex=True,sharey=True)
y=np.arange(len(models))
for ax,h in zip(axes,(4,12,96)):
    ax.scatter([pm(h,m).mae_mw for m in models],y-.1,color=blue,s=34,label='All hours',zorder=3)
    ax.scatter([pm(h,m,'daylight').mae_mw for m in models],y+.1,facecolors='white',edgecolors=amber,marker='D',s=31,label='Daylight',zorder=3)
    ax.set_title(hlabel[h]+' ahead');ax.set_xlabel('MAE (MW), lower is better');ax.set_xlim(0,7);ax.set_xticks([0,2,4,6]);ax.grid(axis='x',color='#E5E9EB',lw=.7)
axes[0].set_yticks(y,[names[m] for m in models]);axes[0].invert_yaxis()
handles,labels=axes[0].get_legend_handles_labels();fig.legend(handles,labels,loc='upper center',ncol=2,frameon=False,bbox_to_anchor=(.57,1.015))
fig.tight_layout(rect=(0,0,1,.94))
savefig(fig,'point_accuracy','january/point_metrics.csv','Station01, January 2019. All hours: n=2,976 per horizon; daylight: n=1,198. Shared MW scale. All predictions clipped to [0,20] MW. Seasonal naive and persistence coincide at 24 h.')
point.loc[point.stratum.isin(['all_hours','daylight'])].to_csv(OUT/'plot_point_accuracy.csv',index=False,float_format='%.17g')

variants=[(4,'SARIMA','static'),(4,'SARIMA','ACI'),(4,'ExtraTrees','static'),(4,'Ridge','static'),(12,'Ridge','static'),(12,'ExtraTrees','static'),(96,'ExtraTrees','static'),(96,'Ridge','static')]
labels=[hlabel[h]+' | '+names[m]+(' | ACI' if method=='ACI' else '') for h,m,method in variants]
fig,(a,b)=plt.subplots(1,2,figsize=(10.6,4.7),sharey=True,gridspec_kw={'width_ratios':[1.1,1]})
yy=np.arange(len(variants))
for stratum,shift,color,marker in [('all_hours',-.11,blue,'o'),('daylight',.11,amber,'D')]:
    records=[im(h,m,method,stratum) for h,m,method in variants]
    for ax,values in [(a,[100*r.picp for r in records]),(b,[r.mpiw_mw for r in records])]:
        ax.scatter(values,yy+shift,edgecolors=color,facecolors=color if stratum=='all_hours' else 'white',marker=marker,s=37,zorder=3,label='All hours' if stratum=='all_hours' else 'Daylight')
a.axvline(90,color=grey,ls='--',lw=1,label='Nominal 90%');a.set_xlim(0,101);a.set_xticks([0,25,50,75,90,100]);a.set_xlabel('Empirical coverage (%)');a.set_title('Coverage')
b.set_xlim(0,12);b.set_xticks([0,3,6,9,12]);b.set_xlabel('Mean interval width (MW)');b.set_title('Width')
a.set_yticks(yy,labels);a.invert_yaxis()
for ax in (a,b):ax.grid(axis='x',color='#E5E9EB',lw=.7)
handles,legend=a.get_legend_handles_labels();fig.legend(handles,legend,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.61,1.01))
fig.tight_layout(rect=(0,0,1,.94))
savefig(fig,'interval_performance','january/interval_metrics.csv','Static December-calibrated intervals and the prespecified 1 h ACI variant. Nominal coverage is 90%; subgroup coverage is empirical. Daylight n=1,198 and all-hours n=2,976 per variant. Width comparisons must be read alongside coverage.')
interval.loc[interval.stratum.isin(['all_hours','daylight'])].to_csv(OUT/'plot_interval_performance.csv',index=False,float_format='%.17g')

daily=[]
for day,part in aci.groupby(aci.target_time.dt.normalize()):
    covered=(part.y>=part.lower)&(part.y<=part.upper)
    daily.append({'date':day,'all_hours_picp':float(covered.mean()),'daylight_picp':float(covered.loc[part.daylight].mean()),'all_hours_n':len(part),'daylight_n':int(part.daylight.sum())})
daily=pd.DataFrame(daily);daily.to_csv(OUT/'aci_daily_coverage.csv',index=False,float_format='%.17g')
fig,(a,b)=plt.subplots(2,1,figsize=(10.6,5.65),sharex=True)
# Target time aligns the issued alpha with the forecast being evaluated, not its feedback time.
a.plot(aci.target_time,aci.alpha_issued,color=blue,lw=1.05)
a.axhline(.1,color=grey,ls='--',lw=.8);a.set_ylabel('Alpha at issuance');a.set_ylim(0,.26);a.set_title('1 h ACI: alpha used for each January target')
b.plot(daily.date,100*daily.all_hours_picp,color=blue,marker='o',ms=3,lw=1,label='All hours')
b.plot(daily.date,100*daily.daylight_picp,color=amber,marker='D',ms=3,mfc='white',lw=1,label='Daylight')
b.axhline(90,color=grey,ls='--',lw=.8);b.set_ylim(0,101);b.set_ylabel('Daily coverage (%)');b.set_xlabel('January 2019 target date (Asia/Shanghai)');b.legend(loc='lower left',ncol=2,frameon=False)
ticks=pd.to_datetime(['2019-01-01','2019-01-08','2019-01-15','2019-01-22','2019-01-31']).tz_localize('Asia/Shanghai')
b.set_xticks(ticks);b.xaxis.set_major_formatter(mdates.DateFormatter('%d %b',tz=aci.target_time.dt.tz));b.set_xlim(ticks[0],pd.Timestamp('2019-01-31 23:45',tz='Asia/Shanghai'))
for ax in (a,b):ax.grid(axis='y',color='#E5E9EB',lw=.7)
fig.tight_layout()
savefig(fig,'aci_sequence','january/h4_intervals.csv and january/aci_feedback.json','Fixed December score pool, alpha starts at 0.10, gamma=0.005, feedback becomes available four 15-minute steps after issuance. No daily reset. The upper plot is aligned by target time; alpha was fixed one hour before each target. Daily coverage is descriptive and differs from pooled monthly coverage.')

tables=[]
def table(key,title,headers,rows,source):tables.append({'id':key,'title':title,'headers':headers,'rows':rows,'source':source})
table('calibration','Frozen December calibration',['Horizon','Recipient','Role','Scores','Days','Rank','Radius (MW)'],[[hlabel[x['horizon_steps']],names[x['model']],x['role'],str(x['n']),str(x['days']),str(x['rank']),f3(x['q_mw'])] for x in q],'calibration/quantiles.json')
table('point','January all-hours MAE (MW)',['Model','1 h','3 h','24 h'],[[names[m]]+[f3(pm(h,m).mae_mw) for h in (4,12,96)] for m in models],'january/point_metrics.csv')
table('interval','Coverage and mean width',['Horizon / recipient','Method','PICP all','PICP day','Width all','Width day'],[[hlabel[h]+' / '+names[m],method,pct(im(h,m,method).picp),pct(im(h,m,method,'daylight').picp),f3(im(h,m,method).mpiw_mw),f3(im(h,m,method,'daylight').mpiw_mw)] for h,m,method in variants],'january/interval_metrics.csv')
rows=[]
for h in (4,12,96):
    for m in models[:-1]:
        r=effect(h,m);rows.append([hlabel[h],names[m],sgn(r.observed_effect),sgn(r.ci_lower),sgn(r.ci_upper)])
table('bootstrap','Ridge minus comparator: all-hours MAE, primary 3-day blocks',['Horizon','Comparator','Difference','95% lower','95% upper'],rows,'january/paired_bootstrap.csv')
rows=[]
for h in (4,12,96):
    for block in (1,3,7):
        r=effect(h,'ExtraTrees',block);rows.append([hlabel[h],str(block),sgn(r.observed_effect),sgn(r.ci_lower),sgn(r.ci_upper)])
table('sensitivity','Ridge minus Extra Trees: block-length sensitivity',['Horizon','Block days','Difference','95% lower','95% upper'],rows,'january/paired_bootstrap.csv')
rows=[]
for s,label in [('all_hours','All hours'),('daylight','Daylight')]:
    for metric,mname,formatter in [('picp','Coverage',pct),('mpiw_mw','Width (MW)',f3),('interval_score_mw','Interval score (MW)',f3)]:
        static=im(4,'SARIMA','static',s)[metric];adaptive=im(4,'SARIMA','ACI',s)[metric]
        rows.append([label,mname,formatter(static),formatter(adaptive)])
table('aci','1 h SARIMA: static and ACI',['Cohort','Metric','Static','ACI'],rows,'january/interval_metrics.csv')

findings=[
 'Ridge does not show a consistent point-forecast gain. Against Extra Trees, its all-hours MAE is higher by '+f3(effect(4,'ExtraTrees').observed_effect)+' MW at 1 h and '+f3(effect(12,'ExtraTrees').observed_effect)+' MW at 3 h; the primary paired intervals lie above zero. At 24 h the difference is '+sgn(effect(96,'ExtraTrees').observed_effect)+' MW and its interval includes zero.',
 'The lowest observed January all-hours MAE is SARIMA at 1 h ('+f3(pm(4,'SARIMA').mae_mw)+' MW), Extra Trees at 3 h ('+f3(pm(12,'ExtraTrees').mae_mw)+' MW), and SARIMA at 24 h ('+f3(pm(96,'SARIMA').mae_mw)+' MW). These are descriptive test rankings; frozen interval recipients remain SARIMA, Ridge and Extra Trees respectively.',
 'The primary static intervals cover '+pct(im(4,'SARIMA').picp)+', '+pct(im(12,'Ridge').picp)+' and '+pct(im(96,'ExtraTrees').picp)+' of all-hours targets, but daylight coverage is '+pct(im(4,'SARIMA','static','daylight').picp)+', '+pct(im(12,'Ridge','static','daylight').picp)+' and '+pct(im(96,'ExtraTrees','static','daylight').picp)+'. Night targets therefore materially affect pooled coverage.',
 'At 1 h, ACI narrows mean width from '+f3(im(4,'SARIMA').mpiw_mw)+' to '+f3(im(4,'SARIMA','ACI').mpiw_mw)+' MW. Coverage falls to '+pct(im(4,'SARIMA','ACI').picp)+' overall and '+pct(im(4,'SARIMA','ACI','daylight').picp)+' in daylight, while interval score increases. Narrower intervals alone do not establish an improvement.'
]
limits=[
 'One station and one January test month; results do not establish transfer to other sites, seasons or operating conditions.',
 'Observation availability is a conditional zero-delay simulation. Source interval-label and physical telemetry-release timing remain unverified.',
 'F4 future NWP is excluded because issue/availability timestamps cannot be verified. Its contribution is not estimable here.',
 'Nonwrapping moving-day bootstrap intervals are conditional on the fixed fitted models and the observed month. They omit training/selection uncertainty, under-sample boundary days, and are descriptive across multiple comparisons without familywise adjustment.',
 'The ACI implementation is the declared delayed, projected, fixed-pool variant. Empirical aggregate coverage does not establish conditional coverage or an unconditional guarantee.',
 'The frozen pandas rolling arithmetic is preserved. Tiny rolling-variance and last-bit mean differences can alter tree paths; independent arithmetic checks and exact native-input reproduction are recorded.',
 'This package is technical research evidence. It does not complete the assessed thesis, full-text literature claim checks, final institutional requirements, supervisor acknowledgement or learner declaration.'
]
qc=read(J/'prediction_qc.json')
sources=[C/'quantiles.json',C/'independent_validation.json',J/'independent_validation.json',J/'point_metrics.csv',J/'interval_metrics.csv',J/'paired_bootstrap.csv',J/'h4_intervals.csv',J/'aci_feedback.json',J/'intake_qc.json',J/'prediction_qc.json',J/'manifest.json',BASE/'precalibration_freeze.json',BASE/'january_freeze.json',BASE/'preflight/test_summary.json']
payload={'title':'Locked January Evaluation','subtitle':'Station01 PV forecasting | Technical evidence companion | 14 October 2026',
 'created_utc':datetime.now(timezone.utc).isoformat(),'tables':tables,'figures':figures,'findings':findings,'limitations':limits,
 'counts':{'preflight_tests':49,'calibration_checks':audits['calibration']['checks_passed'],'january_checks':audits['january']['checks_passed'],
 'point_metric_rows':len(point),'interval_metric_rows':len(interval),'bootstrap_rows':len(bootstrap),'replicates':2000,
 'common_rows_per_horizon':2976,'daylight_rows_per_horizon':1198,'night_rows_per_horizon':1778,'aci_feedback_records':len(updates),
 'aci_projection_hits':sum(x['projection_hit'] for x in updates),'aci_missing_feedback':sum(x['status']=='missing_no_update' for x in updates),
 'peak_inference_rss_mb':max(x['peak_rss_mb'] for x in qc),'model_fits':0,'evaluation_attempts':1},
 'aci_alpha':{'min':float(aci.alpha_issued.min()),'max':float(aci.alpha_issued.max()),'after_last_feedback':updates[-1]['alpha_after']},
 'source_hashes':{str(p.relative_to(ROOT)):sha(p) for p in sources},'export_script_sha256':sha(Path(__file__))}
atomic_json(OUT/'technical_readout.json',payload)
text=['LOCKED JANUARY EVALUATION - TECHNICAL EVIDENCE','14 October 2026. Not assessed thesis prose.','',
 'COMPLETED: December calibration, one frozen January evaluation and independent checks.',
 '49 preflight tests; 386 December checks; 42,452 January checks; zero failures.',
 'No estimator fits or parameter reselection. All 2,976 targets retained per horizon.',
 'Three horizons x seven point models; 189 point-metric records; 72 interval records;',
 '2,592 paired-bootstrap summaries, each retaining 2,000 effect replicates.','', 'FINDINGS']
text+=['- '+s for s in findings]
for t in tables:
    text+=['',t['title'],' | '.join(t['headers'])]+[' | '.join(row) for row in t['rows']]+['Source: '+t['source']]
text+=['','VERIFICATION SCOPE',
 'All saved source values, point/interval rows, metric tables, ACI events, seeded day indices and CI arithmetic were checked.',
 'Native SARIMA first/middle/last predictions were reproduced for each horizon in December and January (18 prefix checks).',
 'Bootstrap effect values were independently reconstructed from explicit row arrays for draws 0, 999 and 1999 in every comparison/stratum/block/metric; the other draws were not separately rebuilt row-by-row.',
 '', 'LIMITATIONS']+['- '+s for s in limits]
text+=['','NEXT CHECKPOINT','Read CONTINUATION_20261014.txt. Preserve the frozen January results; do not re-run model selection against them.',
 'Next work: full-text literature and claim verification, map verified results to RQ1-RQ4/O1-O5, resolve remaining submission requirements, then support learner-authored assessed writing. Supervisor calls remain with the user.']
(ROOT/'Stage3_Technical_Readout_20261014.txt').write_text('\n'.join(text)+'\n',encoding='utf-8')
print(json.dumps({'status':'technical_readout_exported','figures':len(figures),'tables':len(tables),'source_hashes':len(sources)}))
