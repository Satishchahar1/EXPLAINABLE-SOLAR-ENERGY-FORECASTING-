"""Create a compact technical handoff from verified development output files."""
from research_runtime import ROOT, atomic_json, sha
import json
from pathlib import Path
import pandas as pd

def main():
    folder=ROOT/'evidence/development_comparison'
    manifest=json.loads((folder/'run_manifest.json').read_text())
    assert manifest['status']=='complete'
    for relative,digest in manifest['artifacts'].items():assert sha(ROOT/relative)==digest,relative
    choices=json.loads((folder/'model_choices.json').read_text())
    metrics=pd.read_csv(folder/'stratified_metrics.csv')
    same=metrics.loc[(metrics.stratum=='all_hours')&metrics.fold.isin(['2018-10','2018-11'])]
    table=same.groupby(['horizon_steps','model'],as_index=False).agg(mean_monthly_mae_mw=('mae_mw','mean'),
                       common_rows=('n','sum'),mean_monthly_rmse_mw=('rmse_mw','mean'))
    # The RMSE column is explicitly the mean of monthly RMSEs, never an overall RMSE.
    table.to_csv(folder/'october_november_point_comparison.csv',index=False)
    ab=pd.read_csv(folder/'fixed_feature_ablation_metrics.csv')
    ab_summary=ab.groupby(['horizon_steps','family','group'],as_index=False).mae_mw.mean()
    ab_summary.to_csv(folder/'fixed_feature_ablation_summary.csv',index=False)
    explanation_folder=ROOT/'evidence/development_explanations_v2'
    explanation_manifest=json.loads((explanation_folder/'run_manifest.json').read_text())
    explanation_validation=json.loads((explanation_folder/'actual_execution_validation.json').read_text())
    assert explanation_manifest['status']=='complete'
    assert explanation_validation['status']=='passed' and explanation_validation['completed_partitions']==9
    for relative,digest in explanation_manifest['artifact_hashes'].items():
        assert sha(explanation_folder/relative)==digest,relative
    attribution_rows=[];permutation_rows=[];attribution_notes=[]
    for h in (4,12,96):
        for month in ('2018-09','2018-10','2018-11'):
            partition=explanation_folder/f'h{h}_{month}'
            ranking=json.loads((partition/'shap_rankings.json').read_text())['all_hours']
            shap_order=sorted(ranking['features'].items(),key=lambda item:(-item[1]['mean_abs_shap_mw'],item[0]))
            for name,value in shap_order:
                attribution_rows.append(dict(horizon_steps=h,fold=month,stratum='all_hours',feature=name,
                    rows=ranking['rows'],represented_days=ranking['represented_days'],
                    ranking_status=ranking['ranking_status'],**value))
            permutation=json.loads((partition/'blocked_permutation.json').read_text())
            primary=[record for record in permutation if record['scope']=='primary' and record['stratum']=='all_hours'
                     and record['mean_delta_mae_mw'] is not None]
            primary.sort(key=lambda record:(-record['mean_delta_mae_mw'],record['name']))
            for record in permutation:
                if record['stratum']=='all_hours':
                    permutation_rows.append(dict(horizon_steps=h,fold=month,**{k:v for k,v in record.items()
                        if k not in ('delta_mae_replicates_mw','columns')}))
            shap_top='; '.join(f'{name} ({value["mean_abs_shap_mw"]:.6f} MW)' for name,value in shap_order[:3])
            perm_top='; '.join(f'{value["name"]} ({value["mean_delta_mae_mw"]:+.6f} MW)' for value in primary[:3])
            attribution_notes.extend([f'  {h//4}h / {month}: SHAP top three: {shap_top}',
                                      f'    Daily-block permutation top three: {perm_top}'])
    attribution_path=ROOT/'evidence/development_readout/all_hours_shap_rankings.csv'
    permutation_path=ROOT/'evidence/development_readout/all_hours_permutation_summary.csv'
    attribution_path.parent.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(attribution_rows).to_csv(attribution_path,index=False)
    pd.DataFrame(permutation_rows).to_csv(permutation_path,index=False)
    lines=['DEVELOPMENT EXPERIMENT EVIDENCE — TECHNICAL WORKING NOTES',
           'This is a research handoff, not assessed thesis prose or final-test findings.','',
           'Source and scope',
           'The unchanged supplied proposal controls Station01 PVOD v1.0 Version 4,',
           '20 MW, 15-minute resolution, three direct horizons and August-January dates.',
           'This stage opened only the pinned August-November development file.',
           'December calibration and January final outcomes remain unread.','',
           'Completed point-development outputs',
           '- Causal calendar/solar F1 (7 predictors), F2 with power history (21),',
           '  and F3 with historical local weather (63). No F4/NWP predictors.',
           '- September, October and November contain 2,880, 2,976 and 2,880',
           '  common target rows at each horizon. Initial history exclusions are',
           '  100, 108 and 192 rows for 1, 3 and 24 hours respectively.',
           '- Fixed-configuration feature ablations remain distinct from tuned OOF.',
           '- Each honest tree OOF month uses earlier nested feature selection and',
           '  sixteen parameter candidates. Final refits use separate monthly searches.',
           '- SARIMA preserves the eight prescribed orders and causal filtering.',
           '- Ridge uses only prior chronological tree OOF columns, training-only',
           '  standardisation and fixed alpha=1. Independent checks are October-November.',
           '- Full, raw-MW and standardised Ridge coefficients, residual correlations',
           '  and retrained leave-one-component-out comparisons are saved.','',
           'Common October-November comparison',
           'Numbers below are arithmetic means of the TWO monthly all-hours MAEs in MW.',
           'Each model has 5,856 common target rows per horizon. These are development',
           'results conditional on the fitted selection procedures, not January results.','']
    for h,label in ((4,'1 hour'),(12,'3 hours'),(96,'24 hours')):
        rows=table.loc[table.horizon_steps==h].sort_values('mean_monthly_mae_mw')
        lines.append(label)
        for _,r in rows.iterrows():lines.append(f"  {r['model']:<17} MAE {r.mean_monthly_mae_mw:.6f} MW")
        lines.append('')
    lines+=['Pre-December decisions','Family and interval-recipient selection excludes the late-November labels',
            'unavailable at the first December origin. These purged selection scores',
            'can differ from the full-month descriptive comparison above.','']
    for c in choices:
        lines.append(f"  {c['horizon_steps']//4}h: strongest tree = {c['strongest_tree']}; primary interval recipient = {c['primary_interval_recipient']}.")
    lines+=['','Development attribution evidence',
            'Each line describes one strongest-tree monthly model. SHAP values are mean',
            'absolute raw-output contributions in MW over the fixed uniform monthly sample.',
            'Permutation values are mean changes in clipped-prediction MAE over 20 whole',
            'local-day shuffles on the full monthly cohort. Positive means worse predictions',
            'after shuffling. These are different descriptive measures and are not causal',
            'effects, uncertainty intervals or an explanation of the complete Ridge pipeline.',
            'Calendar features constant at the same time across days can be unchanged by a',
            'whole-day shuffle, so a zero delta does not prove a feature is irrelevant.',
            'Monthly rankings are reported separately; feature sets can differ across folds.','']
    lines+=attribution_notes
    lines+=['','Interpretation limits',
            '- Completed-observation timestamps and zero delivery latency are simulation',
            '  assumptions; actual interval start/end semantics and delivery remain unverified.',
            '- F4 is excluded because per-row forecast issue/availability time is unproved.',
            '  Its contribution cannot be estimated from verified forecast-time information.',
            '- At 24 hours persistence and seasonal naive are the same forecast.',
            '- Final component settings differ from some earlier OOF settings. The stack',
            '  uses honest OOF, but this refit distribution change needs the untouched test.',
            '- Strongest-tree attribution is predictive reliance, not causal evidence.',
            '- No calibrated interval coverage, January improvement, seasonal/site',
            '  generalisation, supervisor approval or completed-thesis claim is made.','',
            'Evidence navigation',
            'features/feature_manifest.json and cohort_report.json: feature provenance.',
            'development_models/: candidate pools, separate selections, OOF and fitted models.',
            'sarima/: convergence, eight-order searches, causal predictions and final fits.',
            'development_stacking/: coefficients, residual diagnostics and meta predictions.',
            'development_comparison/: matched metrics, strata, choices and ramp thresholds.',
            'development_explanations_v2/: reviewed native-adapter attribution and permutation evidence.',
            'development_explanations/: preserved original smoke diagnostics and prototype evidence.',
            'stage2_audit/: independent numerical checks and experiment notebook.','',
            'Compute note',
            'The two dated compute-only amendments allowed up to sixteen single-thread',
            'SARIMA workers alongside one eight-worker tree/explanation job, with a',
            '24 GB aggregate soft-memory guard and at most 24 numerical workers on 32 CPUs.',
            'After tree completion, the third amendment permitted a separate h12 pool:',
            'up to 24 single-thread SARIMA workers confined to CPUs 0-23, with the',
            'explanation process confined to CPU 24. The combined CPU union is 25/32',
            '(78.125%) and the 24 GB memory guard remains. Existing fits and caches',
            'were reused under exact signature checks; duplicate in-flight work was',
            'checked for fit equivalence and did not add search candidates.',
            'After the h96 pool exited, the fourth amendment reassigned its worker',
            'capacity to eight independent monthly/horizon explanation jobs, each',
            'limited to one CPU. The original completed partition was preserved.',
            'Separate staging, reviewed resource leases and validated publication',
            'allowed unchanged explanation calculations to run concurrently. SARIMA',
            'kept its required CPU mask; jobs were configured and monitored within',
            'the same 25-CPU union and 24 GB aggregate memory guard. These sampled',
            'records do not establish a continuous historical memory peak.',
            'Operational source/review hashes and',
            'per-partition execution contexts are retained with the evidence.',
            'The fifth amendment also permitted a reviewed helper for selected final',
            'SARIMA fits. The unchanged primary runner completed these fits before',
            'that helper was needed, so the helper was not activated or used as',
            'research evidence. The amendment governed the reviewed explanation',
            'resume and resource guard while preserving the same resource ceiling.',
            'The statistical protocol, source proposal and candidate budgets were unchanged.',
            'The old 46-second pilot included lock waiting; consult the timing clarification',
            'and active fit records for separate fitting and elapsed durations.']
    path=ROOT/'Development_Stage_Readout_20261013.txt'
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    outputs=[path,folder/'october_november_point_comparison.csv',folder/'fixed_feature_ablation_summary.csv',
             attribution_path,permutation_path]
    atomic_json(ROOT/'evidence/development_readout/manifest.json',{
        'status':'complete','script_sha256':sha(__file__),
        'comparison_manifest_sha256':sha(folder/'run_manifest.json'),
        'explanation_manifest_sha256':sha(explanation_folder/'run_manifest.json'),
        'explanation_validation_sha256':sha(explanation_folder/'actual_execution_validation.json'),
        'artifacts':{str(p.relative_to(ROOT)):sha(p) for p in outputs},
        'scope':'Development technical evidence only; no January results or assessed thesis prose.'})
    print(path)

if __name__=='__main__':main()
