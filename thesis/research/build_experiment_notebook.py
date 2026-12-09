"""Build/execute the read-only development experiment companion with nbformat."""
from __future__ import annotations
import argparse
import base64
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import textwrap
import nbformat

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/stage2_audit'
DEST=OUT/'Development_Experiment_Companion.ipynb'


def notebook():
    cells=[]
    def md(value):cells.append(nbformat.v4.new_markdown_cell(textwrap.dedent(value).strip()))
    def code(value):cells.append(nbformat.v4.new_code_cell(textwrap.dedent(value).strip()))
    md('''
    # PVOD Station01: development experiment evidence

    **Research companion / experiment log — August–November 2018.**

    This notebook traces saved development predictions to the frozen protocol,
    checks the arithmetic independently, and displays the evidence needed for
    the researcher's own interpretation. It contains no thesis chapter prose.
    The controlling proposal and the Word working template remain separate.

    **Execution status:** the cells below require the completed comparison
    artifacts and a passing independent audit. Until executed successfully,
    this scaffold has no verified model-result claims.
    ''')
    md('''
    ## Scope and methods

    Station01 has a 20 MW capacity; local timestamps use Asia/Shanghai and the
    sampling interval is 15 minutes. The forecast horizons are 4, 12 and 96
    steps (1, 3 and 24 hours). Tree and SARIMA outer predictions cover September,
    October and November. The independent Ridge comparison covers October and
    November only: its earlier training inputs are genuine historical tree OOF
    forecasts. September has no independent stack score.

    At each fold boundary, fitting and selection labels precede the earliest
    forecast origin strictly. Model selection before December excludes the
    last horizon-length portion of November. Full-period descriptive scores
    and this purged selection score are different quantities and are labelled
    separately. Metrics use capacity-clipped point forecasts; raw predictions
    remain available for audit. MAE, RMSE and MBE use MW; nMAE divides by 20 MW.

    ### Key assumptions and limits

    - Native interval-label semantics and telemetry delay remain unverified;
      measurement availability is a conditional zero-delay simulation.
    - F1 is deterministic target-time calendar/solar geometry. F2 adds historical
      power; F3 adds historical local weather. F4 is disabled because forecast
      issue and publication timing has not been verified. These results cannot
      establish the unavailable future-NWP contribution in RQ1.
    - December calibration and January test outcomes are not loaded here.
      Development comparisons do not establish generalisation, achieved
      interval coverage, statistical significance or a causal mechanism.
    - At 24 hours, persistence and seasonal naive are identical equations.
    ''')
    md('''
    ## Setup and sources

    Run from the `thesis` folder or any descendant. To relocate the package,
    preserve its `protocol`, `research` and `evidence` subfolders, or set
    `THESIS_ROOT` below. The separate `notebook_requirements.lock.txt` describes
    this presentation runtime; it does not modify the frozen model environment.
    This notebook reads saved outputs, performs vector arithmetic and renders
    figures. It does not import training runners or fit an estimator.
    ''')
    code('''
    from pathlib import Path
    from hashlib import sha256
    import json
    import platform
    import xml.etree.ElementTree as ET
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from IPython.display import display, Markdown

    THESIS_ROOT = None  # Optional Path to a relocated thesis folder.
    candidates = [Path.cwd(), Path.cwd()/'thesis', *Path.cwd().parents]
    ROOT = Path(THESIS_ROOT).resolve() if THESIS_ROOT else next(
        p for p in candidates if (p/'protocol/protocol.json').exists()
        and (p/'evidence').is_dir())
    AUDIT = ROOT/'evidence/stage2_audit'
    COMPARISON = ROOT/'evidence/development_comparison'
    HORIZONS = (4, 12, 96)
    MODELS = ['persistence', 'seasonal_naive', 'SARIMA', 'ExtraTrees', 'LightGBM', 'CatBoost', 'Ridge']
    LABELS = {'persistence':'Persistence', 'seasonal_naive':'Seasonal naive',
              'SARIMA':'SARIMA', 'ExtraTrees':'Extra Trees', 'LightGBM':'LightGBM',
              'CatBoost':'CatBoost', 'Ridge':'Ridge stack'}
    def read_json(path): return json.loads(path.read_text(encoding='utf-8'))
    def file_hash(path): return sha256(path.read_bytes()).hexdigest()
    def metrics(y, p):
        y=np.asarray(y,float); p=np.asarray(p,float)
        assert y.shape==p.shape and y.ndim==1 and len(y)>0
        assert np.isfinite(y).all() and np.isfinite(p).all()
        error=p-y
        return {'n':len(y), 'mae_mw':float(np.abs(error).sum()/len(y)),
                'rmse_mw':float(np.sqrt((error**2).sum()/len(y))),
                'mbe_mw':float(error.sum()/len(y)),
                'nmae_percent_capacity':float(100*np.abs(error).sum()/(20*len(y)))}
    plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':11,
                         'figure.dpi':120, 'axes.spines.top':False,
                         'axes.spines.right':False, 'axes.grid':False})
    display(Markdown(f'**Located evidence:** `{ROOT}`'))
    ''')
    md('''
    ### 1. Verify completion and file identities

    A missing or failed stage stops execution. Hash checks bind the analysis to
    the saved source and output records instead of accepting similarly named
    files. The audit script and protocol paths appear in the source table.
    ''')
    code('''
    audit = read_json(AUDIT/'independent_review.json')
    assert audit['status']=='passed', f"Audit is {audit['status']}: {audit.get('pending')}"
    manifest = read_json(COMPARISON/'run_manifest.json')
    assert manifest['status']=='complete'
    stack_manifest = read_json(ROOT/'evidence/development_stacking/run_manifest.json')
    explanation_manifest = read_json(ROOT/'evidence/development_explanations_v2/run_manifest.json')
    assert stack_manifest['status']=='complete' and explanation_manifest['status']=='complete'
    explanation_artifacts = {'evidence/development_explanations_v2/'+relative:expected
        for relative,expected in explanation_manifest['artifact_hashes'].items()}
    sources = {**audit['source_hashes'], **manifest['source_hashes'], **manifest['artifacts'],
               **stack_manifest['sources'], **stack_manifest['artifacts'],
               **explanation_manifest['source_hashes'], **explanation_artifacts}
    for relative, expected_hash in sources.items():
        assert file_hash(ROOT/relative)==expected_hash, f'Changed input: {relative}'
    assert not manifest['calibration_or_test_outcomes_read']
    assert not audit['calibration_outcomes_read'] and not audit['test_outcomes_read']
    protocol = read_json(ROOT/'protocol/protocol.json')
    source_table = pd.DataFrame([
        {'Artifact':'Frozen statistical protocol', 'Path':'protocol/protocol.json',
         'SHA256':file_hash(ROOT/'protocol/protocol.json')},
        {'Artifact':'Independent arithmetic audit', 'Path':'evidence/stage2_audit/independent_review.json',
         'SHA256':file_hash(AUDIT/'independent_review.json')},
        {'Artifact':'Comparison manifest', 'Path':'evidence/development_comparison/run_manifest.json',
         'SHA256':file_hash(COMPARISON/'run_manifest.json')},
        {'Artifact':'Model environment', 'Path':'research/requirements.lock.txt',
         'SHA256':file_hash(ROOT/'research/requirements.lock.txt')},
    ])
    display(source_table)
    display(pd.DataFrame([{'Passed checks':audit['checks_passed'],
        'Failed checks':audit['checks_failed'], 'Verified source/output files':len(sources),
        'Metric tolerance':audit['metric_absolute_tolerance']}]))
    native_sarima = read_json(ROOT/'evidence/sarima/native_forecast_reproduction_20261013.json')
    assert native_sarima['status']=='passed' and len(native_sarima['checks'])==27
    display(pd.DataFrame([{'Validation scope':'Native prefix filter + get_forecast: first/middle/last per SARIMA fold',
        'Saved forecasts checked':len(native_sarima['checks']),
        'Maximum absolute difference (MW)':native_sarima['max_absolute_error_mw'],
        'Estimator refits':native_sarima['estimator_refits']}]))
    synthetic_xml=ET.parse(AUDIT/'combined_development_tests.xml').getroot()
    suites=synthetic_xml.iter('testsuite')
    synthetic_totals={key:0 for key in ('tests','failures','errors','skipped')}
    for suite in suites:
        for key in synthetic_totals: synthetic_totals[key]+=int(suite.attrib.get(key,0))
    assert synthetic_totals['failures']==0 and synthetic_totals['errors']==0
    synthetic_totals['JUnit checks including subtests']=synthetic_totals.pop('tests')
    synthetic_totals['Top-level test cases']=len(list(synthetic_xml.iter('testcase')))
    display(pd.DataFrame([{'Validation scope':'Saved combined synthetic/guard suite',**synthetic_totals}]))
    ''')
    md('''
    ### 2. Load the common comparison cohorts

    Each horizon must contain all 8,736 September–November targets, with no
    duplicate key. The 5,856 October–November targets form the independent
    seven-model comparison. Only those two months enter plots that include
    Ridge. Every model in such a plot uses the same target rows.
    ''')
    code('''
    common = {}
    cohort_rows = []
    for h in HORIZONS:
        frame = pd.read_csv(COMPARISON/f'h{h}_common_predictions.csv')
        frame.index = pd.DatetimeIndex(pd.to_datetime(frame.target_time, utc=True)).tz_convert('Asia/Shanghai')
        expected = pd.date_range('2018-09-01', '2018-12-01', freq='15min', inclusive='left', tz='Asia/Shanghai')
        assert frame.index.equals(expected) and frame.index.is_unique
        assert np.isfinite(frame[['y']+MODELS[:-1]].to_numpy()).all()
        later = frame.loc[frame.index.month>=10]
        assert len(later)==5856 and np.isfinite(later[MODELS].to_numpy()).all()
        common[h] = frame
        cohort_rows.append({'Horizon (hours)':h/4, 'Tree/SARIMA targets':len(frame),
                            'Independent stack targets':len(later),
                            'First target':str(frame.index.min()), 'Last target':str(frame.index.max())})
    display(pd.DataFrame(cohort_rows))
    ''')
    md('''
    ## Development results

    ### 3. Independent comparison on October–November targets

    The bars show the arithmetic mean of October and November MAEs, with both
    months weighted equally. They describe the full two-month development
    cohort. They are not the tail-purged pre-December selection scores, and no
    uncertainty or significance interval is inferred from the bars.
    ''')
    code('''
    monthly_records=[]
    for h,frame in common.items():
        for month,rows in frame.loc[frame.index.month>=10].groupby(frame.loc[frame.index.month>=10].index.strftime('%Y-%m')):
            for model in MODELS:
                monthly_records.append({'horizon_steps':h, 'fold':month, 'model':model, **metrics(rows.y,rows[model])})
    monthly=pd.DataFrame(monthly_records)
    means=monthly.groupby(['horizon_steps','model'],sort=False).mae_mw.mean()
    fig,axes=plt.subplots(1,3,figsize=(14,4.6),sharex=True,sharey=True,layout='constrained')
    bound=float(means.max())*1.20
    colors={model:('#285C8E' if model=='Ridge' else '#8794A2') for model in MODELS}
    for ax,h in zip(axes,HORIZONS):
        values=[means.loc[(h,m)] for m in MODELS]
        bars=ax.barh(np.arange(len(MODELS)),values,color=[colors[m] for m in MODELS])
        ax.set_yticks(np.arange(len(MODELS)),[LABELS[m] for m in MODELS])
        ax.set_xlim(0,bound); ax.set_title(f'{h/4:g}-hour horizon')
        ax.set_xlabel('Mean monthly MAE (MW)')
        ax.grid(axis='x',color='#E5E7EB'); ax.set_axisbelow(True)
        ax.bar_label(bars,fmt='%.3f',padding=4,fontsize=10)
    axes[0].invert_yaxis()
    fig.suptitle('Independent point forecasts · October–November 2018 · 5,856 shared targets / horizon')
    plt.show()
    display(monthly.pivot_table(index=['horizon_steps','model'],columns='fold',values='mae_mw').round(6))
    ''')
    md('''
    ### 4. Fixed-configuration feature ablations

    These cells compare cumulative F1, F2 and F3 using the fixed, prespecified
    model settings on identical September–November targets. They are separate
    from the nested feature-and-parameter selection used for honest forecasts.
    Lower MAE is better. A difference alone does not prove causal importance.
    ''')
    code('''
    ablation=pd.read_csv(COMPARISON/'fixed_feature_ablation_metrics.csv')
    assert len(ablation)==81
    ablation_means=ablation.groupby(['horizon_steps','family','group']).mae_mw.mean().unstack('group').reindex(columns=['F1','F2','F3'])
    values=ablation_means.to_numpy()
    fig,ax=plt.subplots(figsize=(8.8,6.2),layout='constrained')
    im=ax.imshow(values,aspect='auto',cmap='Blues',vmin=0,vmax=values.max()*1.08)
    labels=[f'{h/4:g} h · {family}' for h,family in ablation_means.index]
    ax.set_xticks(range(3),['F1: calendar + solar','F2: + past power','F3: + past weather'])
    ax.set_yticks(range(len(labels)),labels)
    for i in range(values.shape[0]):
        for j in range(3):
            ax.text(j,i,f'{values[i,j]:.3f}',ha='center',va='center',color='white' if values[i,j]>values.max()*.58 else '#20252B')
    ax.set_title('Fixed feature groups · mean of three monthly MAEs')
    fig.colorbar(im,ax=ax,label='MAE (MW)',shrink=.8)
    plt.show()
    display(ablation_means.round(6))
    ''')
    md('''
    ### 5. Operating strata and residual dependence

    Daylight comes from geometric solar elevation. Ramp classes use frozen
    earlier-training quantiles; realised ramps are evaluation strata and never
    predictors. Stratum denominators appear alongside the scores. The residual
    matrices below pool October–November paired errors; they do not average
    per-month correlations.
    ''')
    code('''
    strata=pd.read_csv(COMPARISON/'stratified_metrics.csv')
    useful=strata.loc[(strata.fold.isin(['2018-10','2018-11'])) &
                     (strata.model=='Ridge') &
                     (strata.stratum.isin(['daylight','night','ramp_low_daylight','ramp_medium_daylight','ramp_high_daylight'])),
                     ['horizon_steps','fold','stratum','n','represented_days','mae_mw','rmse_mw']]
    display(useful.round(6).reset_index(drop=True))
    components=['ExtraTrees','LightGBM','CatBoost','Ridge']
    fig,axes=plt.subplots(1,3,figsize=(13.6,4.1),layout='constrained')
    for ax,h in zip(axes,HORIZONS):
        rows=common[h].loc[common[h].index.month>=10]
        corr=rows[components].sub(rows.y,axis=0).corr()
        image=ax.imshow(corr.to_numpy(),vmin=-1,vmax=1,cmap='BrBG')
        ax.set_xticks(range(4),['ET','LGBM','Cat','Ridge'])
        ax.set_yticks(range(4),['ET','LGBM','Cat','Ridge'])
        ax.set_title(f'{h/4:g} h · paired error correlation')
        for i in range(4):
            for j in range(4):
                value=corr.iloc[i,j]
                ax.text(j,i,f'{value:.2f}',ha='center',va='center',color='white' if abs(value)>.65 else '#20252B')
    fig.colorbar(image,ax=axes,label='Pearson correlation',shrink=.8)
    plt.show()
    ''')
    md('''
    ### 6. Decisions frozen before the December boundary

    These decisions use only permitted labels before the earliest December
    origin. The strongest tree comes from the three purged monthly fold scores.
    The point recipient is compared on shared October–November rows, also with
    the November tail removed. Selection is a development decision, not an
    estimate of final test performance or interval calibration.
    ''')
    code('''
    choices=read_json(COMPARISON/'model_choices.json')
    decisions=pd.DataFrame([{
        'Horizon (hours)':r['horizon_steps']/4, 'Strongest tree':r['strongest_tree'],
        'Primary interval recipient':r['primary_interval_recipient'],
        'Selection rows':r['recipient_rows'], 'Last permitted label':r['selection_label_max_time'],
        'Exclusive cutoff':r['selection_cutoff_exclusive']} for r in choices])
    display(decisions)
    coefficient_records=read_json(ROOT/'evidence/development_stacking/coefficients.json')
    coefficient_rows=[]
    for r in coefficient_records:
        if 'removed_component' in r: continue
        coefficient_rows.append({'horizon_steps':r['horizon_steps'], 'fit':r['fold'],
            'training_rows':r['train_rows'], 'intercept_MW':r['raw_mw_intercept'],
            **dict(zip(r['columns'],r['raw_mw_coefficients']))})
    display(pd.DataFrame(coefficient_rows).round(6))
    ''')
    md('''
    ### 7. Descriptive explanations of the selected tree family

    The family is selected retrospectively from development evidence. Its
    saved prior-fitted model explains each subsequent month; group and settings
    may change across months. Interventional SHAP explains raw model output in
    MW. The exact native branch-rank adapter preserves finite numeric native
    split decisions and featurewise coalitions, with native scale and bias.
    Every explained model must match all earlier training rows, the entire
    outer month and 1,024 mixed coalitions before SHAP execution. The table sums
    feature mean absolute SHAP within each incremental group;
    an absent group is shown as missing, not zero importance. The highest-ranked
    feature is descriptive attribution, not a causal effect. The independent
    audit checks raw additivity and all stratum/rank summaries.

    The separate blocked-permutation files retain the 20 daily-map replicates,
    their complete-day cohorts and physical-lag-family sensitivities. Their
    5th/95th percentile values describe perturbation spread and are not
    confidence intervals.
    ''')
    code('''
    explanation_rows=[]
    for h in HORIZONS:
        for month in ('2018-09','2018-10','2018-11'):
            folder=ROOT/f'evidence/development_explanations_v2/h{h}_{month}'
            plan=read_json(folder/'plan.json')
            result=read_json(folder/'result.json')
            ranking=read_json(folder/'shap_rankings.json')['all_hours']
            top=max(ranking['features'],key=lambda name:ranking['features'][name]['mean_abs_shap_mw'])
            row={'Horizon (h)':h/4,'Month':month,'Tree family':plan['family'],
                 'Feature group':plan['group'],'Explained rows':result['explained_rows'],
                 'Highest mean |SHAP| feature':top,
                 'Maximum additivity error (MW)':result['additivity']['max_abs_error_mw']}
            for group,record in ranking['incremental_groups'].items():
                row[group+' sum |SHAP| (MW)']=record['sum_feature_mean_abs_shap_mw'] if record['features'] else np.nan
            explanation_rows.append(row)
    explanation_table=pd.DataFrame(explanation_rows)
    display(explanation_table[['Horizon (h)','Month','Tree family','Feature group','Explained rows','Highest mean |SHAP| feature']])
    display(explanation_table[['Horizon (h)','Month','F1 sum |SHAP| (MW)',
                              'F2_increment sum |SHAP| (MW)','F3_increment sum |SHAP| (MW)',
                              'Maximum additivity error (MW)']].round(7))
    ''')
    md('''
    ## Interpretation record and next stage

    The executed tables and figures are evidence for the researcher's own
    comparison and discussion. They should be read with the exact common-cohort
    counts and the distinction between nested OOF, fixed ablations and final
    retrospective selection. The final Ridge model uses historical OOF training
    inputs whose component settings vary by fold; the final base models use
    pooled development selection. An independent future test is still needed.

    The present evidence does not complete the calibration/test objectives.
    December residual calibration, January point/interval evaluation, daily
    paired block inference and operational claims remain separate work. The
    deferred ACI duplicate-feedback safeguard must be corrected and tested
    before any ACI run. No supervisor meeting, approval, feedback or AI-use
    declaration is created or assumed by this notebook.

    Reproducibility sources: `protocol/protocol.json`,
    `protocol/Execution_Resource_Amendment_20261012.txt`,
    `protocol/Execution_Resource_Amendment_2_20261012.txt`,
    `protocol/Execution_Resource_Amendment_3_20261013.txt`,
    `protocol/Execution_Resource_Amendment_4_20261013.txt`,
    `protocol/Execution_Resource_Amendment_5_20261013.txt`,
    `research/requirements.lock.txt`, runner source files, model manifests,
    `research/independent_review.py` and the audit report beside this notebook.
    ''')
    code('''
    from datetime import datetime, timezone
    execution_summary={'executed_utc':datetime.now(timezone.utc).isoformat(),
        'python':platform.python_version(), 'numpy':np.__version__, 'pandas':pd.__version__,
        'completed_plot_count':3, 'source_files_verified':len(sources),
        'holdout_outcomes_loaded':False, 'models_fitted_in_notebook':0}
    display(pd.DataFrame([execution_summary]))
    ''')
    result=nbformat.v4.new_notebook(cells=cells,metadata={
        'kernelspec':{'display_name':'Python 3 (notebook evidence runtime)','language':'python','name':'python3'},
        'language_info':{'name':'python','version':platform_version()},
        'artifact_scope':'Read-only development experiment companion; no assessed thesis prose; no holdout loading'})
    nbformat.validate(result)
    return result


def platform_version():
    import platform
    return platform.python_version()


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--execute',action='store_true');args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    result=notebook()
    if args.execute:
        from jupyter_client import KernelManager
        from nbclient import NotebookClient
        manager=KernelManager(kernel_name='python3')
        manager.kernel_spec.argv=[sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
        client=NotebookClient(result,km=manager,timeout=240,resources={'metadata':{'path':str(ROOT)}})
        try:
            client.execute()
        finally:
            if manager.has_kernel:
                manager.shutdown_kernel(now=True)
        audit=json.loads((OUT/'independent_review.json').read_text(encoding='utf-8'))
        choices=json.loads((ROOT/'evidence/development_comparison/model_choices.json').read_text(encoding='utf-8'))
        decisions=[]
        for choice in choices:
            recipient=choice['primary_interval_recipient']
            score=choice['recipient_selection_mean_monthly_mae'][recipient]
            decisions.append(f"- **{choice['horizon_steps']/4:g} hours:** strongest tree {choice['strongest_tree']}; "
                f"selected point recipient {recipient}, with {score:.6f} MW mean monthly MAE on the "
                f"{choice['recipient_rows']:,} permitted October-November selection targets.")
        result.cells[0].source=(
            '# PVOD Station01: development experiment evidence\n\n'
            '**Executed research companion / experiment log — August–November 2018.**\n\n'
            'All notebook code cells executed successfully using saved development artifacts. '
            f"The independent audit passed {audit['checks_passed']:,} checks with zero failures. "
            'The decisions below use the tail-purged pre-December development selection cohort; '
            'they do not represent final test results or measured interval coverage.\n\n'
            +'\n'.join(decisions)+'\n\n'
            'The following cells verify source hashes, independently calculate metrics, and display '
            'common-cohort forecasts, fixed feature ablations, operating strata, Ridge diagnostics '
            'and saved tree explanations. This technical companion contains no thesis chapter prose. '
            'The controlling proposal and Word working template remain separate.')
        from nbconvert import HTMLExporter
        html,_=HTMLExporter(template_name='lab').from_notebook_node(result)
        DEST.with_suffix('.html').write_text(html,encoding='utf-8')
    nbformat.write(result,DEST)
    freeze=subprocess.run([sys.executable,'-m','pip','freeze'],capture_output=True,text=True,check=True).stdout
    (OUT/'notebook_requirements.lock.txt').write_text(freeze,encoding='utf-8')
    if args.execute:
        figures=[]
        for cell_index,cell in enumerate(result.cells):
            for output in cell.get('outputs',[]):
                encoded=output.get('data',{}).get('image/png')
                if encoded:
                    path=OUT/f'notebook_figure_{len(figures)+1}.png'
                    path.write_bytes(base64.b64decode(encoded))
                    figures.append({'path':str(path.relative_to(ROOT)), 'cell_index':cell_index,
                                    'sha256':sha256(path.read_bytes()).hexdigest()})
        code_cells=[cell for cell in result.cells if cell.cell_type=='code']
        assert all(cell.execution_count is not None for cell in code_cells)
        assert not any(output.get('output_type')=='error' for cell in code_cells for output in cell.outputs)
        assert len(figures)==3, f'Expected three rendered figures, received {len(figures)}'
        files=[DEST, DEST.with_suffix('.html'), OUT/'notebook_requirements.lock.txt',
               Path(__file__), OUT/'independent_review.json']
        validation={'status':'executed_pending_visual_review',
            'executed_utc':datetime.now(timezone.utc).isoformat(),
            'notebook_cells':len(result.cells), 'executed_code_cells':len(code_cells),
            'error_outputs':0, 'figures':figures,
            'artifact_hashes':{str(path.relative_to(ROOT)):sha256(path.read_bytes()).hexdigest() for path in files},
            'calibration_outcomes_read':False,'january_outcomes_read':False,
            'models_fitted':0,'visual_review_evidence':'evidence/stage2_audit/notebook_visual_review_20261013.json'}
        (OUT/'notebook_execution_validation.json').write_text(json.dumps(validation,indent=2)+'\n',encoding='utf-8')
    print(json.dumps({'notebook':str(DEST),'executed':args.execute,'cells':len(result.cells)}))


if __name__=='__main__':main()
