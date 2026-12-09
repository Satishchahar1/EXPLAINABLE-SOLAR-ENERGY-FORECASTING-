"""Close development with a source-faithful backend PDF presentation review.

Version 3 preserves both earlier integrators and all partial viewer/HTML receipts.
All original scientific/provenance checks remain mandatory.
"""
from __future__ import annotations
from research_runtime import ROOT, atomic_json, sha
import json
from datetime import datetime,timezone
from pathlib import Path
from shutil import copy2
import argparse
from validate_backend_pdf_review import validate_backend_pdf_review

def read(path):return json.loads(Path(path).read_text(encoding='utf-8-sig'))

def main(check_only=False):
    checkpoint_name='development_stage_validation.json'
    assert sha(ROOT/'research/integrate_development_stage.py') == '6dcbff4704b0e6373b4ab4538b06a2a51152020a6f06dbb464165fd36446f055'
    if check_only:
        saved=read(ROOT/'evidence'/checkpoint_name)
        assert saved['development_computation_complete'] is True
        assert saved['development_stage_complete'] is True
        assert saved['integration_script_sha256']==sha(__file__)
    original=ROOT.parent/'LJMU_Research_Proposal.docx'
    assert sha(original)=='d747bdf1a8f1ac1225ef810bb323dd4e842f184eae8e6d8cc1828a029c042d68'
    assert sha(ROOT/'LJMU_Thesis_Working_Template.docx')=='e91e517986676b011a615b0d7e48ab8d2b7458a72f602b29eed4726ea8f82c7d'
    assert sha(ROOT/'protocol/protocol.json')=='c34b928d40a43e329d5b1d46d09a70de18ad28e2e26d564dca7f2a46b5fcf831'
    tree=read(ROOT/'evidence/development_models/run_manifest.json')
    stack=read(ROOT/'evidence/development_stacking/run_manifest.json')
    comparison=read(ROOT/'evidence/development_comparison/run_manifest.json')
    assert tree['status']==stack['status']==comparison['status']=='complete'
    audit=read(ROOT/'evidence/stage2_audit/independent_review.json')
    explanation=read(ROOT/'evidence/development_explanations_v2/actual_execution_validation.json')
    assert audit['status']=='passed' and audit['checks_failed']==0 and not audit['pending']
    assert audit['audit_script_sha256']==sha(ROOT/'research/independent_review.py')
    for relative,expected in audit['source_hashes'].items():assert sha(ROOT/relative)==expected,relative
    assert explanation['status']=='passed' and explanation['completed_partitions']==9
    explanation_dir=ROOT/'evidence/development_explanations_v2'
    explanation_manifest=read(explanation_dir/'run_manifest.json')
    assert explanation_manifest['status']=='complete'
    for relative,expected in explanation_manifest['source_hashes'].items():assert sha(ROOT/relative)==expected,relative
    for relative,expected in explanation_manifest['artifact_hashes'].items():assert sha(explanation_dir/relative)==expected,relative
    adapter_review_path=ROOT/explanation_manifest['adapter_review_path']
    assert sha(adapter_review_path)==explanation_manifest['adapter_review_sha256']
    adapter_review=read(adapter_review_path)
    assert adapter_review['status']=='passed'
    assert adapter_review['adapter_sha256']==sha(ROOT/'research/native_tree_shap.py')
    assert adapter_review['runner_sha256']==sha(ROOT/'research/explanation_runner.py')
    parallel_review_path=ROOT/'evidence/development_explanation_parallel_20261013/launcher_independent_review_20261013.json'
    parallel_review=read(parallel_review_path)
    assert parallel_review['status']=='passed'
    assert parallel_review['launcher_sha256']==sha(ROOT/'research/parallel_explanation_runner.py')
    assert parallel_review['monitor_sha256']==sha(ROOT/'research/monitor_development_resources_v4.ps1')
    parallel_gate_path=ROOT/'evidence/resume_20261013/explanation_parallel_launch_gate_v3.json'
    parallel_gate=read(parallel_gate_path)
    assert parallel_gate['launcher_review_sha256']==sha(parallel_review_path)
    assert parallel_gate['resource_amendment_sha256']==sha(ROOT/'protocol/Execution_Resource_Amendment_5_20261013.txt')
    parallel_completed=[]
    for candidate in (ROOT/'evidence/development_explanation_parallel_20261013').glob('run_*/dispatch_completed.json'):
        record=read(candidate)
        if record.get('resource_gate_sha256')==sha(parallel_gate_path):
            assert record['status']=='passed' and record['completed_partitions']==9
            assert record['launcher_sha256']==parallel_review['launcher_sha256']
            parallel_completed.append(candidate)
    assert parallel_completed, 'No completed source-bound explanation dispatch'
    explanation_completion_path=ROOT/'evidence/development_explanation_parallel_20261013/M08_completion_receipt_20261013.json'
    explanation_completion=read(explanation_completion_path)
    assert explanation_completion['status']=='passed' and explanation_completion['partitions']==9
    assert not explanation_completion['matching_live_explanation_processes']
    for key in ('stable_artifacts','frozen_scientific_source_checks','final_log_hashes'):
        for relative,expected in explanation_completion[key].items():assert sha(ROOT/relative)==expected,relative
    # A completed numerical run is not a rendered, reviewed evidence companion.
    notebook_execution_path=ROOT/'evidence/stage2_audit/notebook_execution_validation.json'
    notebook_visual_path=ROOT/'evidence/stage2_audit/notebook_visual_review_20261013.json'
    notebook=read(notebook_execution_path);visual=read(notebook_visual_path)
    structure_path=ROOT/visual['structure_validation_path']
    assert sha(structure_path)==visual['structure_validation_sha256']
    assert sha(ROOT/visual['structure_validator_path'])==visual['structure_validator_sha256']
    structure=read(structure_path)
    assert structure['status']=='passed_structural_content_checks_only' and structure['checks_passed']==26
    assert structure['artifact_hashes']==visual['reviewed_artifact_hashes']
    assert notebook['status']=='executed_pending_visual_review' and notebook['notebook_cells']==20
    assert notebook['executed_code_cells']>0 and notebook['error_outputs']==0 and notebook['models_fitted']==0
    assert len(notebook['figures'])==3
    # Preserve the original partial HTML result. The new PDF is a separate,
    # source-faithful presentation requiring actual visual evidence.
    assert visual['status']=='partial_html_layout_unverified'
    assert visual['figure_visual_review_passed'] is True
    assert visual['html_structure_verified'] is True
    assert visual['html_visual_review_passed'] is False
    presentation_review_path=ROOT/'evidence/development_review_closure_20261014/backend_pdf/visual_review.json'
    presentation=read(presentation_review_path)
    presentation_coverage=validate_backend_pdf_review(presentation,structure)
    acceptance_path=ROOT/'protocol/Backend_Presentation_Acceptance_20261014.txt'
    assert presentation['acceptance_clarification_sha256']==sha(acceptance_path)
    assert presentation['validator_sha256']==sha(ROOT/'research/validate_backend_pdf_review.py')
    for relative,expected in notebook['artifact_hashes'].items():assert sha(ROOT/relative)==expected,relative
    for relative,expected in visual['reviewed_artifact_hashes'].items():assert sha(ROOT/relative)==expected,relative
    assert visual['reviewed_artifact_hashes'][str(notebook_execution_path.relative_to(ROOT))]==sha(notebook_execution_path)
    for name in ('Development_Experiment_Companion.ipynb','Development_Experiment_Companion.html'):
        path=ROOT/'evidence/stage2_audit'/name
        relative=str(path.relative_to(ROOT))
        assert notebook['artifact_hashes'][relative]==visual['reviewed_artifact_hashes'][relative]==sha(path)
    assert len({figure['path'] for figure in notebook['figures']})==3
    for figure in notebook['figures']:
        assert visual['reviewed_artifact_hashes'][figure['path']]==figure['sha256']==sha(ROOT/figure['path'])
    readout=read(ROOT/'evidence/development_readout/manifest.json')
    assert readout['status']=='complete' and readout['script_sha256']==sha(ROOT/'research/make_development_readout.py')
    assert readout['comparison_manifest_sha256']==sha(ROOT/'evidence/development_comparison/run_manifest.json')
    assert readout['explanation_manifest_sha256']==sha(explanation_dir/'run_manifest.json')
    assert readout['explanation_validation_sha256']==sha(explanation_dir/'actual_execution_validation.json')
    for relative,expected in readout['artifacts'].items():assert sha(ROOT/relative)==expected,relative
    sarima=read(ROOT/'evidence/sarima/honest_completed.json')
    assert sarima['complete'] and sarima['fold_count']==9
    assert sha(ROOT/'evidence/sarima/honest_oof_predictions.csv')==sarima['aggregate_sha256']
    sarima_verification_path=ROOT/'evidence/sarima/execution_verification_20261013.json'
    sarima_native_path=ROOT/'evidence/sarima/native_forecast_reproduction_20261013.json'
    sarima_completion_path=ROOT/'evidence/sarima/completion_manifest_20261013.json'
    sarima_completion=read(sarima_completion_path)
    assert sarima_completion['status']=='COMPLETE_SARIMA_DEVELOPMENT_ONLY' and sarima_completion['complete'] is True
    assert sarima_completion['primary_exit_code']==0 and sarima_completion['unique_scientific_fit_cache_records']==291
    for relative,expected in sarima_completion['artifact_hashes'].items():assert sha(ROOT/relative)==expected,relative
    sarima_verification=read(sarima_verification_path)
    assert sarima_verification['status']=='passed' and sarima_verification['complete'] is True
    assert sarima_verification['failed_checks']==0 and not sarima_verification['failures'] and not sarima_verification['pending']
    assert sarima_verification['expected_precompute_fits']==sarima_verification['cached_precompute_fits']==288
    assert len(sarima_verification['honest_folds'])==9 and len(sarima_verification['final_fits'])==3
    assert sarima_verification['verifier_sha256']==sha(ROOT/'research/verify_sarima_execution.py')
    sarima_native=read(sarima_native_path)
    assert sarima_native['status']=='passed' and sarima_native['expected_checks']==len(sarima_native['checks'])==27
    assert sarima_native['source_sha256']==sha(ROOT/'research/check_saved_sarima_forecasts.py')
    for relative,expected in sarima_native['artifact_hashes'].items():assert sha(ROOT/relative)==expected,relative
    for h in (4,12,96):
        sarima_final=read(ROOT/f'evidence/sarima/h{h}_final_manifest.json')
        assert sarima_final['complete']
        assert sha(ROOT/f'evidence/sarima/final_selection_h{h}.json')==sarima_final['selection_sha256']
        assert read(ROOT/f'evidence/sarima/final_selection_h{h}.json')['fitted']['status']=='converged'
    for manifest,key in ((tree,'output_hashes'),(stack,'artifacts'),(comparison,'artifacts')):
        for relative,expected in manifest[key].items():assert sha(ROOT/relative)==expected,relative
    for relative,expected in tree['source_hashes'].items():assert sha(ROOT/relative)==expected,relative
    assert stack['script_sha256']==sha(ROOT/'research/stacking_runner.py')
    assert comparison['script_sha256']==sha(ROOT/'research/development_comparison.py')
    choices=read(ROOT/'evidence/development_comparison/model_choices.json')
    feature=read(ROOT/'evidence/features/feature_manifest.json')
    assert not feature['december_outcomes_read'] and not feature['january_outcomes_read']
    files=[ROOT/'protocol/Execution_Resource_Amendment_20261012.txt',
           ROOT/'protocol/Execution_Resource_Amendment_2_20261012.txt',
           ROOT/'protocol/Execution_Resource_Amendment_3_20261013.txt',
           ROOT/'protocol/Execution_Resource_Amendment_4_20261013.txt',
           ROOT/'protocol/Execution_Resource_Amendment_5_20261013.txt',
           ROOT/'protocol/Execution_Timing_Clarification_20261012.txt',
           ROOT/'evidence/features/feature_manifest.json',ROOT/'evidence/features/cohort_report.json',
           ROOT/'evidence/development_models/run_manifest.json',ROOT/'evidence/development_stacking/run_manifest.json',
           ROOT/'evidence/development_comparison/run_manifest.json',ROOT/'evidence/development_comparison/model_choices.json',
           ROOT/'evidence/development_comparison/ramp_thresholds.json',
           ROOT/'evidence/sarima/honest_completed.json',
           ROOT/'evidence/stage2_audit/independent_review.json',
           ROOT/'evidence/development_explanations_v2/actual_execution_validation.json',
           ROOT/'evidence/development_explanations_v2/run_manifest.json',adapter_review_path,
           ROOT/'evidence/development_readout/manifest.json',
           notebook_execution_path,notebook_visual_path,structure_path,parallel_review_path,parallel_gate_path,explanation_completion_path,
           sarima_verification_path,sarima_native_path,sarima_completion_path,
           ROOT/'evidence/sarima_parallel_final/unused_status_20261013.json',
           ROOT/'Thesis_Chapter_Evidence_Addendum_20261013.txt',
           presentation_review_path,acceptance_path,ROOT/'research/validate_backend_pdf_review.py',
           ROOT/'evidence/development_review_closure_20261014/backend_pdf/export_manifest.json',
           ROOT/'evidence/development_review_closure_20261014/backend_pdf/source_fidelity_validation.json',
           ROOT/'evidence/development_review_closure_20261014/backend_pdf/gate_validation.json',
           ROOT/'research/render_backend_notebook_review.py',ROOT/'research/verify_backend_notebook_pdf.py',
           ROOT/presentation['pdf_path'],ROOT/'research/integrate_development_stage_v2.py',
           ROOT/'research/validate_notebook_viewer_review.py',
           ROOT/'protocol/Notebook_Presentation_Acceptance_20261014.txt',
           ROOT/'research/integrate_development_stage.py',
           ROOT/'evidence/development_computation_checkpoint.json']+parallel_completed
    status={'development_stage_complete':True,'development_computation_complete':True,
            'development_point_stage_complete':True,
            'development_explanations_complete':True,'final_thesis_complete':False,'phase1_institutional_requirements_complete':False,
            'notebook_executed':True,'notebook_visual_review_passed':False,
            'figure_visual_review_passed':True,'notebook_viewer_review_passed':False,
            'backend_pdf_visual_review_passed':True,'saved_outputs_presentation_review_passed':True,
            'backend_pdf_source_fidelity_checks_passed':159,'working_template_unchanged':True,
            'native_viewer_layout_review_required_for_stage_closure':False,
            'presentation_review_surface':'saved_notebook_outputs_in_source_faithful_pdf',
            'accepted_presentation_artifact':presentation['pdf_path'],
            'access_method':'backend_only',
            'presentation_review_coverage':presentation_coverage,
            'html_visual_review_pending':True,'html_visual_review_passed':False,
            'html_visual_review_required_for_stage_closure':False,
            'html_export_status':'Structure checked; separate browser layout remains unreviewed.',
            'validated_utc':datetime.now(timezone.utc).isoformat(),'proposal_unchanged':True,
            'integration_script_sha256':sha(__file__),
            'protocol_unchanged':True,'resource_amendments':['protocol/Execution_Resource_Amendment_20261012.txt','protocol/Execution_Resource_Amendment_2_20261012.txt','protocol/Execution_Resource_Amendment_3_20261013.txt','protocol/Execution_Resource_Amendment_4_20261013.txt','protocol/Execution_Resource_Amendment_5_20261013.txt'],
            'features':{str(h):feature['horizons'][str(h)]['rows'] for h in (4,12,96)},
            'models':['persistence','seasonal_naive','SARIMA','ExtraTrees','LightGBM','CatBoost','Ridge'],
            'model_choices':choices,'December_outcomes_read':False,'January_outcomes_read':False,
            'artifact_hashes':{str(p.relative_to(ROOT)):sha(p) for p in files},
            'independent_checks_passed':audit['checks_passed'],'independent_checks_failed':0,
            'remaining':'December calibration; single frozen January evaluation; full-text literature verification; learner writing; institutional/supervisor requirements. Apply deferred ACI duplicate-feedback repair and validation before any ACI evaluation.'}
    if check_only:
        assert saved['artifact_hashes']==status['artifact_hashes']
        assert saved['model_choices']==status['model_choices']
        for key,value in status.items():
            if key!='validated_utc':assert saved[key]==value,key
        print(json.dumps({'status':'passed','checkpoint':checkpoint_name,
            'indexed_artifacts':len(status['artifact_hashes']),'writes_performed':0,
            'calibration_or_test_outcomes_read':False},indent=2))
        return
    atomic_json(ROOT/'evidence'/checkpoint_name,status)
    state_path=ROOT.parent/'phase1/evidence/continuation_state.json'
    state=read(state_path);backup=state_path.with_name('continuation_state_before_development_stage_20261014.json')
    if not backup.exists():copy2(state_path,backup)
    state['latest_development_stage']=status
    state['user_requested_pause']=False
    state['active_work']='Development-stage review closed via backend PDF evidence; December calibration and January evaluation remain subsequent work.'
    state['development_stage']=status
    state['latest_backend_presentation_review']={'path':str(presentation_review_path.relative_to(ROOT.parent)),
        'sha256':sha(presentation_review_path),'status':'passed','reviewed_pages':19}
    state['preferred_access_method']='backend_only'
    state['automatic_resume_allowed']=False
    state['next_action_after_user_ready']=status['remaining']
    state['phase1_complete']=False
    atomic_json(state_path,state)
    print(json.dumps({'development_computation_complete':True,'development_stage_complete':True,
        'backend_pdf_visual_review_passed':True,'notebook_viewer_review_passed':False,'html_visual_review_passed':False,
        'checkpoint':checkpoint_name,'choices':choices},indent=2))

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check-only',action='store_true',help='Revalidate the completed checkpoint without modifying evidence or task state')
    args=parser.parse_args()
    main(args.check_only)
