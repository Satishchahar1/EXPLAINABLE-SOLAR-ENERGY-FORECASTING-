"""Record the authorized extension without changing original research artifacts."""
from pathlib import Path
import hashlib
import json
import os
from datetime import datetime, timezone

EXT = Path(__file__).resolve().parent
THESIS = EXT.parents[1]
ROOT = THESIS.parent

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def write_new(path, obj):
    if path.exists():
        raise FileExistsError(f'Preserve existing record: {path}')
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')

def main():
    paths = set()
    for name in ['LJMU_Research_Proposal.docx', 'LJMU_Research_Proposal.pdf',
                 'Appendix_A_Submitted_Research_Proposal.pdf',
                 'LJMU_Thesis_Corrected_AI_Assisted_Review_Draft_20261015.docx',
                 'LJMU_Thesis_Presentation_AI_Assisted_Review_20261015.pptx',
                 'LJMU_Thesis_Presentation_AI_Assisted_Review_20261015.pdf',
                 'LJMU_Corrected_Review_Package_20261015.zip']:
        paths.add(ROOT / name)
    for directory in ['research', 'protocol', 'evidence/stage3_20261014',
                      'evidence/development_models/models', 'evidence/development_stacking',
                      'evidence/development_comparison']:
        paths.update(p for p in (THESIS / directory).rglob('*')
                     if p.is_file() and '__pycache__' not in p.parts and p.suffix != '.pyc')
    paths.update((THESIS / 'evidence/sarima').glob('final_selection_h*.json'))
    paths.add(THESIS / 'data_audit/source_manifest.json')
    paths.add(THESIS / 'data/development/station01_aug_nov2018_grid.csv')
    archive = THESIS / 'data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip'
    paths.add(archive)
    missing = [str(p) for p in paths if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    hashes = {os.path.relpath(p, THESIS).replace('\\', '/'): sha(p)
              for p in sorted(paths)}
    write_new(EXT / 'evidence/baseline_preservation.json', {
        'created_utc': datetime.now(timezone.utc).isoformat(),
        'client_date': '2026-10-21', 'path_base': str(THESIS),
        'purpose': 'Original research and submitted proposal preservation before extension implementation',
        'artifact_count': len(hashes), 'artifact_hashes': hashes,
        'january_evaluation_already_completed': True,
        'later_period_prior_exposure': 'unknown; user replied do not remember on 19 October',
        'scientific_runs_started_by_this_script': False})
    protocol = {
      'protocol_id': 'LJMU-PVOD-EXT-20261021-v1',
      'run_id': 'marker_response_20261021_v1',
      'status': 'authorized_implementation_not_yet_frozen_for_evaluation',
      'plan_accepted_date': '2026-10-19', 'implementation_date': '2026-10-21',
      'authorization': 'User requested implement the plan on 21 October 2026',
      'device': 'cuda',
      'device_status': 'subject to development-only feasibility and timing pilot before freeze',
      'baseline_freeze': str(EXT / 'evidence/baseline_preservation.json'),
      'evaluation_claim': 'supplementary chronological comparison with uncertain prior exposure',
      'unseen_test_claim_allowed': False,
      'preserve_original_january': True,
      'study': {'dataset': 'PVOD v1.0 Version 4', 'station': 'Station01',
        'capacity_mw': 20, 'timezone': 'Asia/Shanghai', 'step_minutes': 15,
        'horizons_steps': [4, 12, 96], 'sequence_length': 96,
        'development_start': '2018-08-01', 'development_months': ['2018-09','2018-10','2018-11'],
        'final_fit_target_cutoff': '2018-12-01 minus horizon, exclusive',
        'calibration_start': '2018-12-01', 'calibration_cutoff': '2019-01-01 minus horizon, exclusive',
        'evaluation_start': '2019-02-01', 'evaluation_end_exclusive': '2019-06-01',
        'observation_cutoff': 'origin minus 15 minutes',
        'january_use': 'Past observations for later forecast origins only; no fitting, tuning or calibration'},
      'inputs': {'F2': ['power'],
        'F3': ['power','lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure','lmd_windspeed','wind_direction_sin','wind_direction_cos'],
        'known_target_features': ['time_of_day_sin','time_of_day_cos','fractional_day_of_year_sin','fractional_day_of_year_cos','solar_elevation_geometric','solar_azimuth_sin','solar_azimuth_cos'],
        'nwp_enabled': False, 'imputation': False, 'power_target_scale': 20,
        'weather_scaling': 'mean and standard deviation of unique source observations in optimizer training partition only',
        'neural_vs_tree_features': 'Same availability and source groups; dense histories versus engineered tree features'},
      'models': {'LSTM': {'layers': 1,'widths': [32,64],'unidirectional': True,'head_width':16,'head_dropout':0.1},
        'TSMixer': {'reference':'Chen et al. 2023 https://arxiv.org/abs/2303.06053',
          'description':'Compact adaptation with direct scalar head and known target-time geometry',
          'blocks':2,'time_mixing':[96,96],'feature_widths':[32,64],
          'normalization':'LayerNorm across time and channels','activation':'ReLU','dropout':0.1,
          'temporal_projection':[96,1],'head_width':16},
        'existing': ['persistence','latency_aligned_seasonal_naive','SARIMA','ExtraTrees','LightGBM','CatBoost','Ridge'],
        'neural_stack_components': False},
      'selection': {'candidates_per_family_horizon':8,'groups':['F2','F3'],'widths':[32,64],
        'learning_rates':[0.0003,0.001], 'seed':1229674, 'outer_months':['2018-09','2018-10','2018-11'],
        'outer_cutoff':'C = validation month start minus horizon, exclusive',
        'stopping_start':'S = C minus 7 days', 'optimizer_target_cutoff':'S minus horizon, exclusive',
        'stopping_targets':'[S,C)', 'outer_refit':'All eligible labels before C for stopping-selected fixed epoch count',
        'november_score_cutoff':'Final pre-December horizon-specific fitting cutoff',
        'minimum_optimizer_rows':672,'minimum_stopping_rows':288,'minimum_stopping_days':5,
        'criterion':'Arithmetic mean of three monthly clipped MAEs',
        'tie_tolerance_mw':0.000001,'tie_break':['fewer parameters','fewer median selected epochs','candidate ID']},
      'training': {'optimizer':'Adam','weight_decay':0.0001,'batch_size':128,'loss':'MSE on power divided by 20',
        'gradient_clip_norm':1.0,'dtype':'float32','mixed_precision':False,'loader_workers':0,
        'min_epochs':20,'max_epochs':100,'patience':10,'minimum_improvement_mw':0.00001,
        'restore_best_stopping_checkpoint':True,'final_epoch_rule':'Rounded median of three stopping-best epochs',
        'final_seeds':[1229674,1229675,1229676],'primary_seed':1229674,
        'shuffle_windows':True,'shuffle_timestamps_within_window':False},
      'benchmarks': {'persistence':'power at origin minus 15 minutes',
        'seasonal_h4_h12':'power at target minus 96 steps',
        'seasonal_h96':'power at target minus 192 steps',
        'sarima':'Frozen parameters; filter through origin minus 15 minutes; forecast h+1 steps',
        'trees_ridge':'Reuse only after source, feature, model and fitting-cutoff validation'},
      'quality': {'power_range_mw':[0,20], 'source_duplicates':'Collapse identical; invalidate conflicts',
        'missing_history':'Exclude using preregistered required-input rule; never impute',
        'forecast_issuance':'Independent of future-target validity',
        'scoring':'Common declared cohort per horizon; missing primary prediction is a failed run',
        'later_quality_rules_frozen_before_metrics':True},
      'evaluation': {'clip_predictions_mw':[0,20], 'primary_metric':'MAE all hours',
        'secondary_metrics':['RMSE','bias','capacity-normalized MAE','daylight metrics','development-defined ramp strata'],
        'aggregation':['pooled February-May','each calendar month'],
        'pairs':'Each neural primary seed versus Ridge and development-selected strongest tree',
        'bootstrap':{'replicates':2000,'primary_block_days':3,'sensitivity_block_days':[1,7],'seed':1229674},
        'seed_reporting':'Primary fixed seed plus both prespecified robustness runs; never choose by test score'},
      'intervals': {'nominal_coverage':0.9,'calibration':'December only with original horizon-specific tail purge',
        'cohort':'Common valid calibration cohort for all reported recipients',
        'radius':'ceil((n+1)*0.9) absolute residual order statistic', 'bounds_clip_mw':[0,20],
        'aci_extension':False,'neural_explanation_extension':False},
      'resources': {'cpu_threads':8,'simultaneous_fits':1,'ram_soft_limit_gb':16,'gpu_memory_soft_limit_gb':12,
        'deterministic_algorithms':True,'nondeterministic_operation':'fail and document before proceeding',
        'pilot':'Five epochs on early and late development sizes, largest F3 width64 for each architecture; compare CPU/CUDA',
        'budget_changes':'Must be recorded before later-period predictions/results are opened'},
      'delivery': {'full_review_target':'2026-11-15','submission_ready_target':'2026-11-29',
        'submission_target':'2026-11-30','deadline':'2026-12-02T23:59:00+05:30',
        'scope':'Research implementation, evidence, learner revision support and review artifacts; external learner/programme items tracked separately',
        'assessed_authorship':'Learner-authored final prose and narrative under confirmed permitted-use rules',
        'external_submission_authorized':False}
    }
    write_new(EXT / 'protocol.json', protocol)
    print(json.dumps({'baseline_artifacts':len(hashes),'archive_sha256':hashes[str(archive.relative_to(THESIS)).replace('\\','/')],
                      'protocol':str(EXT / 'protocol.json')}))

if __name__ == '__main__':
    main()
