"""Record the development-only execution decision without accessing later data."""
import json
import hashlib
from pathlib import Path
from datetime import datetime, timezone

EXT = Path(__file__).resolve().parents[1]
ROOT = EXT.parents[2]
EVIDENCE = EXT / 'evidence'
V1 = EXT.with_name('marker_response_20261021')
PILOT = V1 / 'evidence/pilot_v1'
def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))
def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2), encoding='utf-8')

pilot = read(PILOT/'device_pilot.json')
assert len(pilot)==8 and all(row['status']=='complete' for row in pilot)
receipt = read(EVIDENCE/'independent_preflight_receipt.json')
assert receipt['status']=='PASS' and receipt['counts']['passed']>0 and receipt['counts'].get('failed',0)==0
for rel in ('src/neural_extension.py','src/run_extension.py'):
    assert sha(EXT/rel)==receipt['tested_source_sha256'][rel]
cuda_resume = read(EVIDENCE/'independent_cuda_resume_validation.json')
assert cuda_resume['status']=='PASS' and cuda_resume['source_sha256']==sha(EXT/'src/neural_extension.py')
inspection = read(EVIDENCE/'neural_run_v2/inspection.json')
assert len(inspection['cohorts'])==18
assert all(row['optimization_minimum_met'] and row['stopping_minimum_met'] and row['stopping_days']>=5 for row in inspection['cohorts'])
timings=[]
for family in ('LSTM','TSMixer'):
    for size in ('early','late'):
        group={x['device']:x for x in pilot if x['family']==family and x['size']==size}
        timings.append({'family':family,'size':size,'epochs':5,'rows':group['cpu']['fit_rows'],
            'cpu_seconds':group['cpu']['fit_seconds'],'cuda_seconds':group['cuda']['fit_seconds'],
            'speedup_cpu_over_cuda':group['cpu']['fit_seconds']/group['cuda']['fit_seconds']})
baseline_reference=Path(read(EXT/'protocol.json')['baseline_freeze'])
bound=[EXT/'protocol.json', EVIDENCE/'requirements-neural.lock.txt', EVIDENCE/'baseline_preservation.json',baseline_reference,
       EVIDENCE/'independent_preflight_receipt.json', EVIDENCE/'independent_preflight_junit.xml',
       PILOT/'device_pilot.json', PILOT/'run_manifest.json',
       EVIDENCE/'independent_cuda_resume_validation.json',
       EVIDENCE/'migration/migration_provenance.json',
       EVIDENCE/'neural_run_v2/run_manifest.json',EVIDENCE/'neural_run_v2/inspection.json',
       EXT/'src/neural_extension.py', EXT/'src/run_extension.py']
write(EVIDENCE/'development_execution_gate.json',{
    'created_utc':datetime.now(timezone.utc).isoformat(),
    'status':'v2_development_search_authorized_after_fresh_preflight_and_cuda_resume',
    'device':'cuda','gpu':'NVIDIA GeForce RTX 4090 Laptop GPU',
    'torch':'2.14.1+cu126','later_numeric_data_read_by_this_record':False,
    'scientific_results_accepted':False,
    'protocol_metadata_change_after_preflight':'None; v2 tested src/protocol remain immutable',
    'pilot_scope':'Historical v1 development-only timing; no new v2 pilot claimed; fresh-fit source path unchanged by the CUDA RNG restore repair',
    'historical_pilot_extension':str(V1),
    'fresh_v2_cuda_resume_status':'PASS; interrupted/resumed, uninterrupted and reload paths independently checked',
    'timings':timings,'all_18_development_cohort_minimums_met':True,
    'pilot_peak_rss_mb':max(x['rss_mb'] for x in pilot),
    'pilot_peak_cuda_allocated_mb':max(x.get('cuda_peak_allocated_mb') or 0 for x in pilot),
    'thread_count_note':'Pilot cpu_threads is OS thread count including library/background threads; torch intraop and process CPU affinity are constrained to at most eight logical processors. This is not a claim that the process creates only eight OS threads.',
    'runtime_estimate_note':'Five-epoch timing is a pilot, not a promise for full search wall time; actual completed jobs and elapsed time are logged.',
    'artifact_hashes':{str(p):sha(p) for p in bound}
})
protocol=read(EXT/'protocol.json')
write(EVIDENCE/'frozen_training_protocol_snapshot.json',protocol)
write(EVIDENCE/'later_exposure_assessment.json',{
    'status':'UNKNOWN_PRIOR_EXPOSURE','user_response':'do not remember now',
    'claim':'supplementary chronological comparison with uncertain prior exposure',
    'certified_unseen':False,
    'local_scope_inspected':['thesis/research','thesis/protocol','phase1/evidence'],
    'finding':'Original checked-in study configuration and stage3 feature/pipeline guards end at 2019-02-01 exclusive. No later-period score is evidenced by this bounded code/configuration search. This does not prove that later raw data or analyses were never viewed elsewhere.',
    'locators':['thesis/protocol/protocol.json: study.end_exclusive',
        'thesis/research/stage3_features.py:15-17',
        'thesis/research/stage3_pipeline.py:32',
        'phase1/evidence/phase1_traceability_agent.json:651'],
    'new_access_rule':'All development selection and final fits precede an explicit artifact-bound later-access freeze; January outcomes never tune or calibrate the extension.'
})
print(json.dumps({'gate':'recorded','pilot_timings':timings,'later_exposure':'UNKNOWN'}))
