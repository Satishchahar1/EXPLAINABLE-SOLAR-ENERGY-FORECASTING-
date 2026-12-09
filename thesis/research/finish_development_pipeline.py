"""Active-session dependency runner; does not train trees or open holdout data."""
from pathlib import Path
import json
import subprocess
import sys
import time
from datetime import datetime,timezone

ROOT=Path(__file__).resolve().parents[1]
STATE=ROOT/'evidence/development_pipeline_progress.json'

def read(path):
    return json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}

def state(stage,details=None):
    value={'stage':stage,'updated_utc':datetime.now(timezone.utc).isoformat(),'details':details}
    temporary=STATE.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2),encoding='utf-8');temporary.replace(STATE)
    print(json.dumps(value),flush=True)

def wait_until(predicate,label):
    state('waiting_'+label)
    while not predicate():time.sleep(20)

def execute(name,*args):
    state('executing_'+name)
    subprocess.run([sys.executable,'-X','utf8',str(ROOT/'research'/name),*args],check=True)

def main():
    try:
        wait_until(lambda:read(ROOT/'evidence/development_models/run_manifest.json').get('status')=='complete','tree_completion')
        execute('stacking_runner.py')
        wait_until(lambda:(read(ROOT/'evidence/sarima/honest_completed.json').get('complete') is True
                   and all(read(ROOT/f'evidence/sarima/h{h}_final_manifest.json').get('complete') is True for h in (4,12,96))), 'sarima_completion')
        execute('development_comparison.py')
        execute('make_development_readout.py')
        wait_until(lambda:read(ROOT/'evidence/development_explanations_v2/actual_execution_validation.json').get('status')=='passed','explanation_validation')
        execute('independent_review.py','--require-complete')
        state('numerical_pipeline_complete_notebook_visual_review_and_integration_pending')
    except BaseException as exc:
        state('failed',repr(exc));raise

if __name__=='__main__':main()
