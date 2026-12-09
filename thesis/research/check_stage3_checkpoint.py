"""Read-only verification of the completed stage-3 certificate and its evidence."""
from pathlib import Path
import hashlib
import json
ROOT=Path(__file__).resolve().parents[1];BASE=ROOT/'evidence/stage3_20261014'
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    c=read(BASE/'stage3_completion.json')
    assert c['status']=='complete' and c['December_outcomes_read'] and c['January_outcomes_read']
    assert c['model_fits']==0 and c['January_evaluation_attempts']==1
    for rel,expected in c['artifact_hashes'].items():assert sha(ROOT/rel)==expected,rel
    for phase in ('calibration','january'):
        a=read(BASE/phase/'independent_validation.json');m=read(BASE/phase/'manifest.json')
        assert a['status']=='passed' and a['checks_failed']==0
        assert a['input_manifest_sha256']==sha(BASE/phase/'manifest.json')
        for rel,expected in m['artifacts'].items():assert sha(ROOT/rel)==expected,rel
    freeze=read(BASE/'precalibration_freeze.json')
    for rel,expected in freeze['artifact_hashes'].items():assert sha(ROOT/rel)==expected,rel
    j=read(BASE/'january_freeze.json')
    for key,rel in [('precalibration_freeze','precalibration_freeze.json'),('calibration_manifest','calibration/manifest.json'),('calibration_validation','calibration/independent_validation.json'),('quantiles','calibration/quantiles.json')]:
        assert sha(BASE/rel)==j[key+'_sha256'],key
    v=read(BASE/'readout/visual_review.json');p=read(BASE/'readout/pdf_source_validation.json');m=read(BASE/'readout/pdf_manifest.json')
    assert v['status']==p['status']=='passed' and len(v['pages'])==6 and p['checks_failed']==0
    assert v['pdf_sha256']==p['pdf_sha256']==m['sha256']==sha(Path(m['pdf']))
    assert m['visual_review_complete'] and m['source_reconciliation_complete']
    for page in v['pages']:assert sha(ROOT/page['path'])==page['sha256']
    assert read(BASE/'january/started.json')['attempt']==1
    assert sha(ROOT.parent/'LJMU_Research_Proposal.docx')==c['proposal_sha256']
    assert sha(ROOT/'LJMU_Thesis_Working_Template.docx')==c['working_template_sha256']
    assert sha(ROOT/'evidence/development_stage_validation.json')==c['development_certificate_sha256']
    return {'status':'passed','stage':'calibration_and_locked_january_evaluation','indexed_artifacts':len(c['artifact_hashes']),
        'writes_performed':0,'models_refitted':0,'January_evaluation_attempts':1,
        'December_outcomes_read':True,'January_outcomes_read':True,'completion_sha256':sha(BASE/'stage3_completion.json')}
if __name__=='__main__':print(json.dumps(main(),indent=2))
