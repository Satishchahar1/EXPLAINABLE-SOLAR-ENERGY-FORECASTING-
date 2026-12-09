"""Create the one-time later-access freeze only after independent training PASS.

Required independent-review JSON:
  {"status":"PASS", "scope":"finaltraining", "run_signature":"...",
   "artifact_hashes":{"absolute-or-thesis-relative-path":"sha256", ...}}
The review must bind run/tuning/final manifests, both frozen src modules and the
protocol. This utility independently checks the entire 144-fold/18-fit inventory.
It never parses the raw archive or January numerical outcomes and never opens
later prediction outputs. Original artifacts, including the archive, are read
only as bytes to verify their preservation hashes.
"""
from __future__ import annotations

import argparse
from datetime import datetime,timedelta,timezone
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile


EXTENSION=Path(__file__).resolve().parent.parent
THESIS=EXTENSION.parents[1]
ARCHIVE_SHA256='0f726b42235bf99a2c118a3cb7544722150489b01af3a2853a7c9778b538883e'
SEEDS=(1229674,1229675,1229676)
FAMILIES=('LSTM','TSMixer')
HORIZONS=(4,12,96)
MONTHS=('2018-09','2018-10','2018-11')


def read(path): return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def digest(path):
    result=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(4*1024*1024),b''): result.update(block)
    return result.hexdigest()


def object_hash(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,default=str,allow_nan=False).encode()).hexdigest()


def resolve(value,base=THESIS):
    path=Path(value)
    return path.resolve() if path.is_absolute() else (Path(base)/path).resolve()


def require(condition,message):
    if not condition: raise ValueError(message)


def verify_hashes(hashes,base=THESIS):
    require(isinstance(hashes,dict) and bool(hashes),'Nonempty artifact hashes required')
    result={}
    for name,expected in hashes.items():
        path=resolve(name,base)
        require(path.is_file() and digest(path)==expected,'Frozen artifact differs: '+str(path))
        result[str(path)]=expected
    return result


def bind(artifacts,path):
    path=Path(path).resolve(); artifacts[str(path)]=digest(path)


def bound(artifacts,path):
    path=Path(path).resolve()
    require(artifacts.get(str(path))==digest(path),'Required artifact is not manifest-bound: '+str(path))


def candidate_grid():
    return [{'candidate_id':f'{group}_w{width}_lr{rate:g}','feature_set':group,'width':width,'lr':rate}
        for group in ('F2','F3') for width in (32,64) for rate in (.0003,.001)]


def review_gate(run,review_path,protocol_path):
    review=read(review_path)
    require(review.get('status')=='PASS','Independent review must have status PASS')
    require(review.get('scope')=='finaltraining','Independent review scope must be finaltraining')
    artifacts=verify_hashes(review.get('artifact_hashes'))
    required=[run/'run_manifest.json',run/'tuning_manifest.json',run/'final_manifest.json',
              EXTENSION/'src/neural_extension.py',EXTENSION/'src/run_extension.py',protocol_path]
    for path in required: bound(artifacts,path)
    identity=read(run/'run_manifest.json')
    require(review.get('run_signature')==identity['signature'],'Independent review run signature differs')
    require(identity.get('comparison_status')=='SUPPLEMENTARY','Supplementary claim required')
    require(identity.get('unseen_test_claim_permitted') is False,'Unseen-test claim must remain prohibited')
    require(identity.get('prior_February_May_exposure')=='UNKNOWN','Prior-exposure status must remain UNKNOWN')
    return review,identity,artifacts


def verify_training(run,identity,artifacts):
    signature=identity['signature']; artifacts.update(verify_hashes(identity['sources']))
    for stage in ('tuning','final'):
        path=run/(stage+'_manifest.json'); value=read(path)
        require(value.get('status')=='complete',stage+' manifest is incomplete')
        require(value.get('run_signature')==signature,stage+' run signature differs')
        require(value.get('later_outcomes_read') is False,stage+' manifest reports later outcomes read')
        artifacts.update(verify_hashes(value['artifact_hashes'])); bind(artifacts,path)
    fold_count=0; final_count=0; selection_count=0
    for family in FAMILIES:
        for horizon in HORIZONS:
            path=run/f'selection_{family}_h{horizon}.json'; bound(artifacts,path)
            selection=read(path); selection_count+=1
            require(selection.get('signature')==signature,'Selection signature differs')
            require((selection.get('family'),selection.get('horizon'))==(family,horizon),'Selection identity differs')
            require(len(selection['candidates'])==8,'Eight candidates required for each family/horizon')
            configs={c['candidate_id']:c for c in candidate_grid()}
            require({c['candidate_id'] for c in selection['candidates']}==set(configs),'Candidate inventory differs')
            for candidate in selection['candidates']:
                config=configs[candidate['candidate_id']]
                require(candidate.get('status')=='complete' and candidate['config']==config,'Incomplete or changed candidate')
                require(len(candidate['folds'])==3 and {f['outer_month'] for f in candidate['folds']}==set(MONTHS),
                        'Three unique outer months required')
                for fold in candidate['folds']:
                    month=fold['outer_month']; folder=run/'tuning'/f'{family}_h{horizon}_{config["candidate_id"]}_{month}'
                    result_path=folder/'result.json'
                    require(result_path.is_file() and read(result_path)==fold,'Fold record differs from selected evidence')
                    expected=object_hash({'run_signature':signature,'kind':'tune','family':family,
                        'horizon':horizon,'config':config,'month':month+'-01'})
                    require(fold.get('status')=='complete' and fold.get('signature')==expected,'Fold signature/status differs')
                    require((fold.get('family'),fold.get('horizon'),fold.get('candidate_id'))==
                            (family,horizon,config['candidate_id']),'Fold identity differs')
                    require(1<=fold['best_epoch']<=100,'Invalid selected stopping epoch')
                    require(math.isfinite(fold['metrics']['mae_mw']),'Nonfinite outer score')
                    artifacts.update(verify_hashes(fold['artifact_hashes'])); bind(artifacts,result_path); fold_count+=1
                scores=[f['metrics']['mae_mw'] for f in candidate['folds']]
                require(math.isclose(candidate['mean_mae'],statistics.mean(scores),abs_tol=1e-12,rel_tol=1e-12),
                        'Candidate mean differs from its fold scores')
                require(candidate['median_epochs']==statistics.median(f['best_epoch'] for f in candidate['folds']),
                        'Candidate median epochs differ')
            best=min(c['mean_mae'] for c in selection['candidates'])
            tied=[c for c in selection['candidates'] if c['mean_mae']<=best+1e-6]
            winner=min(tied,key=lambda c:(c['parameters'],c['median_epochs'],c['candidate_id']))
            require(selection['winner']==winner,'Winner violates prespecified tie selection')
            epochs=int(math.floor(winner['median_epochs']+.5))
            require(selection['final_epochs']==epochs,'Final epoch rule differs')
            cutoff=datetime(2018,12,1,tzinfo=timezone(timedelta(hours=8)))-timedelta(minutes=15*horizon)
            for seed in SEEDS:
                stem=f'{family}_h{horizon}_seed{seed}'; path=run/'final'/(stem+'.json'); model=run/'final'/(stem+'.pt')
                bound(artifacts,path); bound(artifacts,model); value=read(path)
                expected=object_hash({'run_signature':signature,'kind':'final','family':family,'horizon':horizon,
                    'seed':seed,'config':winner['config'],'epochs':epochs})
                require(value.get('signature')==expected and value.get('run_signature')==signature,'Final fit signature differs')
                require((value.get('family'),value.get('horizon'),value.get('seed'))==(family,horizon,seed),'Final fit identity differs')
                require(value['config']==winner['config'] and value['epochs']==epochs,'Final fit settings differ from selection')
                require(value['model_sha256']==digest(model),'Final model checksum differs')
                require(value['selection_sha256']==digest(run/f'selection_{family}_h{horizon}.json'),'Final selection checksum differs')
                require(value.get('later_outcomes_read') is False,'Final fit reports later outcomes read')
                require(value['primary_seed']==(seed==SEEDS[0]),'Primary seed designation differs')
                require(datetime.fromisoformat(value['fit_label_cutoff_exclusive'])==cutoff,'Final label cutoff differs')
                require(datetime.fromisoformat(value['fit_label_max_time'])<cutoff,'Final fitting label reaches forbidden cutoff')
                require(value['fit_rows']>=672,'Final fit has insufficient eligible rows')
                final_count+=1
    require((fold_count,selection_count,final_count)==(144,6,18),'Incomplete full training inventory')
    return {'candidate_fold_evaluations':fold_count,'selections':selection_count,'final_fits':final_count}


def create_once(path,value):
    """Publish a fully written file atomically with an exclusive hard link."""
    path=Path(path); text=json.dumps(value,sort_keys=True,indent=2,allow_nan=False)+'\n'
    if path.exists():
        existing=read(path); require(existing==value,'Existing later freeze differs; overwrite refused')
        verify_hashes(existing['artifact_hashes']); return 'existing_identical_fully_verified'
    descriptor,temp=tempfile.mkstemp(dir=path.parent,prefix='later_freeze_',suffix='.tmp')
    try:
        with os.fdopen(descriptor,'w',encoding='utf-8',newline='\n') as stream:
            stream.write(text); stream.flush(); os.fsync(stream.fileno())
        try: os.link(temp,path)
        except FileExistsError:
            require(read(path)==value,'Concurrent freeze differs; overwrite refused')
            verify_hashes(read(path)['artifact_hashes']); return 'existing_identical_fully_verified'
    finally:
        if Path(temp).exists(): Path(temp).unlink()
    return 'created'


def freeze(args):
    run=Path(args.run).resolve(); review_path=Path(args.independent_review).resolve()
    protocol_path=Path(args.protocol).resolve(); lock_path=Path(args.requirements_lock).resolve()
    for period in ('calibration','evaluation'):
        require(not (run/period/'access_started.json').exists(),'Later access journal already exists; freeze refused')
    review,identity,artifacts=review_gate(run,review_path,protocol_path)
    counts=verify_training(run,identity,artifacts)
    protocol=read(protocol_path); preservation=Path(protocol['baseline_freeze']).resolve()
    snapshot=read(preservation)
    # Independent training acceptance binds the original preservation manifest;
    # incorporate its expected original identities before byte-hash validation.
    require(str(preservation) in artifacts,'Independent review/source identity must bind baseline preservation')
    require(digest(preservation)==artifacts[str(preservation)],'Baseline preservation manifest changed')
    require(isinstance(snapshot.get('artifact_hashes'),dict) and len(snapshot['artifact_hashes'])>=236,
            'Complete original preservation snapshot required')
    for name,expected in snapshot['artifact_hashes'].items():
        path=resolve(name,Path(snapshot.get('path_base',str(THESIS))))
        require(path.is_file(),'Preserved original artifact missing: '+str(path))
        artifacts[str(path)]=expected
    archive=THESIS/'data/raw/PVOD_v1_0_V4/PVODdatasets_v1.0.zip'
    require(artifacts.get(str(archive.resolve()))==ARCHIVE_SHA256,'Original archive identity differs from required baseline')
    bind(artifacts,review_path); bind(artifacts,protocol_path); bind(artifacts,preservation); bind(artifacts,lock_path)
    bind(artifacts,__file__)
    # Hash verification at final publication includes all preserved originals;
    # these are existing original-study artifacts, not new later outcome intake.
    verify_hashes(artifacts)
    for period in ('calibration','evaluation'):
        require(not (run/period/'access_started.json').exists(),'Later access began during freeze verification')
    value={'status':'frozen_before_later_outcomes','run_id':identity['run_id'],'run_signature':identity['signature'],
        'protocol_sha256':digest(protocol_path),'archive_sha256':ARCHIVE_SHA256,
        'independent_training_review':str(review_path),'independent_review_sha256':digest(review_path),
        'independent_review_status':'PASS','independent_review_scope':'finaltraining',
        'verified_training_inventory':counts,'artifact_hashes':dict(sorted(artifacts.items())),
        'comparison_status':'SUPPLEMENTARY','prior_February_May_exposure':'UNKNOWN',
        'unseen_test_claim_permitted':False,'later_numeric_intake_started':False,
        'models_refit_after_freeze_permitted':False,'January_use':'historical observations only for later origins',
        'freeze_time_source':'Independent acceptance receipt; deterministic freeze content contains no runtime timestamp'}
    output=run/'later_access_freeze.json'; result=create_once(output,value)
    print(json.dumps({'status':result,'path':str(output),'sha256':digest(output),'inventory':counts,
                      'bound_artifacts':len(artifacts)},sort_keys=True)); return 0


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',default=str(EXTENSION/'evidence/neural_run_v2'))
    parser.add_argument('--protocol',default=str(EXTENSION/'protocol.json'))
    parser.add_argument('--requirements-lock',default=str(EXTENSION/'evidence/requirements-neural.lock.txt'))
    parser.add_argument('--independent-review',required=True)
    args=parser.parse_args(argv)
    try: return freeze(args)
    except Exception as error:
        print(json.dumps({'status':'FREEZE_REFUSED','reason':str(error)},sort_keys=True)); return 1


if __name__=='__main__':
    raise SystemExit(main())
