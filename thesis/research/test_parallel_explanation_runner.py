"""Dispatch safety tests; no model fit and no calibration/test data read."""
import os
from pathlib import Path
import subprocess
import sys
import pytest
import parallel_explanation_runner as dispatch


def test_lease_is_exclusive_and_released_after_exception(tmp_path):
    lock=tmp_path/'claim.lock'
    with pytest.raises(RuntimeError):
        with dispatch.lease(lock):
            with pytest.raises(OSError):
                with dispatch.lease(lock):
                    pytest.fail('A duplicate claimant entered the critical section')
            raise RuntimeError('Synthetic worker failure')
    with dispatch.lease(lock):
        assert lock.exists()


def test_os_releases_lease_after_worker_process_crashes(tmp_path):
    lock=tmp_path/'crash.lock'
    code="import os,sys; from pathlib import Path; sys.path.insert(0,sys.argv[1]); import parallel_explanation_runner as d\nwith d.lease(Path(sys.argv[2])): os._exit(7)"
    result=subprocess.run([sys.executable,'-c',code,str(dispatch.SCRIPT.parent),str(lock)],
                          timeout=30,creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0)
    assert result.returncode==7
    with dispatch.lease(lock):
        assert lock.exists()


def gate():
    return {'status':'authorized','launcher_sha256':dispatch.digest(dispatch.SCRIPT),
            'resource_amendment_sha256':dispatch.digest(dispatch.AMENDMENT),
            'monitor_sha256':dispatch.digest(dispatch.MONITOR),
            'launcher_review_sha256':'current-review',
            'allowed_cpus':list(range(16,24)),'memory_limit_mb':24576,
            'forbidden_live_pids':[91]}


def test_gate_requires_current_source_amendment_and_released_resources():
    record=gate()
    dispatch.validate_resource_gate(record,[16,17],[],'current-review')
    for key,value in [('status','pending'),('launcher_sha256','old'),
                      ('resource_amendment_sha256','old'),('monitor_sha256','old'),('launcher_review_sha256','old'),('memory_limit_mb',100000)]:
        with pytest.raises(ValueError):
            dispatch.validate_resource_gate(dict(record,**{key:value}),[16],[],'current-review')
    for cpus in ([],[16,16],[15],[24]):
        with pytest.raises(ValueError):
            dispatch.validate_resource_gate(record,cpus,[],'current-review')
    with pytest.raises(ValueError):
        dispatch.validate_resource_gate(dict(record,allowed_cpus=list(range(32))),[24],[],'current-review')
    with pytest.raises(ValueError,match='predecessor'):
        dispatch.validate_resource_gate(record,[16],[{'ProcessId':91}],'current-review')


def test_main_process_identity_rejects_substrings_other_projects_and_python_c():
    script=str(dispatch.ROOT/'research/explanation_runner.py')
    assert dispatch.is_main_arguments(['python.exe','-X','utf8',script,'--run'])
    assert dispatch.is_main_arguments(['python.exe','thesis/research/explanation_runner.py','--run'])
    invalid=[['python.exe',script,'--runner'],
             ['python.exe',script.replace('explanation_runner.py','foo_explanation_runner.py'),'--run'],
             ['python.exe',str(dispatch.ROOT.parent/'otherproject/explanation_runner.py'),'--run'],
             ['python.exe','-c','print(1)',script,'--run'],
             ['python.exe',script,'--run','--extra']]
    assert all(not dispatch.is_main_arguments(args) for args in invalid)


def test_partition_allowlist_rejects_calibration_test_and_path_traversal():
    assert dispatch.partition_identity('h96_2018-11')==(96,'2018-11')
    for name in ('h4_2018-12','h4_2019-01','h1_2018-09','../h4_2018-09'):
        with pytest.raises(ValueError):
            dispatch.partition_identity(name)


def test_resolved_paths_cannot_escape_or_target_workspace_root(tmp_path):
    root=tmp_path/'workspace';root.mkdir()
    assert dispatch.safe_path(root,root/'child')==root/'child'
    for path in (root,root/'..'/'foreign'):
        with pytest.raises(ValueError):
            dispatch.safe_path(root,path)


def setup_dirs(tmp_path,monkeypatch):
    out,control=tmp_path/'final',tmp_path/'control'
    out.mkdir();control.mkdir()
    monkeypatch.setattr(dispatch,'OUT',out)
    monkeypatch.setattr(dispatch,'CONTROL',control)
    return out,control


def test_publication_keeps_all_artifact_bytes_and_refuses_overwrite(tmp_path,monkeypatch):
    out,control=setup_dirs(tmp_path,monkeypatch)
    stage=control/'stage'/'h4_2018-10';stage.mkdir(parents=True)
    for name,data in [('plan.json',b'{"fixed":"plan"}'),('shap_values.npz',b'opaque-array-bytes'),('execution_context.json',b'{"cpu":16}')]:
        (stage/name).write_bytes(data)
    before={p.name:dispatch.digest(p) for p in stage.iterdir()}
    audits=[]
    def audit(path):
        audits.append(path)
        return {'status':'passed'}
    monkeypatch.setattr(dispatch,'validate_saved_partition',audit)
    destination=out/stage.name
    dispatch.publish_completed(stage,destination)
    assert audits==[stage] and not stage.exists()
    assert {p.name:dispatch.digest(p) for p in destination.iterdir()}==before
    duplicate=control/'second'/destination.name;duplicate.mkdir(parents=True)
    (duplicate/'marker').write_text('must remain staged')
    with pytest.raises(FileExistsError):
        dispatch.publish_completed(duplicate,destination)
    assert (duplicate/'marker').exists()
    assert {p.name:dispatch.digest(p) for p in destination.iterdir()}==before


def test_audit_failure_never_publishes_or_removes_staged_evidence(tmp_path,monkeypatch):
    out,control=setup_dirs(tmp_path,monkeypatch)
    stage=control/'h4_2018-10';stage.mkdir()
    (stage/'evidence').write_bytes(b'preserve')
    def failed(path):
        raise ValueError('Invalid hash')
    monkeypatch.setattr(dispatch,'validate_saved_partition',failed)
    with pytest.raises(ValueError,match='Invalid hash'):
        dispatch.publish_completed(stage,out/stage.name)
    assert stage.is_dir() and not (out/stage.name).exists()


def test_publication_identity_mismatch_never_relabels_partition(tmp_path,monkeypatch):
    out,control=setup_dirs(tmp_path,monkeypatch)
    stage=control/'h4_2018-10';stage.mkdir()
    with pytest.raises(ValueError,match='identity'):
        dispatch.publish_completed(stage,out/'h12_2018-10')
    assert stage.exists() and not (out/'h12_2018-10').exists()


def test_completed_or_outside_folder_never_archived_as_partial(tmp_path,monkeypatch):
    out,control=setup_dirs(tmp_path,monkeypatch)
    folder=out/'h4_2018-10';folder.mkdir()
    (folder/'partial').write_bytes(b'keep every byte')
    archive=dispatch.archive_incomplete(folder,control/'run')
    assert not folder.exists() and (archive/'partial').read_bytes()==b'keep every byte'
    folder.mkdir();(folder/'result.json').write_text('{}')
    with pytest.raises(ValueError,match='published'):
        dispatch.archive_incomplete(folder,control/'run2')
    with pytest.raises(ValueError):
        dispatch.archive_incomplete(out,control/'run2')


def test_descendant_memory_scope_excludes_unrelated_processes():
    rows=[{'ProcessId':2,'ParentProcessId':1},{'ProcessId':3,'ParentProcessId':2},
          {'ProcessId':4,'ParentProcessId':99}]
    assert dispatch.descendants(rows,[1])=={1,2,3}


@pytest.mark.skipif(os.name!='nt',reason='Windows native inventory')
def test_native_inventory_matches_current_pid_parent_command_and_positive_memory():
    rows=dispatch.processes()
    current=next(r for r in rows if r['ProcessId']==os.getpid())
    assert current['ParentProcessId']==os.getppid()
    assert 'pytest' in current['CommandLine']
    assert current['WorkingSetSize']>0 and 'InspectionError' not in current
    with pytest.raises(ValueError,match='identity'):
        dispatch.stop_verified_main(os.getpid())


@pytest.mark.skipif(os.name!='nt',reason='Windows native command parser')
def test_worker_stop_identity_is_bound_to_exact_script_stage_cpu_and_partition(tmp_path):
    run=tmp_path/'run'
    args=['python.exe','-X','utf8',str(dispatch.SCRIPT),'--worker','--cpu','16',
          '--partition','h4_2018-10','--stage',str(run/'staging/h4_2018-10')]
    command=subprocess.list2cmdline(args)
    assert dispatch.is_owned_worker_command(command,run)
    assert not dispatch.is_owned_worker_command(command,tmp_path/'other_run')
    for before,after in [('16','24'),('h4_2018-10','h4_2019-01'),
                         (str(dispatch.SCRIPT),str(tmp_path/'parallel_explanation_runner.py'))]:
        changed=[after if value==before else value for value in args]
        assert not dispatch.is_owned_worker_command(subprocess.list2cmdline(changed),run)


@pytest.mark.skipif(os.name!='nt',reason='Windows job ownership')
def test_owned_job_cleans_descendants_when_inventory_fails(tmp_path,monkeypatch):
    import ctypes
    from ctypes import wintypes
    import time
    ready=tmp_path/'child_pid.txt'
    # Use an actual venv launcher plus a spawned child, matching production's
    # wrapper/native hierarchy. The child never participates in cleanup itself.
    code=("import subprocess,sys,time; from pathlib import Path; "
          "p=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']); "
          "Path(sys.argv[1]).write_text(str(p.pid)); time.sleep(120)")
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    job=dispatch.OwnedWorkerJob()
    handle=None
    try:
        process=job.spawn([sys.executable,'-c',code,str(ready)])
        deadline=time.monotonic()+15
        while not ready.exists() and time.monotonic()<deadline:
            assert process.poll() is None
            time.sleep(.05)
        assert ready.exists()
        handle=kernel.OpenProcess(0x100000,False,int(ready.read_text()))
        assert handle and kernel.WaitForSingleObject(handle,0)==258
        def broken_inventory():
            raise OSError('Injected native snapshot failure')
        monkeypatch.setattr(dispatch,'processes',broken_inventory)
        with pytest.raises(OSError,match='Injected native snapshot failure'):
            try:
                dispatch.processes()
            finally:
                job.close()
        assert process.poll() is not None
        assert kernel.WaitForSingleObject(handle,10000)==0
        # Unrelated test process survives; repeated cleanup is safe.
        assert os.getpid()>0
        job.close()
    finally:
        job.close()
        if handle:
            kernel.CloseHandle(handle)


def test_memory_guard_ignores_only_proven_exits_and_reports_live_failures():
    rows=[{'ProcessId':2,'ParentProcessId':1,'WorkingSetSize':2**20},
          {'ProcessId':3,'ParentProcessId':1,'WorkingSetSize':None,
           'InspectionError':'Process exited during query','ExitedDuringInspection':True}]
    assert dispatch.controlled_memory_mb(rows,[1])==1
    rows[1]['ExitedDuringInspection']=False
    with pytest.raises(RuntimeError,match='"process_id": 3'):
        dispatch.controlled_memory_mb(rows,[1])
    rows[1]['InspectionError']='OpenProcess failed: 5'
    with pytest.raises(RuntimeError,match='OpenProcess failed: 5'):
        dispatch.controlled_memory_mb(rows,[1])


def test_repaired_resume_requires_exact_prior_launcher_gate_run_and_sources(tmp_path):
    prior={'launcher_sha256':'prior-source','resource_gate_sha256':'prior-gate','source_hashes':{'math':'fixed'}}
    auth={'prior_launcher_sha256':'prior-source','prior_resource_gate_sha256':'prior-gate','run_root':str(tmp_path)}
    gate={'resume_authorization':auth}
    dispatch.validate_resume_identity(prior,gate,tmp_path,{'math':'fixed'})
    for key,value in [('prior_launcher_sha256','other-source'),('prior_resource_gate_sha256','other-gate'),('run_root',str(tmp_path/'other'))]:
        with pytest.raises(ValueError,match='authorization'):
            dispatch.validate_resume_identity(prior,{'resume_authorization':dict(auth,**{key:value})},tmp_path,{'math':'fixed'})
    with pytest.raises(ValueError,match='scientific'):
        dispatch.validate_resume_identity(prior,gate,tmp_path,{'math':'changed'})


@pytest.mark.skipif(os.name!='nt',reason='Windows real worker lifecycle')
def test_real_multiworker_publish_interrupt_and_resume_preserves_completed_bytes(tmp_path,monkeypatch):
    """Real coordinator/OS workers; synthetic outputs isolate control lifecycle."""
    import json
    from types import SimpleNamespace
    out,control=setup_dirs(tmp_path,monkeypatch)
    run=control/'run';run.mkdir()
    names=['h4_2018-09','h4_2018-10','h4_2018-11']
    monkeypatch.setattr(dispatch,'PARTITIONS',names)
    def fixture(folder):
        folder.mkdir(parents=True)
        (folder/'payload').write_bytes(b'fixed scientific fixture')
        (folder/'result.json').write_text(json.dumps({'status':'complete','payload_sha256':dispatch.digest(folder/'payload')}))
    fixture(out/names[0])
    def audit(folder):
        result=dispatch.load(folder/'result.json')
        assert result['status']=='complete' and result['payload_sha256']==dispatch.digest(folder/'payload')
        return {'status':'passed','partition':folder.name}
    monkeypatch.setattr(dispatch,'validate_saved_partition',audit)
    runner=SimpleNamespace(current_sources=lambda:{'math':'fixed'},require_adapter_review=lambda path:None)
    monkeypatch.setitem(sys.modules,'explanation_runner',runner)
    review=control/'review.json';review.write_text('{}')
    gate=control/'gate.json';gate.write_text(json.dumps({'peer_pids':[],'memory_limit_mb':24576}))
    monkeypatch.setattr(dispatch,'require_review',lambda:review)
    monkeypatch.setattr(dispatch,'validate_resource_gate',lambda *args:None)
    monkeypatch.setattr(dispatch,'affinity',lambda cpu=None:1<<24)
    monkeypatch.setattr(dispatch,'static_identity',lambda *args:{'source':'fixed'})
    (run/'dispatch_plan.json').write_text(json.dumps({'launcher_sha256':dispatch.digest(dispatch.SCRIPT),'source_hashes':{'math':'fixed'}}))
    real_spawn=dispatch.OwnedWorkerJob.spawn
    launched=[];resuming=False
    code=("import hashlib,json,sys,time; from pathlib import Path; "
          "folder=Path(sys.argv[1])/sys.argv[2]; folder.mkdir(parents=True); "
          "(folder/'partial').write_bytes(b'preserve partial work'); time.sleep(float(sys.argv[3])); "
          "(folder/'payload').write_bytes(b'fixed scientific fixture'); "
          "(folder/'result.json').write_text(json.dumps({'status':'complete','payload_sha256':hashlib.sha256((folder/'payload').read_bytes()).hexdigest()}))")
    def spawn_fixture(job,command,**kwargs):
        name=command[command.index('--partition')+1]
        stage=command[command.index('--stage')+1]
        delay=.1 if resuming or name==names[1] else 120
        process=real_spawn(job,[sys.executable,'-c',code,stage,name,str(delay)],**kwargs)
        launched.append((name,process))
        return process
    monkeypatch.setattr(dispatch.OwnedWorkerJob,'spawn',spawn_fixture)
    real_memory=dispatch.controlled_memory_mb
    def interrupt_after_publication(rows,roots):
        value=real_memory(rows,roots)
        if not resuming and (out/names[1]/'result.json').exists():
            assert any(name==names[2] and process.poll() is None for name,process in launched)
            raise RuntimeError('Injected interruption after first worker publication')
        return value
    monkeypatch.setattr(dispatch,'controlled_memory_mb',interrupt_after_publication)
    args=SimpleNamespace(resource_gate=gate,cpus=[16,17],resume_run=run,stop_main_pid=None,preserve_partition=names[0])
    with pytest.raises(RuntimeError,match='Injected interruption'):
        dispatch.coordinator(args)
    assert all(process.poll() is not None for _,process in launched)
    first_hashes={p.name:dispatch.digest(p) for p in (out/names[1]).iterdir()}
    partial=run/'staging'/names[2]/names[2]/'partial'
    assert partial.read_bytes()==b'preserve partial work'
    resuming=True
    dispatch.coordinator(args)
    assert len(launched)==3 and [name for name,_ in launched].count(names[1])==1
    assert {p.name:dispatch.digest(p) for p in (out/names[1]).iterdir()}==first_hashes
    assert all(audit(out/name)['status']=='passed' for name in names)
    archived=list((run/'interrupted_staging').glob('*/'+names[2]+'/partial'))
    assert len(archived)==1 and archived[0].read_bytes()==b'preserve partial work'
    assert dispatch.load(run/'dispatch_completed.json')['completed_partitions']==3

