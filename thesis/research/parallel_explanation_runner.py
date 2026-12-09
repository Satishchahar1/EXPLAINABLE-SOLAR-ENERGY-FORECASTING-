"""Reviewed compute-only dispatch of disjoint, unchanged M08 partitions.

The only explanation module override is its model_slot binding. Each worker
holds a CPU lease exclusive within the explanation pool and a partition lease, has one-CPU OS affinity,
and calls the unchanged explain_one in its own staging root. This intentionally
replaces the serial global slot under an explicit resource amendment, retaining
the same numerical calls, saved model, seeds, inputs and source-bound plans.
Mutable control files remain outside the final explanation evidence folder.
"""
from __future__ import annotations
import argparse
import contextlib
import ctypes
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import uuid

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'evidence/development_explanations_v2'
CONTROL=ROOT/'evidence/development_explanation_parallel_20261013'
SCRIPT=Path(__file__).resolve()
AMENDMENT=ROOT/'protocol/Execution_Resource_Amendment_5_20261013.txt'
MONITOR=ROOT/'research/monitor_development_resources_v4.ps1'
PARTITIONS=[f'h{h}_{month}' for h in (4,12,96) for month in ('2018-09','2018-10','2018-11')]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_once(path, value):
    """Immutable control/evidence records; never replace an observed file."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('x',encoding='utf-8') as handle:
        json.dump(value,handle,indent=2,allow_nan=False)


def safe_path(root, path):
    root,path=Path(root).resolve(),Path(path).resolve()
    if path==root or not path.is_relative_to(root):
        raise ValueError('Target must be a strict child of the declared workspace directory')
    return path


@contextlib.contextmanager
def lease(path):
    """Nonblocking OS lease, automatically released on process exit."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('a+b') as handle:
        if handle.tell()==0:
            handle.write(b'0');handle.flush()
        handle.seek(0)
        if os.name=='nt':
            import msvcrt
            msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        else:
            import fcntl
            fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)


def affinity(cpu=None):
    if os.name!='nt':
        raise RuntimeError('This resource amendment is Windows-specific')
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.GetCurrentProcess.restype=wintypes.HANDLE
    kernel.SetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.c_size_t]
    kernel.GetProcessAffinityMask.argtypes=[wintypes.HANDLE,ctypes.POINTER(ctypes.c_size_t),ctypes.POINTER(ctypes.c_size_t)]
    handle=kernel.GetCurrentProcess()
    if cpu is not None:
        if not 0<=cpu<min(os.cpu_count() or 0,64):
            raise ValueError('CPU is outside the supported Windows processor group')
        if not kernel.SetProcessAffinityMask(handle,1<<cpu):
            raise OSError(ctypes.get_last_error())
    mask,system=ctypes.c_size_t(),ctypes.c_size_t()
    if not kernel.GetProcessAffinityMask(handle,ctypes.byref(mask),ctypes.byref(system)):
        raise OSError(ctypes.get_last_error())
    return mask.value


def processes():
    """Read-only native inventory; never launches PowerShell/WMI subprocesses.

    PROCESSENTRY32W and GetProcessMemoryInfo follow Microsoft Win32 layouts.
    ProcessCommandLineInformation (60) returns a caller-owned UNICODE_STRING
    buffer on the supported Windows host; validate its address before reading.
    Unsupported/access-denied processes remain visible with an inspection error,
    so a forbidden predecessor cannot disappear from the resource gate.
    """
    from ctypes import wintypes
    class Entry(ctypes.Structure):
        _fields_=[('dwSize',wintypes.DWORD),('cntUsage',wintypes.DWORD),
            ('th32ProcessID',wintypes.DWORD),('th32DefaultHeapID',ctypes.c_size_t),
            ('th32ModuleID',wintypes.DWORD),('cntThreads',wintypes.DWORD),
            ('th32ParentProcessID',wintypes.DWORD),('pcPriClassBase',wintypes.LONG),
            ('dwFlags',wintypes.DWORD),('szExeFile',wintypes.WCHAR*260)]
    class Memory(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[
            (name,ctypes.c_size_t) for name in ('PeakWorkingSetSize','WorkingSetSize',
             'QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage',
             'QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    class Unicode(ctypes.Structure):
        _fields_=[('Length',wintypes.USHORT),('MaximumLength',wintypes.USHORT),('Buffer',ctypes.c_void_p)]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.CreateToolhelp32Snapshot.argtypes=[wintypes.DWORD,wintypes.DWORD]
    kernel.CreateToolhelp32Snapshot.restype=wintypes.HANDLE
    kernel.Process32FirstW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)]
    kernel.Process32NextW.argtypes=[wintypes.HANDLE,ctypes.POINTER(Entry)]
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.K32GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Memory),wintypes.DWORD]
    native=ctypes.WinDLL('ntdll')
    native.NtQueryInformationProcess.argtypes=[wintypes.HANDLE,wintypes.ULONG,ctypes.c_void_p,
                                             wintypes.ULONG,ctypes.POINTER(wintypes.ULONG)]
    native.NtQueryInformationProcess.restype=wintypes.LONG
    snapshot=kernel.CreateToolhelp32Snapshot(2,0)
    if snapshot==ctypes.c_void_p(-1).value:
        raise OSError(ctypes.get_last_error())
    rows=[]
    try:
        entry=Entry();entry.dwSize=ctypes.sizeof(entry)
        available=kernel.Process32FirstW(snapshot,ctypes.byref(entry))
        while available:
            if entry.szExeFile.lower()=='python.exe':
                row={'ProcessId':int(entry.th32ProcessID),'ParentProcessId':int(entry.th32ParentProcessID),
                     'CommandLine':None,'WorkingSetSize':None}
                handle=kernel.OpenProcess(0x1000|0x100000,False,entry.th32ProcessID)
                if handle:
                    try:
                        size=wintypes.ULONG()
                        native.NtQueryInformationProcess(handle,60,None,0,ctypes.byref(size))
                        if not ctypes.sizeof(Unicode)<=size.value<=1048576:
                            raise ValueError('Native command-line buffer length invalid')
                        buffer=ctypes.create_string_buffer(size.value)
                        status=native.NtQueryInformationProcess(handle,60,buffer,size.value,ctypes.byref(size))
                        if status!=0:
                            raise OSError(f'Native command-line query status {status}')
                        value=ctypes.cast(buffer,ctypes.POINTER(Unicode)).contents
                        low=ctypes.addressof(buffer);high=low+ctypes.sizeof(buffer)
                        if value.Length%2 or not value.Buffer or not low<=value.Buffer<=value.Buffer+value.Length<=high:
                            raise ValueError('Native command-line buffer pointer invalid')
                        row['CommandLine']=ctypes.wstring_at(value.Buffer,value.Length//2)
                        memory=Memory();memory.cb=ctypes.sizeof(memory)
                        if not kernel.K32GetProcessMemoryInfo(handle,ctypes.byref(memory),memory.cb):
                            raise OSError(ctypes.get_last_error())
                        row['WorkingSetSize']=int(memory.WorkingSetSize)
                    except (OSError,ValueError) as exc:
                        row['InspectionError']=str(exc)
                        row['ExitedDuringInspection']=kernel.WaitForSingleObject(handle,0)==0
                        if row['ExitedDuringInspection']:
                            row['ExitObservation']='pinned_process_handle_signaled'
                    finally:
                        kernel.CloseHandle(handle)
                else:
                    error=ctypes.get_last_error()
                    row['InspectionError']=f'OpenProcess failed: {error}'
                    # Nonzero snapshot PID is no longer valid, not inaccessible.
                    row['ExitedDuringInspection']=error==87
                    if row['ExitedDuringInspection']:
                        row['ExitObservation']='nonzero_snapshot_pid_invalid_parameter_87'
                rows.append(row)
            available=kernel.Process32NextW(snapshot,ctypes.byref(entry))
        if ctypes.get_last_error()!=18:  # ERROR_NO_MORE_FILES is the normal end.
            raise OSError('Native process snapshot ended before normal enumeration completion')
    finally:
        kernel.CloseHandle(snapshot)
    return rows


def descendants(rows, roots):
    selected=set(roots)
    while True:
        found={int(r['ProcessId']) for r in rows if int(r['ParentProcessId']) in selected}
        if found<=selected:
            return selected
        selected.update(found)


def controlled_memory_mb(rows,roots):
    selected=descendants(rows,roots)
    live=[r for r in rows if int(r['ProcessId']) in selected and not r.get('ExitedDuringInspection',False)]
    failures=[{'process_id':r['ProcessId'],'detail':r['InspectionError']}
              for r in live if 'InspectionError' in r]
    if failures:
        raise RuntimeError('Live controlled process inspection failed: '+json.dumps(failures))
    return sum(int(r.get('WorkingSetSize') or 0) for r in live)/2**20


def validate_resource_gate(gate,cpus,rows,review_sha256):
    if (gate.get('status')!='authorized' or gate.get('launcher_sha256')!=digest(SCRIPT)
            or gate.get('resource_amendment_sha256')!=digest(AMENDMENT)
            or gate.get('monitor_sha256')!=digest(MONITOR)
            or gate.get('launcher_review_sha256')!=review_sha256
            or not cpus or len(set(cpus))!=len(cpus)
            or not set(cpus)<=set(range(16,24))
            or not set(cpus)<=set(gate.get('allowed_cpus',[]))
            or not 0<gate.get('memory_limit_mb',0)<=24576):
        raise ValueError('Resource authorization is absent, stale or outside its limits')
    live={int(r['ProcessId']) for r in rows if not r.get('ExitedDuringInspection',False)}
    if live & set(gate.get('forbidden_live_pids',[])):
        raise ValueError('A resource predecessor remains alive')


def require_review():
    path=CONTROL/'launcher_independent_review_20261013.json'
    review=load(path)
    if (review.get('status')!='passed' or review.get('launcher_sha256')!=digest(SCRIPT)
            or review.get('resource_amendment_sha256')!=digest(AMENDMENT)):
        raise ValueError('Independent launcher review is absent or stale')
    return path


def partition_identity(name):
    if name not in PARTITIONS:
        raise ValueError('Only the nine frozen development partitions are allowed')
    first,month=name.split('_',1)
    return int(first[1:]),month


def static_identity(gate_path,review_path):
    import explanation_runner as runner
    return {'launcher':digest(SCRIPT),'amendment':digest(AMENDMENT),
            'resource_monitor':digest(MONITOR),
            'gate':digest(gate_path),'review':digest(review_path),
            'saved_output_auditor':digest(ROOT/'research/audit_explanation_outputs.py'),
            'adapter_review':digest(OUT/'adapter_independent_review_20261013.json'),
            'implementation_sources':runner.current_sources()}


def validate_resume_identity(prior,gate,run_root,source_hashes):
    if prior['source_hashes']!=source_hashes:
        raise ValueError('Resume requires unchanged scientific source identities')
    if prior['launcher_sha256']==digest(SCRIPT):
        return
    authorization=gate.get('resume_authorization',{})
    if (authorization.get('prior_launcher_sha256')!=prior['launcher_sha256']
            or authorization.get('prior_resource_gate_sha256')!=prior['resource_gate_sha256']
            or Path(authorization.get('run_root','')).resolve()!=Path(run_root).resolve()):
        raise ValueError('Resume across a dispatcher repair requires exact root gate authorization')


def is_main_arguments(tokens):
    """Exact Python entrypoint/flags for the source-bound original run."""
    args=list(tokens[1:])
    if args[:2]==['-X','utf8']:
        args=args[2:]
    elif args[:1]==['-Xutf8']:
        args=args[1:]
    if len(args)!=2 or args[1]!='--run':
        return False
    candidate=Path(args[0])
    if not candidate.is_absolute():
        candidate=ROOT.parent/candidate
    return candidate.resolve()==(ROOT/'research/explanation_runner.py').resolve()


def command_tokens(command):
    if not command:
        return []
    shell=ctypes.WinDLL('shell32',use_last_error=True)
    shell.CommandLineToArgvW.argtypes=[ctypes.c_wchar_p,ctypes.POINTER(ctypes.c_int)]
    shell.CommandLineToArgvW.restype=ctypes.POINTER(ctypes.c_wchar_p)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.LocalFree.argtypes=[ctypes.c_void_p]
    count=ctypes.c_int()
    pointer=shell.CommandLineToArgvW(command,ctypes.byref(count))
    if not pointer:
        raise OSError(ctypes.get_last_error())
    try:
        return [pointer[i] for i in range(count.value)]
    finally:
        kernel.LocalFree(ctypes.cast(pointer,ctypes.c_void_p))


def is_main_command(command):
    return is_main_arguments(command_tokens(command))


def is_owned_worker_command(command,run_root):
    args=command_tokens(command)[1:]
    if args[:2]==['-X','utf8']:
        args=args[2:]
    elif args[:1]==['-Xutf8']:
        args=args[1:]
    if not args or Path(args[0]).resolve()!=SCRIPT or '--worker' not in args:
        return False
    try:
        stage=Path(args[args.index('--stage')+1]).resolve()
        cpu=int(args[args.index('--cpu')+1])
        partition=args[args.index('--partition')+1]
        return stage.is_relative_to(Path(run_root).resolve()) and cpu in range(16,24) and partition in PARTITIONS
    except (ValueError,IndexError):
        return False


@contextlib.contextmanager
def allocated_slot(cpu,label='fit',check_identity=None):
    """CPU leases are exclusive within this explanation pool, not SARIMA."""
    from research_runtime import memory_mb
    from threadpoolctl import threadpool_limits
    if affinity()!=1<<cpu:
        raise ValueError('Worker lost its one-CPU affinity')
    if check_identity is not None:
        check_identity()
    if memory_mb().get('rss_mb',0)>16*1024:
        raise MemoryError('Worker exceeds the original 16GB process guard')
    with threadpool_limits(limits=1,user_api='blas'):
        yield


def validate_saved_partition(folder):
    # Imported lazily after single-CPU affinity is established.
    from audit_explanation_outputs import audit_partition
    report=audit_partition(Path(folder))
    if report['status']!='passed':
        raise ValueError('Saved partition did not pass the existing full audit')
    return report


def publish_completed(staged, destination):
    staged=safe_path(CONTROL,staged)
    destination=safe_path(OUT,destination)
    if staged.name!=destination.name or destination.name not in PARTITIONS:
        raise ValueError('Publication identity differs from the dispatched partition')
    with lease(CONTROL/'leases'/f'{destination.name}.lock'):
        if destination.exists():
            raise FileExistsError('Publication never overwrites an existing target')
        report=validate_saved_partition(staged)
        staged.rename(destination)  # Same-volume atomic no-overwrite Windows rename.
    return report


def archive_incomplete(folder,run_root):
    folder=safe_path(OUT,folder)
    if folder.name not in PARTITIONS:
        raise ValueError('Only explicit partition directories may be archived')
    if (folder/'result.json').exists():
        raise ValueError('A published result must be validated, never moved as incomplete')
    target=safe_path(CONTROL,Path(run_root)/'interrupted'/(folder.name+'_'+uuid.uuid4().hex[:8]))
    target.parent.mkdir(parents=True,exist_ok=True)
    if target.exists():
        raise FileExistsError('Interrupted archive already exists')
    folder.rename(target)
    return target


def stop_verified_process(pid,predicate,reason):
    """Pin an OS handle before rechecking command identity; avoid PID reuse."""
    from ctypes import wintypes
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.TerminateProcess.argtypes=[wintypes.HANDLE,wintypes.UINT]
    kernel.WaitForSingleObject.argtypes=[wintypes.HANDLE,wintypes.DWORD]
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x0001|0x100000,False,pid)
    if not handle:
        raise ValueError('The designated original explanation process is not alive')
    try:
        row=next((r for r in processes() if int(r['ProcessId'])==pid),None)
        if row is None or not predicate(row.get('CommandLine')):
            raise ValueError('Refusing to stop a process without exact main-runner identity')
        if not kernel.TerminateProcess(handle,75):
            raise OSError(ctypes.get_last_error())
        if kernel.WaitForSingleObject(handle,10000)!=0:
            raise RuntimeError('Original explanation process has not ended')
        return {'process_id':pid,'command_line':row['CommandLine'],'exit_reason':reason}
    finally:
        kernel.CloseHandle(handle)


def stop_verified_main(pid):
    return stop_verified_process(pid,is_main_command,'completed-first-partition parallel handoff')


class OwnedWorkerJob:
    """OS ownership established before execution; cleanup needs no inventory.

    Children start suspended and join this non-inheritable job before resuming.
    Their descendants remain in the same job. Closing the coordinator's handle
    also kills all members if the coordinator itself exits unexpectedly.
    """
    def __init__(self):
        from ctypes import wintypes
        class Basic(ctypes.Structure):
            _fields_=[('PerProcessUserTimeLimit',ctypes.c_longlong),
                ('PerJobUserTimeLimit',ctypes.c_longlong),('LimitFlags',wintypes.DWORD),
                ('MinimumWorkingSetSize',ctypes.c_size_t),('MaximumWorkingSetSize',ctypes.c_size_t),
                ('ActiveProcessLimit',wintypes.DWORD),('Affinity',ctypes.c_size_t),
                ('PriorityClass',wintypes.DWORD),('SchedulingClass',wintypes.DWORD)]
        class Io(ctypes.Structure):
            _fields_=[(name,ctypes.c_ulonglong) for name in ('ReadOperationCount',
                'WriteOperationCount','OtherOperationCount','ReadTransferCount',
                'WriteTransferCount','OtherTransferCount')]
        class Extended(ctypes.Structure):
            _fields_=[('BasicLimitInformation',Basic),('IoInfo',Io)]+[
                (name,ctypes.c_size_t) for name in ('ProcessMemoryLimit','JobMemoryLimit',
                    'PeakProcessMemoryUsed','PeakJobMemoryUsed')]
        self.kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        self.kernel.CreateJobObjectW.argtypes=[ctypes.c_void_p,wintypes.LPCWSTR]
        self.kernel.CreateJobObjectW.restype=wintypes.HANDLE
        self.kernel.SetInformationJobObject.argtypes=[wintypes.HANDLE,ctypes.c_int,ctypes.c_void_p,wintypes.DWORD]
        self.kernel.AssignProcessToJobObject.argtypes=[wintypes.HANDLE,wintypes.HANDLE]
        self.kernel.TerminateJobObject.argtypes=[wintypes.HANDLE,wintypes.UINT]
        self.kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        self.native=ctypes.WinDLL('ntdll')
        self.native.NtResumeProcess.argtypes=[wintypes.HANDLE]
        self.native.NtResumeProcess.restype=wintypes.LONG
        self.children=[]
        self.handle=self.kernel.CreateJobObjectW(None,None)
        if not self.handle:
            raise OSError(ctypes.get_last_error())
        limits=Extended();limits.BasicLimitInformation.LimitFlags=0x2000  # KILL_ON_JOB_CLOSE
        if not self.kernel.SetInformationJobObject(self.handle,9,ctypes.byref(limits),ctypes.sizeof(limits)):
            error=ctypes.get_last_error()
            self.kernel.CloseHandle(self.handle);self.handle=None
            raise OSError(error)

    def spawn(self,command,**kwargs):
        # CREATE_SUSPENDED closes the spawn/assignment race for venv descendants.
        process=subprocess.Popen(command,creationflags=4,**kwargs)
        try:
            if not self.kernel.AssignProcessToJobObject(self.handle,int(process._handle)):
                raise OSError(ctypes.get_last_error())
            self.children.append(process)
            status=self.native.NtResumeProcess(int(process._handle))
            if status!=0:
                raise OSError(f'Cannot resume owned worker: native status {status}')
            return process
        except BaseException:
            # This exact Popen handle is still suspended if assignment failed.
            process.kill();process.wait(timeout=10)
            raise

    def close(self):
        if self.handle is None:
            return
        handle,self.handle=self.handle,None
        try:
            # Operates on an owned job handle, never a rediscovered PID.
            if not self.kernel.TerminateJobObject(handle,75):
                raise OSError(ctypes.get_last_error())
        finally:
            self.kernel.CloseHandle(handle)
        deadline=time.monotonic()+10
        for process in self.children:
            process.wait(timeout=max(.01,deadline-time.monotonic()))


def worker(args):
    affinity(args.cpu)
    h,month=partition_identity(args.partition)
    gate=load(args.resource_gate)
    review=require_review()
    validate_resource_gate(gate,[args.cpu],processes(),digest(review))
    import explanation_runner as runner
    runner.require_adapter_review(OUT)
    identity=static_identity(args.resource_gate,review)
    def check_identity():
        if static_identity(args.resource_gate,review)!=identity:
            raise ValueError('Worker source/review/resource identity changed during execution')
    stage=safe_path(CONTROL,args.stage)
    stage.mkdir(parents=True,exist_ok=False)
    folder=stage/args.partition
    folder.mkdir()
    original_slot=runner.model_slot
    with lease(CONTROL/'leases'/f'cpu_{args.cpu}.lock'), lease(CONTROL/'leases'/f'{args.partition}.lock'):
        frame=runner.build_features(h)
        choice,records,predictions,source_hashes=runner.read_tree_evidence(h,frame)
        family=choice['family']
        record=next(r for r in records[family] if r['fold']==month)
        threshold=runner.fit_ramp_thresholds(frame,runner.stamp(month+'-01')-h*runner.STEP)
        context={'launcher_sha256':digest(SCRIPT),'launcher_review_sha256':digest(review),
                 'resource_amendment_sha256':digest(AMENDMENT),
                 'resource_gate_sha256':digest(args.resource_gate),'process_id':os.getpid(),
                 'partition':args.partition,'cpu':args.cpu,'processor_affinity':affinity(),
                 'implementation_source_hashes':runner.current_sources(),'tree_evidence_hashes':source_hashes,
                 'only_module_override':'explanation_runner.model_slot -> CPU/partition lease exclusive among explanation workers, with original BLAS/process-memory bounds',
                 'configured_native_prediction_threads':8,'maximum_simultaneous_logical_cpus':1,
                 'staging_output_root':str(stage),'scientific_settings_changed':False,
                 'maximum_explained_rows':runner.MAX_EXPLAIN,'maximum_background_rows':runner.MAX_BACKGROUND,
                 'permutations':runner.PERMUTATIONS,'seed':runner.SEED,
                 'calibration_outcomes_read':False,'january_outcomes_read':False}
        save_once(folder/'execution_context.json',context)
        runner.model_slot=lambda label:allocated_slot(args.cpu,label,check_identity)
        try:
            runner.explain_one(h,family,record,frame,threshold,predictions[family],stage)
        finally:
            runner.model_slot=original_slot
        check_identity()
        report=validate_saved_partition(folder)
        save_once(stage/'worker_completed.json',report)
        print(json.dumps({'event':'worker_complete','partition':args.partition,'cpu':args.cpu,'report':report}),flush=True)


def coordinator(args):
    affinity(24)
    gate=load(args.resource_gate)
    review=require_review()
    validate_resource_gate(gate,args.cpus,processes(),digest(review))
    if not args.resume_run and gate.get('original_main_pid')!=args.stop_main_pid:
        raise ValueError('Resource gate does not authorize stopping this exact original main PID')
    import explanation_runner as runner
    runner.require_adapter_review(OUT)
    source_hashes=runner.current_sources()
    identity=static_identity(args.resource_gate,review)
    if args.resume_run:
        run_root=safe_path(CONTROL,args.resume_run)
        prior_plan=run_root/'dispatch_plan.json'
        old=load(prior_plan if prior_plan.exists() else run_root/'dispatch_preflight.json')
        validate_resume_identity(old,gate,run_root,source_hashes)
    else:
        run_root=CONTROL/('run_'+time.strftime('%Y%m%dT%H%M%S',time.gmtime())+'_'+uuid.uuid4().hex[:8])
        run_root.mkdir(parents=True,exist_ok=False)
    with lease(CONTROL/'controller.lock'):
        if not args.resume_run:
            save_once(run_root/'dispatch_preflight.json',{'status':'preflight_authorized',
                'launcher_sha256':digest(SCRIPT),'source_hashes':source_hashes,
                'original_main_pid':args.stop_main_pid,'resource_gate_sha256':digest(args.resource_gate),
                'resource_amendment_sha256':digest(AMENDMENT),'review_sha256':digest(review)})
        partition_identity(args.preserve_partition)
        first=OUT/args.preserve_partition
        if not args.resume_run:
            print(json.dumps({'event':'waiting_for_preserved_partition','partition':args.preserve_partition}),flush=True)
            while not (first/'result.json').exists():
                if static_identity(args.resource_gate,review)!=identity:
                    raise ValueError('Preflight source/review/resource identity changed')
                if not any(int(r['ProcessId'])==args.stop_main_pid for r in processes()):
                    raise RuntimeError('Original runner ended before its partition was published')
                time.sleep(5)
            initial_report=validate_saved_partition(first)
            save_once(run_root/'preserved_partition_verified.json',initial_report)
            stop_record=stop_verified_main(args.stop_main_pid)
            save_once(run_root/'original_runner_stopped.json',stop_record)
        else:
            if any(str(run_root) in (r.get('CommandLine') or '') and '--worker' in r['CommandLine'] for r in processes()):
                raise RuntimeError('Resume requires previously launched workers to finish or be stopped first')
            initial_report=validate_saved_partition(first)
            stop_record={'note':'Explicit resume; original runner must already be stopped'}
        # A process acquired after the stop is not silently treated as this run.
        for attempt in range(20):
            remaining=[r for r in processes() if is_main_command(r.get('CommandLine'))]
            if not remaining:
                break
            time.sleep(.5)
        else:
            raise RuntimeError('Another original main runner remains active')
        completed={args.preserve_partition:initial_report}
        pending=[]
        archived=[]
        for name in PARTITIONS:
            folder=OUT/name
            staged=run_root/'staging'/name/name
            if args.resume_run and not folder.exists() and (staged/'result.json').exists():
                publish_completed(staged,folder)
            if (folder/'result.json').exists():
                completed[name]=validate_saved_partition(folder)
            else:
                if folder.exists():
                    archived.append(str(archive_incomplete(folder,run_root)))
                stage=run_root/'staging'/name
                if stage.exists():
                    oldstage=safe_path(CONTROL,stage)
                    kept=safe_path(CONTROL,run_root/'interrupted_staging'/(name+'_'+uuid.uuid4().hex[:8]))
                    kept.parent.mkdir(parents=True,exist_ok=True)
                    oldstage.rename(kept)
                    archived.append(str(kept))
                pending.append(name)
        plan_path=run_root/('dispatch_resumed_'+uuid.uuid4().hex[:8]+'.json' if args.resume_run else 'dispatch_plan.json')
        save_once(plan_path,{'status':'authorized_and_started','launcher_sha256':digest(SCRIPT),
            'resource_amendment_sha256':digest(AMENDMENT),
            'review_sha256':digest(review),'resource_gate_sha256':digest(args.resource_gate),
            'source_hashes':source_hashes,'cpus':args.cpus,'preserved':list(completed),
            'pending':pending,'archived_incomplete':archived,'stopped_original_runner':stop_record})
        active={}
        logs=[]
        owned_job=OwnedWorkerJob()
        try:
            while pending or active:
                if static_identity(args.resource_gate,review)!=identity:
                    raise ValueError('Coordinator source/review/resource identity changed')
                for cpu in args.cpus:
                    if cpu in active or not pending:
                        continue
                    name=pending.pop(0)
                    stage=run_root/'staging'/name
                    log=(run_root/(name+'_'+uuid.uuid4().hex[:8]+'.log')).open('x',encoding='utf-8')
                    logs.append(log)
                    command=[sys.executable,'-X','utf8',str(SCRIPT),'--worker','--resource-gate',str(args.resource_gate),
                             '--cpu',str(cpu),'--partition',name,'--stage',str(stage)]
                    process=owned_job.spawn(command,stdout=log,stderr=subprocess.STDOUT)
                    active[cpu]={'process':process,'partition':name,'stage':stage,'log':log}
                    print(json.dumps({'event':'worker_started','partition':name,'cpu':cpu,'launcher_pid':process.pid}),flush=True)
                rows=processes()
                for row in rows:
                    if row.get('ExitedDuringInspection',False):
                        print(json.dumps({'event':'process_exit_observed','observation':row}),flush=True)
                rss=controlled_memory_mb(rows,list(gate.get('peer_pids',[]))+[os.getpid()])
                if rss>gate['memory_limit_mb']:
                    raise MemoryError(f'Combined controlled process RSS exceeds gate: {rss} MB')
                for cpu,item in list(active.items()):
                    code=item['process'].poll()
                    if code is None:
                        continue
                    item['log'].close()
                    if code!=0:
                        raise RuntimeError(f"Worker {item['partition']} failed with exit {code}; see {item['log'].name}")
                    report=publish_completed(item['stage']/item['partition'],OUT/item['partition'])
                    completed[item['partition']]=report
                    print(json.dumps({'event':'partition_published','partition':item['partition'],'report':report,'combined_rss_mb':rss}),flush=True)
                    del active[cpu]
                if active:
                    time.sleep(5)
            if runner.current_sources()!=source_hashes:
                raise ValueError('Original implementation changed during parallel dispatch')
            completion_path=run_root/'dispatch_completed.json'
            if completion_path.exists():
                completion_path=run_root/('dispatch_reverified_'+uuid.uuid4().hex[:8]+'.json')
            save_once(completion_path,{'status':'passed','partitions':completed,
                'required_partitions':9,'completed_partitions':len(completed),'source_hashes':source_hashes,
                'launcher_sha256':digest(SCRIPT),'resource_gate_sha256':digest(args.resource_gate),
                'resource_amendment_sha256':digest(AMENDMENT)})
            print(json.dumps({'event':'all_partitions_published','completed':len(completed),
                'next':'Run unchanged explanation_runner.py --run to assemble the final manifest, then full audit.'}),flush=True)
        finally:
            # This remains effective when process enumeration itself fails. The
            # job contains only processes launched here and their descendants.
            try:
                owned_job.close()
            finally:
                for log in logs:
                    if not log.closed:
                        log.close()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resource-gate',type=Path,required=True)
    parser.add_argument('--cpus',type=int,nargs='+')
    parser.add_argument('--stop-main-pid',type=int)
    parser.add_argument('--resume-run',type=Path,help='Reuse verified staged/final results after original runner was already stopped')
    parser.add_argument('--preserve-partition',default='h4_2018-09')
    parser.add_argument('--worker',action='store_true')
    parser.add_argument('--cpu',type=int)
    parser.add_argument('--partition')
    parser.add_argument('--stage',type=Path)
    args=parser.parse_args()
    if args.worker:
        if args.cpu is None or args.partition is None or args.stage is None:
            parser.error('Worker requires --cpu, --partition and --stage')
        worker(args)
    else:
        if not args.cpus or (args.stop_main_pid is None)==(args.resume_run is None):
            parser.error('Coordinator requires --cpus and exactly one of --stop-main-pid or --resume-run')
        coordinator(args)


if __name__=='__main__':
    main()
