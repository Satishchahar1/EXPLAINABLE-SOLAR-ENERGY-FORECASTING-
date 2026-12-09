"""Shared bounded execution and atomic evidence helpers for development runs."""
from __future__ import annotations
import contextlib
import hashlib
import json
import os
import platform
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
THREADS = 8
# Keep nested BLAS serial when a tree library has eight workers.
for _key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_key] = '1'
os.environ['OMP_NUM_THREADS'] = str(THREADS)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)

def memory_mb():
    if os.name == 'nt':
        import ctypes
        from ctypes import wintypes
        class Counters(ctypes.Structure):
            _fields_ = [('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)] + [(n,ctypes.c_size_t) for n in ('PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage','QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
        value= Counters(); value.cb=ctypes.sizeof(value)
        kernel=ctypes.WinDLL('kernel32',use_last_error=True)
        kernel.GetCurrentProcess.restype=wintypes.HANDLE
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(kernel.GetCurrentProcess(),ctypes.byref(value),value.cb):
            raise OSError(ctypes.get_last_error())
        return {'rss_mb':value.WorkingSetSize/2**20,'peak_rss_mb':value.PeakWorkingSetSize/2**20}
    import resource
    return {'peak_rss_mb':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024}

@contextlib.contextmanager
def model_slot(label='fit'):
    """OS-owned advisory lock, automatically released on a crashed process."""
    lock_path=ROOT/'evidence'/'model_execution.lock'
    lock_path.parent.mkdir(parents=True,exist_ok=True)
    with lock_path.open('a+b') as handle:
        if handle.tell()==0:
            handle.write(b'0');handle.flush()
        acquired=False
        while not acquired:
            handle.seek(0)
            try:
                if os.name=='nt':
                    import msvcrt
                    msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
                else:
                    import fcntl
                    fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                acquired=True
            except OSError:
                time.sleep(.25)
        try:
            if memory_mb().get('rss_mb',0)>16*1024:
                raise MemoryError('Research process exceeds 16 GB soft memory limit')
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=1,user_api='blas'):
                yield
        finally:
            handle.seek(0)
            if os.name=='nt':
                msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
            else:
                fcntl.flock(handle,fcntl.LOCK_UN)

def environment():
    import importlib.metadata
    return {'python':platform.python_version(),'platform':platform.platform(),
            'logical_cpus':os.cpu_count(),'model_workers':THREADS,'simultaneous_fits':1,
            'blas_threads':1,'memory_soft_limit_gb':16,
            'packages':{k:importlib.metadata.version(k) for k in ('numpy','pandas','scikit-learn','lightgbm','catboost','statsmodels','pvlib')},
            **memory_mb()}
