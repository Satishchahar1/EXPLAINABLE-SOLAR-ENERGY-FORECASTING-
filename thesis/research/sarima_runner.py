"""Versioned, development-only SARIMA selection and causal multi-origin forecasts.

No calibration/test files are accepted. Parameters use strictly prior labels.
The batch forecast uses FILTERED states and never a smoothed state. A timestamp
at origin is assumed to be a completed, immediately available observation;
source interval-label/telemetry semantics remain unverified.
"""
from __future__ import annotations
import argparse
import contextlib
import concurrent.futures
import hashlib
import json
import multiprocessing
import os
import sys
import time
import warnings
from datetime import datetime, timezone
from pathlib import Path

from research_runtime import model_slot, atomic_json, sha, environment, memory_mb
# Each independent SARIMA process has one native/BLAS thread. See compute amendment.
for _key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[_key]='1'
import numpy as np
import pandas as pd
import statsmodels
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace import kalman_filter as kf
from development_baselines import load_audited_development, prepare_series

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'protocol'))
from temporal_rules import earliest_origin, assert_oof_provenance

PROTOCOL=ROOT/'protocol/protocol.json'
FROZEN=ROOT/'protocol/protocol_freeze_20261012.json'
AMENDMENT=ROOT/'protocol/Execution_Resource_Amendment_20261012.txt'
AUDIT=ROOT/'data_audit/intake_audit.json'
DATA=ROOT/'data/development/station01_aug_nov2018_grid.csv'
OUT=ROOT/'evidence/sarima'
ZONE='Asia/Shanghai'
DELTA=pd.Timedelta(minutes=15)
DEV_END=pd.Timestamp('2018-12-01',tz=ZONE)
CODE_VERSION='sarima-causal-v1'
MODEL_KWARGS=dict(trend='n',enforce_stationarity=True,enforce_invertibility=True,
                  simple_differencing=False)
PARALLEL_WORKER=False
WORKER_SERIES=None
EXPECTED_IMPLEMENTATION=None


@contextlib.contextmanager
def sarima_slot(label):
    if PARALLEL_WORKER:
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=1):yield
    else:
        with model_slot(label):yield

def read_frozen_protocol():
    frozen=json.loads(FROZEN.read_text(encoding='utf-8'))
    if sha(PROTOCOL)!=frozen['files']['protocol.json']['sha256']:
        raise ValueError('Protocol differs from frozen snapshot')
    p=json.loads(PROTOCOL.read_text(encoding='utf-8'))
    if p['search']['inner_validation_block_days']!=6 or len(p['sarima_candidates'])!=8:
        raise ValueError('Unexpected protocol; runner requires explicit review')
    return p

def read_development(path=DATA,audit_path=AUDIT):
    frame=load_audited_development(path,audit_path)
    series=prepare_series(frame,'date_time_local','power','MW')
    # Missing/invalid observations stay on the regular grid as NaN; never impute.
    valid=np.isfinite(series)&series.between(0,20)
    series=series.where(valid).asfreq('15min')
    expected=pd.date_range(pd.Timestamp('2018-08-01',tz=ZONE),DEV_END,freq='15min',inclusive='left')
    if not series.index.equals(expected):raise ValueError('Unexpected development grid')
    return series

def make_model(values, candidate):
    order, seasonal=candidate
    return SARIMAX(np.asarray(values,dtype=float),order=tuple(order),seasonal_order=tuple(seasonal),**MODEL_KWARGS)

def clean_json(value):
    if isinstance(value,dict):return {str(k):clean_json(v) for k,v in value.items()}
    if isinstance(value,(list,tuple,np.ndarray)):return [clean_json(x) for x in value]
    if isinstance(value,(np.integer,)):return int(value)
    if isinstance(value,(float,np.floating)):return float(value) if np.isfinite(value) else None
    if isinstance(value,np.bool_):return bool(value)
    return value

def fit_signature(series,cutoff,candidate,protocol_sha,data_sha):
    current=implementation_hashes()
    if EXPECTED_IMPLEMENTATION is not None and current!=EXPECTED_IMPLEMENTATION:
        raise ValueError('Implementation changed during run; refusing mixed-code evidence')
    return dict(code_version=CODE_VERSION,protocol_sha256=protocol_sha,input_sha256=data_sha,
                implementation_sha256=current,
                statsmodels=statsmodels.__version__,candidate=candidate,fit_cutoff_exclusive=cutoff.isoformat(),
                model_kwargs=MODEL_KWARGS,optimizer='lbfgs',attempt_maxiter=[200,500],
                train_start=series.index[0].isoformat())


def implementation_hashes():
    paths=[Path(__file__),Path(__file__).with_name('research_runtime.py'),
           Path(__file__).with_name('development_baselines.py'),ROOT/'protocol/temporal_rules.py',
           Path(__file__).with_name('feature_engine.py')]
    return {str(path.relative_to(ROOT)):sha(path) for path in paths}


def save_csv(path,frame):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    frame.to_csv(temp,index=False)
    temp.replace(path)

def fit_candidate(series,cutoff,candidate,candidate_id,protocol_sha,data_sha,output=OUT):
    if cutoff>DEV_END:raise ValueError('No fitting beyond development')
    train=series.loc[series.index<cutoff]
    if len(train)<7*96 or train.notna().sum()<7*96:
        raise ValueError('Less than seven valid training days')
    signature=fit_signature(series,cutoff,candidate,protocol_sha,data_sha)
    key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:24]
    path=output/'fit_cache'/f'{key}.json'
    if path.exists():
        record=json.loads(path.read_text(encoding='utf-8'))
        if record['signature']!=signature:raise ValueError('Cache signature mismatch')
        return record
    attempts=[]
    params=None
    start_params=None
    for maxiter in (200,500):
        began=time.perf_counter()
        with sarima_slot('SARIMA fitting'),warnings.catch_warnings(record=True) as caught:
            fit_started=time.perf_counter()
            warnings.simplefilter('always')
            try:
                mod=make_model(train.to_numpy(),candidate)
                result=mod.fit(start_params=start_params,method='lbfgs',maxiter=maxiter,
                               disp=False,cov_type='none',low_memory=True)
                is_finite=bool(np.isfinite(result.params).all() and np.isfinite(result.llf))
                converged=bool(result.mle_retvals.get('converged',False)) and is_finite
                attempt=dict(maxiter=maxiter,converged=converged,finite=is_finite,
                             optimizer=clean_json(result.mle_retvals),llf=clean_json(result.llf),
                             parameter_names=list(result.param_names),k_states=mod.k_states)
                if is_finite:start_params=np.array(result.params,copy=True)
                if converged:params=np.array(result.params,copy=True).tolist()
            except Exception as exc:
                attempt=dict(maxiter=maxiter,converged=False,error=f'{type(exc).__name__}: {exc}')
            attempt.update(elapsed_seconds=time.perf_counter()-began,
                           fitting_seconds=time.perf_counter()-fit_started,
                           lock_wait_seconds=fit_started-began,
                           warnings=[str(x.message) for x in caught],**memory_mb())
        attempts.append(attempt)
        # Record the first failed attempt even if the process is interrupted on retry.
        atomic_json(output/'fit_progress'/f'{key}.json',dict(cache_key=key,candidate_id=candidate_id,
                    fit_cutoff=cutoff.isoformat(),attempts=attempts,complete=params is not None))
        if params is not None:break
    record=dict(signature=signature,cache_key=key,candidate_id=candidate_id,params=params,
                status='converged' if params is not None else 'rejected',attempts=attempts,
                train_rows=len(train),finite_train_rows=int(train.notna().sum()),
                max_training_label=train.index[-1].isoformat())
    atomic_json(path,record)
    print(json.dumps({'event':'fit_complete','candidate':candidate_id,'cutoff':cutoff.isoformat(),
                      'status':record['status'],'elapsed':sum(a['elapsed_seconds'] for a in attempts)}),flush=True)
    return record


def worker_initialize(pid_list,implementation):
    global PARALLEL_WORKER,WORKER_SERIES,EXPECTED_IMPLEMENTATION
    PARALLEL_WORKER=True
    for name in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
        os.environ[name]='1'
    pid_list.append(os.getpid())
    EXPECTED_IMPLEMENTATION=implementation
    if implementation_hashes()!=implementation:raise ValueError('Code changed before worker initialization')
    read_frozen_protocol()
    WORKER_SERIES=read_development()


def worker_fit(job):
    cutoff,candidate,candidate_id,protocol_sha,data_sha,output=job
    record=fit_candidate(WORKER_SERIES,pd.Timestamp(cutoff),candidate,candidate_id,
                         protocol_sha,data_sha,Path(output))
    return dict(cache_key=record['cache_key'],status=record['status'],candidate_id=candidate_id,
                cutoff=cutoff,worker_pid=os.getpid(),elapsed=sum(a['elapsed_seconds'] for a in record['attempts']))


def process_rss_mb(pid):
    """Read a known owned/peer process's working set without a third-party package."""
    if os.name!='nt':
        try:return int(Path(f'/proc/{pid}/statm').read_text().split()[1])*os.sysconf('SC_PAGE_SIZE')/2**20
        except FileNotFoundError:return 0.
    import ctypes
    from ctypes import wintypes
    class Counters(ctypes.Structure):
        _fields_=[('cb',wintypes.DWORD),('PageFaultCount',wintypes.DWORD)]+[(n,ctypes.c_size_t) for n in (
            'PeakWorkingSetSize','WorkingSetSize','QuotaPeakPagedPoolUsage','QuotaPagedPoolUsage',
            'QuotaPeakNonPagedPoolUsage','QuotaNonPagedPoolUsage','PagefileUsage','PeakPagefileUsage')]
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
    kernel.OpenProcess.restype=wintypes.HANDLE
    kernel.CloseHandle.argtypes=[wintypes.HANDLE]
    handle=kernel.OpenProcess(0x1000|0x0010,False,int(pid))
    if not handle:
        # A completed process is no longer consuming memory. Access denial fails closed.
        if ctypes.get_last_error()==87:return 0.
        raise OSError(ctypes.get_last_error(),f'Cannot inspect research PID {pid}')
    try:
        value=Counters();value.cb=ctypes.sizeof(value)
        psapi=ctypes.WinDLL('psapi',use_last_error=True)
        psapi.GetProcessMemoryInfo.argtypes=[wintypes.HANDLE,ctypes.POINTER(Counters),wintypes.DWORD]
        if not psapi.GetProcessMemoryInfo(handle,ctypes.byref(value),value.cb):
            raise OSError(ctypes.get_last_error())
        return value.WorkingSetSize/2**20
    finally:kernel.CloseHandle(handle)


def planned_fit_jobs(series,p,horizons,mode,output):
    jobs={}
    for horizon in horizons:
        if mode=='honest':
            blocks=[block for month in ('2018-09-01','2018-10-01','2018-11-01')
                    for block in inner_blocks(pd.Timestamp(month,tz=ZONE),horizon,p)]
            # All candidates at monthly fold boundaries are also needed for final selection.
            cutoffs={start-horizon*DELTA for start,end in blocks}
            cutoffs.update(pd.Timestamp(month,tz=ZONE)-horizon*DELTA
                           for month in ('2018-09-01','2018-10-01','2018-11-01'))
        else:
            cutoffs={pd.Timestamp(month,tz=ZONE)-horizon*DELTA
                     for month in ('2018-09-01','2018-10-01','2018-11-01')}
        for cutoff in sorted(cutoffs):
            for idx,candidate in enumerate(p['sarima_candidates']):
                signature=fit_signature(series,cutoff,candidate,sha(PROTOCOL),sha(DATA))
                key=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()[:24]
                path=output/'fit_cache'/f'{key}.json'
                if path.exists():
                    if json.loads(path.read_text())['signature']!=signature:raise ValueError('Cache identity mismatch')
                    continue
                jobs[key]=(cutoff.isoformat(),candidate,idx,sha(PROTOCOL),sha(DATA),str(output))
    return list(jobs.values())


def precompute_fits(series,p,horizons,mode,output,workers=8,peer_pids=()):
    if not 1<=workers<=8:raise ValueError('Compute amendment permits at most eight SARIMA processes')
    jobs=planned_fit_jobs(series,p,horizons,mode,output)
    if not jobs:return
    ctx=multiprocessing.get_context('spawn')
    began=time.perf_counter();finished=[];peak=0.
    with ctx.Manager() as manager:
        worker_pids=manager.list()
        manager_pid=manager._process.pid  # Owned spawn manager; include its small working set.
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,mp_context=ctx,
                initializer=worker_initialize,initargs=(worker_pids,implementation_hashes())) as executor:
            futures={executor.submit(worker_fit,job):job for job in jobs}
            try:
                while futures:
                    done,_=concurrent.futures.wait(futures,timeout=2,return_when=concurrent.futures.FIRST_COMPLETED)
                    pids={os.getpid(),manager_pid,*list(worker_pids),*peer_pids}
                    rss={str(pid):process_rss_mb(pid) for pid in pids}
                    current=sum(rss.values());peak=max(peak,current)
                    if current>24*1024:raise MemoryError('Combined research working set exceeds compute amendment 24 GB cap')
                    for future in done:
                        futures.pop(future);finished.append(future.result())
                    atomic_json(output/'pool_progress.json',dict(mode=mode,queued_total=len(jobs),
                        completed=len(finished),pending=len(futures),elapsed_seconds=time.perf_counter()-began,
                        max_workers=workers,native_threads_per_worker=1,aggregate_rss_mb=current,
                        peak_aggregate_rss_mb=peak,process_rss_mb=rss,recent=finished[-8:]))
            except BaseException:
                # Python 3.13 has no public terminate_workers; terminate only owned children.
                for child in multiprocessing.active_children():
                    if child.pid in worker_pids:child.terminate()
                for future in futures:future.cancel()
                raise
    atomic_json(output/f'{mode}_precompute_completed.json',dict(complete=True,fits=finished,
        elapsed_seconds=time.perf_counter()-began,peak_aggregate_rss_mb=peak))

def batch_causal_means(values,candidate,params,origins,horizon):
    """E[y_(t+h)|y_0..y_t] = Z T^h a_(t|t), for this trend-free SARIMA.

    A forward Kalman filter contains one-sided states even when invoked over a
    whole prefix. Later observations cannot enter an earlier filtered column.
    Discard data after the latest requested origin before filtering.
    """
    origins=np.asarray(origins,dtype=int)
    if not len(origins) or np.any(origins<0):raise ValueError('Nonempty valid origins required')
    if horizon<1:raise ValueError('Positive horizon required')
    end=int(origins.max())+1
    values=np.asarray(values,dtype=float)[:end]
    if end>len(values):raise ValueError('Origin after available history')
    mod=make_model(values,candidate)
    # Preserve FILTERED MEANS only. Avoid O(n * k_states^2) covariance history.
    memory=(kf.MEMORY_NO_FORECAST|kf.MEMORY_NO_PREDICTED|kf.MEMORY_NO_FILTERED_COV|
            kf.MEMORY_NO_LIKELIHOOD|kf.MEMORY_NO_GAIN|kf.MEMORY_NO_SMOOTHING|
            kf.MEMORY_NO_STD_FORECAST)
    mod.ssm.set_conserve_memory(memory)
    result=mod.filter(np.asarray(params),cov_type='none')
    transition=np.asarray(result.filter_results.transition)
    design=np.asarray(result.filter_results.design)
    if transition.shape[-1]!=1 or design.shape[-1]!=1:
        raise ValueError('Batch method requires time-invariant SARIMA')
    if np.any(result.filter_results.state_intercept) or np.any(result.filter_results.obs_intercept):
        raise ValueError('Nonzero intercept unsupported; protocol requires trend n')
    projection=design[:,:,0] @ np.linalg.matrix_power(transition[:,:,0],horizon)
    states=np.asarray(result.filtered_state)[:,origins]
    predictions=(projection @ states).ravel()
    if not np.isfinite(predictions).all():raise ValueError('Nonfinite causal predictions')
    return predictions

def predict_block(series,block_start,block_end,horizon,fit_record,selection_max,
                  output=OUT,label='block',cohort=None):
    if fit_record['status']!='converged':raise ValueError('Rejected candidate has no forecasts')
    if block_end>DEV_END:raise ValueError('Development runner refuses December/January targets')
    targets=pd.date_range(block_start,block_end,freq='15min',inclusive='left')
    origins=targets-horizon*DELTA
    pos=series.index.get_indexer(origins)
    if np.any(pos<0):raise ValueError('Requested origin absent from development grid')
    max_train=pd.Timestamp(fit_record['max_training_label'])
    for origin,target in zip(origins,targets):
        assert_oof_provenance(origin.to_pydatetime(),target.to_pydatetime(),horizon,
                             max_train.to_pydatetime(),pd.Timestamp(selection_max).to_pydatetime())
    start=time.perf_counter()
    with model_slot('SARIMA filtering'):
        raw=batch_causal_means(series.to_numpy(),fit_record['signature']['candidate'],
                               fit_record['params'],pos,horizon)
    actual=series.reindex(targets).to_numpy()
    common=np.ones(len(targets),dtype=bool) if cohort is None else targets.isin(cohort)
    valid=common&np.isfinite(actual)&np.isfinite(raw)
    frame=pd.DataFrame(dict(target_time=targets,origin_time=origins,source_availability=origins,
        station='Station01',horizon_steps=horizon,y=actual,raw=raw,
        prediction=np.clip(raw,0,20),eligible=valid,predeclared_cohort=common,
        fit_label_max_time=max_train,selection_label_max_time=pd.Timestamp(selection_max),
        selected_candidate_id=fit_record['candidate_id'],fit_cache_key=fit_record['cache_key'],fold=label))
    metadata=dict(prediction_seconds=time.perf_counter()-start,rows=len(frame),eligible_rows=int(valid.sum()),
                  raw_clipped_count=int(np.count_nonzero(raw!=np.clip(raw,0,20))),
                  availability_assumption='completed observation at named timestamp; zero telemetry delay',
                  smoothing_used=False,**memory_mb())
    return frame,metadata

def block_score(frame):
    eligible=frame.loc[frame.eligible]
    if len(eligible)<3*96:raise ValueError('Fewer than three eligible validation days')
    error=eligible.prediction.to_numpy()-eligible.y.to_numpy()
    return dict(n=len(error),mae_mw=float(np.mean(abs(error))),rmse_mw=float(np.sqrt(np.mean(error**2))),
                mbe_mw=float(np.mean(error)),nmae_percent=float(np.mean(abs(error))/20*100))

def inner_blocks(outer_start,horizon,p):
    cutoff=pd.Timestamp(earliest_origin(outer_start.to_pydatetime(),horizon))
    days=p['search']['inner_validation_block_days']
    return [(cutoff-pd.Timedelta(days=days*i),cutoff-pd.Timedelta(days=days*(i-1))) for i in (3,2,1)]

def select_candidate(series,horizon,blocks,p,output=OUT,cohort=None):
    records=[]
    for idx,candidate in enumerate(p['sarima_candidates']):
        record=dict(candidate_id=idx,candidate=candidate,blocks=[],status='eligible')
        for block_start,block_end in blocks:
            cutoff=pd.Timestamp(earliest_origin(block_start.to_pydatetime(),horizon))
            fitted=fit_candidate(series,cutoff,candidate,idx,sha(PROTOCOL),sha(DATA),output)
            if fitted['status']!='converged':
                record['status']='rejected';record['blocks'].append(dict(fit_cache_key=fitted['cache_key'],status='nonconverged'));break
            try:
                prediction,meta=predict_block(series,block_start,block_end,horizon,fitted,
                           pd.Timestamp(fitted['max_training_label']),output,'selection',cohort)
                record['blocks'].append(dict(start=block_start.isoformat(),end=block_end.isoformat(),
                    fit_cache_key=fitted['cache_key'],scores=block_score(prediction),prediction=meta))
            except Exception as exc:
                record['status']='rejected';record['blocks'].append(dict(status='failed',error=f'{type(exc).__name__}: {exc}'));break
        if record['status']=='eligible':
            losses=[b['scores']['mae_mw'] for b in record['blocks']]
            record.update(mean_mae_mw=float(np.mean(losses)),std_mae_mw=float(np.std(losses)))
        records.append(record)
    eligible=[r for r in records if r['status']=='eligible']
    if not eligible:return None,records
    winner=min(eligible,key=lambda r:(r['mean_mae_mw'],r['std_mae_mw'],r['candidate_id']))
    return winner,records

def common_cohort(horizon):
    from feature_engine import build_features
    frame=build_features(horizon)
    if isinstance(frame,tuple):raise TypeError('Unexpected feature API; review schema instead of guessing')
    return frame.index


def update_honest_aggregate(output,identity):
    """A subset run must never erase other horizons or claim nine-fold completion."""
    manifests=[];frames=[];missing=[]
    for horizon in (4,12,96):
        manifest_path=output/f'h{horizon}_honest_manifest.json'
        if not manifest_path.exists():
            missing.append(horizon);continue
        manifest=json.loads(manifest_path.read_text())
        if manifest['identity']!=identity:
            raise ValueError('Existing horizon evidence has a different implementation or source')
        path=output/f'h{horizon}_honest_oof.csv'
        if sha(path)!=manifest['prediction_sha256']:
            raise ValueError('Existing horizon prediction hash mismatch')
        frame=pd.read_csv(path)
        expected=[f'honest_h{horizon}_2018{month}' for month in ('09','10','11')]
        if sorted(frame.fold.unique().tolist())!=expected or len(frame)!=8736:
            raise ValueError('Incomplete horizon cannot enter the completed aggregate')
        if frame.target_time.duplicated().any():raise ValueError('Duplicate horizon targets')
        manifests.append(manifest);frames.append(frame)
    combined=output/'honest_oof_predictions.csv'
    if frames:save_csv(combined,pd.concat(frames,ignore_index=True))
    atomic_json(output/'honest_completed.json',dict(complete=not missing,missing_horizons=missing,
        completed_horizons=[m['horizon'] for m in manifests],fold_count=sum(len(m['results']) for m in manifests),
        results=[r for m in manifests for r in m['results']],identity=identity,
        aggregate_sha256=sha(combined) if frames else None,**memory_mb()))

def run(pilot=False,mode='honest',horizons=(4,12,96),output=OUT,workers=8,peer_pids=()):
    global EXPECTED_IMPLEMENTATION
    EXPECTED_IMPLEMENTATION=implementation_hashes()
    p=read_frozen_protocol();series=read_development();output.mkdir(parents=True,exist_ok=True)
    run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run_kind='pilot' if pilot else mode
    run_path=output/'runs'/run_id
    identity=dict(protocol_sha256=sha(PROTOCOL),input_sha256=sha(DATA),implementation_sha256=implementation_hashes())
    env=environment()
    env['historical_shared_runtime_defaults']={name:env[name] for name in (
        'model_workers','simultaneous_fits','blas_threads','memory_soft_limit_gb')}
    env.update(simultaneous_fits=workers,memory_soft_limit_gb=24,model_workers=workers,blas_threads=1)
    env.update(sarima_workers=workers,sarima_native_threads_per_worker=1,
        maximum_combined_numerical_workers=16,aggregate_research_memory_limit_gb=24,
        execution_amendment_sha256=sha(AMENDMENT),peer_processes_in_memory_budget=list(peer_pids))
    atomic_json(run_path/'environment.json',env)
    guard=dict(**identity,mode=run_kind,horizons=list(horizons),december_or_january_values_parsed=False,
        execution_amendment=str(AMENDMENT),execution_amendment_sha256=sha(AMENDMENT),
        source='audited development grid only',information_assumption='zero telemetry delay; interval labels unverified')
    atomic_json(run_path/'run_guard.json',guard)
    atomic_json(output/f'{run_kind}_latest_run.json',dict(run_id=run_id,**guard))
    if pilot:
        first=pd.Timestamp('2018-09-01',tz=ZONE)
        block_start,block_end=inner_blocks(first,4,p)[0]
        cutoff=pd.Timestamp(earliest_origin(block_start.to_pydatetime(),4))
        print(json.dumps({'event':'pilot_started','candidate':0,'cutoff':cutoff.isoformat(),'rows':int((series.index<cutoff).sum())}),flush=True)
        record=fit_candidate(series,cutoff,p['sarima_candidates'][0],0,sha(PROTOCOL),sha(DATA),output)
        atomic_json(run_path/'timing_pilot.json',record)
        atomic_json(output/'timing_pilot_current.json',record)
        return
    precompute_fits(series,p,horizons,mode,output,workers,peer_pids)
    frames=[];summary=[]
    for horizon in horizons:
        horizon_frames=[]
        cohort=common_cohort(horizon)
        months=['2018-09-01','2018-10-01','2018-11-01'] if mode=='honest' else ['2018-12-01']
        for month in months:
            start=pd.Timestamp(month,tz=ZONE)
            cutoff=pd.Timestamp(earliest_origin(start.to_pydatetime(),horizon))
            label=f'{mode}_h{horizon}_{start:%Y%m}'
            if mode=='honest':blocks=inner_blocks(start,horizon,p)
            else:
                blocks=[(pd.Timestamp(m,tz=ZONE),min(pd.Timestamp(m,tz=ZONE)+pd.offsets.MonthBegin(1),cutoff))
                        for m in ['2018-09-01','2018-10-01','2018-11-01']]
            winner,search=select_candidate(series,horizon,blocks,p,output,cohort)
            atomic_json(output/f'{label}_selection.json',dict(blocks=[(a.isoformat(),b.isoformat()) for a,b in blocks],
                 winner=winner,candidates=search,scope='earlier inner validation' if mode=='honest' else 'retrospective pre-December monthly selection'))
            if winner is None:raise RuntimeError(f'All eight SARIMA candidates failed: {label}; benchmark incomplete')
            fitted=fit_candidate(series,cutoff,winner['candidate'],winner['candidate_id'],sha(PROTOCOL),sha(DATA),output)
            if fitted['status']!='converged':raise RuntimeError(f'Selected SARIMA final fit failed: {label}')
            item=dict(label=label,horizon_steps=horizon,winner=winner['candidate_id'],fit_cache_key=fitted['cache_key'])
            if mode=='honest':
                frame,meta=predict_block(series,start,start+pd.offsets.MonthBegin(1),horizon,fitted,
                                         cutoff-DELTA,output,label,cohort)
                save_csv(output/f'{label}_predictions.csv',frame)
                frames.append(frame);horizon_frames.append(frame);item.update(scores=block_score(frame),prediction=meta)
            else:
                item.update(note='Pre-December parameters frozen; no December/January predictions generated')
                atomic_json(output/f'final_selection_h{horizon}.json',dict(
                    selection=search,winner=winner,fitted=fitted,fit_cutoff_exclusive=cutoff.isoformat(),
                    selection_label_max_time=(cutoff-DELTA).isoformat(),scope=item['note']))
            summary.append(item)
            atomic_json(run_path/'progress.json',summary)
            atomic_json(output/f'{mode}_progress.json',dict(run_id=run_id,results=summary))
        if horizon_frames:
            horizon_path=output/f'h{horizon}_honest_oof.csv'
            save_csv(horizon_path,pd.concat(horizon_frames,ignore_index=True))
            atomic_json(output/f'h{horizon}_honest_manifest.json',dict(complete=True,horizon=horizon,
                identity=identity,run_id=run_id,prediction_sha256=sha(horizon_path),
                results=[r for r in summary if r['horizon_steps']==horizon]))
            update_honest_aggregate(output,identity)
        elif mode=='final':
            atomic_json(output/f'h{horizon}_final_manifest.json',dict(complete=True,horizon=horizon,
                identity=identity,run_id=run_id,selection_sha256=sha(output/f'final_selection_h{horizon}.json')))
    atomic_json(run_path/'completed.json',dict(requested_run_complete=True,mode=run_kind,
        requested_horizons=list(horizons),results=summary,identity=identity,**memory_mb()))

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--pilot',action='store_true');ap.add_argument('--mode',choices=['honest','final','both'],default='both')
    ap.add_argument('--workers',type=int,default=8);ap.add_argument('--peer-pids',type=int,nargs='*',default=[])
    ap.add_argument('--horizons',type=int,nargs='+',default=[4,12,96]);args=ap.parse_args()
    if not set(args.horizons)<={4,12,96}:raise ValueError('Unsupported horizon')
    for mode in (('honest','final') if args.mode=='both' and not args.pilot else (args.mode,)):
        run(args.pilot,mode,tuple(args.horizons),workers=args.workers,peer_pids=args.peer_pids)
