"""Auditable supplementary neural experiment; importing this module reads no data.

All numeric archive access is behind an explicit caller-controlled freeze gate.
TSMixer below is a scalar-horizon adaptation, not a Chen et al. replication.
"""
from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
from pathlib import Path
from typing import Any
import csv
import importlib
import json
import math
import os
import random
import sys
import time
import uuid
import zipfile

import numpy as np
import pandas as pd

ZONE = 'Asia/Shanghai'
STEP = pd.Timedelta(minutes=15)
HORIZONS = (4, 12, 96)
SEEDS = (1229674, 1229675, 1229676)
FAMILIES = ('ExtraTrees', 'LightGBM', 'CatBoost')
NEURALS = ('LSTM', 'TSMixer')
LMD_COLUMNS = ['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure',
               'lmd_winddirection','lmd_windspeed']
WEATHER_CHANNELS = ['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure',
                    'lmd_windspeed','lmd_winddirection_sin','lmd_winddirection_cos']
F1_COLUMNS = ['time_of_day_sin','time_of_day_cos','fractional_day_of_year_sin',
              'fractional_day_of_year_cos','solar_elevation_geometric',
              'solar_azimuth_sin','solar_azimuth_cos']
POWER_LAGS = (1, 2, 4, 8, 12, 24, 48, 96)
POWER_WINDOWS = (4, 12, 96)
WEATHER_LAGS = (1, 4, 12, 96)
WEATHER_WINDOWS = (4, 12)
THESIS = Path(__file__).resolve().parents[3]
EXTENSION = Path(__file__).resolve().parents[1]


def stamp(value):
    value = pd.Timestamp(value)
    return value.tz_localize(ZONE) if value.tzinfo is None else value.tz_convert(ZONE)


def file_hash(path):
    digest = sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def object_hash(value):
    return sha256(json.dumps(value, sort_keys=True, default=str, allow_nan=False).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def atomic_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, default=str, allow_nan=False), encoding='utf-8')
    os.replace(temp, path)


def atomic_csv(path, frame):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    frame.to_csv(temp, index=False, float_format='%.17g'); os.replace(temp, path)


def load_protocol(path):
    protocol = read_json(path)
    if not isinstance(protocol, dict):
        raise ValueError('Protocol must be a JSON object')
    return protocol


def validate_protocol(protocol):
    """Fail closed if a protocol setting differs from this versioned implementation.

    This implementation is intentionally prespecified, rather than a generic
    configurable experiment that could silently change a scientific choice.
    """
    required = {
        ('study','capacity_mw'):20, ('study','timezone'):ZONE, ('study','step_minutes'):15,
        ('study','horizons_steps'):[4,12,96], ('study','sequence_length'):96,
        ('study','development_start'):'2018-08-01',
        ('study','development_months'):['2018-09','2018-10','2018-11'],
        ('study','calibration_start'):'2018-12-01', ('study','evaluation_start'):'2019-02-01',
        ('study','evaluation_end_exclusive'):'2019-06-01',
        ('inputs','F2'):['power'], ('inputs','known_target_features'):F1_COLUMNS,
        ('inputs','nwp_enabled'):False, ('inputs','imputation'):False, ('inputs','power_target_scale'):20,
        ('models','LSTM','layers'):1, ('models','LSTM','widths'):[32,64],
        ('models','LSTM','unidirectional'):True, ('models','LSTM','head_width'):16,
        ('models','LSTM','head_dropout'):.1, ('models','TSMixer','blocks'):2,
        ('models','TSMixer','time_mixing'):[96,96], ('models','TSMixer','feature_widths'):[32,64],
        ('models','TSMixer','activation'):'ReLU', ('models','TSMixer','dropout'):.1,
        ('models','TSMixer','temporal_projection'):[96,1], ('models','TSMixer','head_width'):16,
        ('models','neural_stack_components'):False,
        ('selection','candidates_per_family_horizon'):8, ('selection','groups'):['F2','F3'],
        ('selection','widths'):[32,64], ('selection','learning_rates'):[.0003,.001],
        ('selection','seed'):SEEDS[0], ('selection','outer_months'):['2018-09','2018-10','2018-11'],
        ('selection','minimum_optimizer_rows'):672, ('selection','minimum_stopping_rows'):288,
        ('selection','minimum_stopping_days'):5, ('selection','tie_tolerance_mw'):1e-6,
        ('training','optimizer'):'Adam', ('training','weight_decay'):1e-4, ('training','batch_size'):128,
        ('training','gradient_clip_norm'):1., ('training','dtype'):'float32',
        ('training','mixed_precision'):False, ('training','loader_workers'):0,
        ('training','min_epochs'):20, ('training','max_epochs'):100, ('training','patience'):10,
        ('training','minimum_improvement_mw'):1e-5, ('training','restore_best_stopping_checkpoint'):True,
        ('training','final_seeds'):list(SEEDS), ('training','primary_seed'):SEEDS[0],
        ('training','shuffle_windows'):True, ('training','shuffle_timestamps_within_window'):False,
        ('evaluation','clip_predictions_mw'):[0,20], ('evaluation','bootstrap','replicates'):2000,
        ('evaluation','bootstrap','primary_block_days'):3, ('evaluation','bootstrap','sensitivity_block_days'):[1,7],
        ('evaluation','bootstrap','seed'):SEEDS[0], ('intervals','nominal_coverage'):.9,
        ('intervals','bounds_clip_mw'):[0,20], ('intervals','aci_extension'):False,
        ('intervals','neural_explanation_extension'):False, ('resources','cpu_threads'):8,
        ('resources','simultaneous_fits'):1, ('resources','ram_soft_limit_gb'):16,
        ('resources','gpu_memory_soft_limit_gb'):12, ('resources','deterministic_algorithms'):True,
        ('unseen_test_claim_allowed',):False, ('preserve_original_january',):True,
    }
    for keys, expected in required.items():
        actual=protocol
        for key in keys:
            if not isinstance(actual,dict) or key not in actual:
                raise ValueError('Missing protocol setting: '+'.'.join(keys))
            actual=actual[key]
        if actual!=expected:
            raise ValueError('Unsupported changed protocol setting '+'.'.join(keys)+': '+repr(actual))
    f3=['power']+WEATHER_CHANNELS[:5]+['wind_direction_sin','wind_direction_cos']
    if protocol['inputs']['F3']!=f3: raise ValueError('Unsupported F3 channels')
    if protocol.get('device') not in ('cpu','cuda'): raise ValueError('Frozen device must be CPU or CUDA')
    return {'checked_settings':len(required)+2,'protocol_content_sha256':object_hash(protocol)}


def verify_artifact_hashes(hashes, root=THESIS):
    if not isinstance(hashes, dict) or not hashes:
        raise ValueError('Nonempty frozen artifact hashes required')
    for name, expected in hashes.items():
        path = Path(name)
        if not path.is_absolute():
            path = Path(root) / path
        if not path.is_file() or file_hash(path) != expected:
            raise ValueError('Frozen artifact changed: ' + str(path))


def verify_later_freeze(path, protocol_path, *, allow_later_data=False):
    if not allow_later_data:
        raise ValueError('Later data access requires --allow-later-data')
    freeze = read_json(path)
    if freeze.get('status') != 'frozen_before_later_outcomes':
        raise ValueError('Require frozen_before_later_outcomes status')
    if freeze.get('protocol_sha256') != file_hash(protocol_path):
        raise ValueError('Protocol changed after freeze')
    verify_artifact_hashes(freeze.get('artifact_hashes'))
    return freeze


def validate_grid(frame):
    if not isinstance(frame.index, pd.DatetimeIndex) or str(frame.index.tz) != ZONE:
        raise ValueError('Asia/Shanghai timezone-aware observation grid required')
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Nonempty unique ordered observations required')
    if len(frame) > 1 and not np.all(frame.index[1:] - frame.index[:-1] == STEP):
        raise ValueError('Regular 15-minute grid required; preserve gaps as NaN')
    if not set(['power'] + LMD_COLUMNS).issubset(frame.columns):
        raise ValueError('Required power/local weather columns missing')


def clean_observations(frame):
    validate_grid(frame)
    result = frame[['power'] + LMD_COLUMNS].astype(float).replace([np.inf, -np.inf], np.nan).copy()
    result['power'] = result.power.where(result.power.between(0, 20))
    for column in ('lmd_totalirrad', 'lmd_diffuseirrad', 'lmd_windspeed'):
        result[column] = result[column].where(result[column] >= 0)
    result['lmd_pressure'] = result.lmd_pressure.where(result.lmd_pressure > 0)
    direction = result.pop('lmd_winddirection')
    direction = direction.where(direction.between(0, 360))
    result['lmd_winddirection_sin'] = np.sin(np.deg2rad(direction))
    result['lmd_winddirection_cos'] = np.cos(np.deg2rad(direction))
    return result[['power'] + WEATHER_CHANNELS]


def target_geometry(index):
    import pvlib
    day = (index.hour + index.minute / 60 + index.second / 3600) / 24
    year = (index.dayofyear - 1 + day) / np.where(index.is_leap_year, 366., 365.)
    solar = pvlib.solarposition.get_solarposition(index, latitude=38.18306,
        longitude=117.45722, altitude=0., pressure=101325., temperature=12., method='nrel_numpy')
    return pd.DataFrame({F1_COLUMNS[0]: np.sin(2*np.pi*day), F1_COLUMNS[1]: np.cos(2*np.pi*day),
        F1_COLUMNS[2]: np.sin(2*np.pi*year), F1_COLUMNS[3]: np.cos(2*np.pi*year),
        F1_COLUMNS[4]: solar.elevation.to_numpy(), F1_COLUMNS[5]: np.sin(np.deg2rad(solar.azimuth)),
        F1_COLUMNS[6]: np.cos(np.deg2rad(solar.azimuth))}, index=index)


@dataclass
class SampleSet:
    target_times: pd.DatetimeIndex
    origin_times: pd.DatetimeIndex
    source_positions: np.ndarray
    sequences: np.ndarray
    known: np.ndarray
    y: np.ndarray
    input_valid: np.ndarray
    target_valid: np.ndarray
    feature_set: str
    horizon: int
    observation_times: pd.DatetimeIndex

    def take(self, mask):
        mask = np.asarray(mask)
        return SampleSet(self.target_times[mask], self.origin_times[mask], self.source_positions[mask],
            self.sequences[mask], self.known[mask], self.y[mask], self.input_valid[mask],
            self.target_valid[mask], self.feature_set, self.horizon, self.observation_times)

    @property
    def eligible(self):
        return self.input_valid & self.target_valid


def make_samples(frame, horizon, feature_set, start=None, end=None, sequence_length=96, geometry=None):
    """All histories end at origin-15min; target validity never gates issuance."""
    if horizon not in HORIZONS or feature_set not in ('F2', 'F3') or sequence_length != 96:
        raise ValueError('Prespecified horizons, feature sets and sequence length required')
    cleaned = clean_observations(frame)
    positions = np.arange(len(frame))
    keep = np.ones(len(frame), bool)
    if start is not None: keep &= frame.index >= stamp(start)
    if end is not None: keep &= frame.index < stamp(end)
    targets = positions[keep]
    source = targets[:, None] - horizon - sequence_length + np.arange(sequence_length)[None, :]
    present = (source >= 0).all(axis=1)
    columns = ['power'] + (WEATHER_CHANNELS if feature_set == 'F3' else [])
    sequences = cleaned[columns].to_numpy()[np.maximum(source, 0)].astype(np.float32)
    sequences[~present] = np.nan
    geom = target_geometry(frame.index[keep]) if geometry is None else geometry.reindex(frame.index[keep])
    known = geom[F1_COLUMNS].to_numpy(dtype=np.float32)
    # Preserve source MW values for scoring; only optimization tensors use float32.
    y = cleaned.power.to_numpy(dtype=np.float64)[keep]
    input_valid = present & np.isfinite(sequences).all(axis=(1, 2)) & np.isfinite(known).all(axis=1)
    return SampleSet(frame.index[keep], frame.index[keep] - horizon*STEP, source,
        sequences, known, y, input_valid, np.isfinite(y), feature_set, horizon, frame.index)


def eligible_origins(samples):
    return samples.origin_times[samples.input_valid]


def training_cutoffs(outer_start, horizon):
    if horizon not in HORIZONS: raise ValueError('Unsupported horizon')
    outer = stamp(outer_start); cutoff = outer - horizon*STEP; stopping = cutoff - pd.Timedelta(days=7)
    return {'outer_start': outer, 'refit_end': cutoff, 'stop_start': stopping,
            'stop_end': cutoff, 'optimization_end': stopping-horizon*STEP}


@dataclass
class Standardizer:
    mean: np.ndarray
    scale: np.ndarray
    unique_training_observations: int
    max_source_time: str

    @classmethod
    def fit(cls, samples):
        if not len(samples.y) or not samples.eligible.all():
            raise ValueError('Standardizer requires nonempty eligible training rows')
        positions = samples.source_positions.ravel()
        _, first = np.unique(positions, return_index=True)
        values = samples.sequences.reshape(-1, samples.sequences.shape[-1])[first].astype(np.float64)
        mean = np.zeros(values.shape[1]); scale = np.ones(values.shape[1]); scale[0] = 20.
        if values.shape[1] > 1:
            mean[1:] = values[:, 1:].mean(axis=0)
            scale[1:] = values[:, 1:].std(axis=0, ddof=0)
            scale[1:][scale[1:] == 0] = 1.
        return cls(mean, scale, len(first), samples.observation_times[int(positions.max())].isoformat())

    def transform(self, sequences):
        return ((np.asarray(sequences) - self.mean) / self.scale).astype(np.float32)

    def to_dict(self):
        return {'mean': self.mean.tolist(), 'scale': self.scale.tolist(),
                'unique_training_observations': self.unique_training_observations,
                'max_source_time': self.max_source_time}

    @classmethod
    def from_dict(cls, value):
        return cls(np.array(value['mean']), np.array(value['scale']),
                   value['unique_training_observations'], value['max_source_time'])


def _torch():
    import torch
    return torch


def LSTMForecaster(channels=1, width=32, sequence_length=96):
    torch = _torch(); nn = torch.nn
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.recurrent = nn.LSTM(channels, width, num_layers=1, batch_first=True)
            self.head = nn.Sequential(nn.Linear(width+7,16), nn.ReLU(), nn.Dropout(.1), nn.Linear(16,1))
        def forward(self, sequence, known):
            history, _ = self.recurrent(sequence)
            return self.head(torch.cat((history[:,-1,:], known), dim=1)).squeeze(-1)
    return Model()


def TSMixerForecaster(channels=1, width=32, sequence_length=96):
    """Two residual blocks, time/channel LayerNorm, shared time projection."""
    torch = _torch(); nn = torch.nn
    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.time_norm = nn.LayerNorm(sequence_length)
            self.time_mix = nn.Sequential(nn.Linear(sequence_length,sequence_length), nn.ReLU(), nn.Dropout(.1))
            self.feature_norm = nn.LayerNorm(channels)
            self.feature_mix = nn.Sequential(nn.Linear(channels,width),nn.ReLU(),nn.Dropout(.1),
                                             nn.Linear(width,channels),nn.Dropout(.1))
        def forward(self, x):
            x = x + self.time_mix(self.time_norm(x.transpose(1,2))).transpose(1,2)
            return x + self.feature_mix(self.feature_norm(x))
    class Model(nn.Module):
        def __init__(self):
            super().__init__(); self.blocks = nn.Sequential(Block(),Block())
            self.time_projection = nn.Linear(sequence_length,1)
            self.head = nn.Sequential(nn.Linear(channels+7,16),nn.ReLU(),nn.Dropout(.1),nn.Linear(16,1))
        def forward(self, sequence, known):
            history = self.time_projection(self.blocks(sequence).transpose(1,2)).squeeze(-1)
            return self.head(torch.cat((history,known),dim=1)).squeeze(-1)
    return Model()


def make_model(family, feature_set, width):
    channels = 1 if feature_set == 'F2' else 8
    if family == 'LSTM': return LSTMForecaster(channels, width)
    if family == 'TSMixer': return TSMixerForecaster(channels, width)
    raise ValueError('Unknown neural family')


def candidate_grid():
    return [{'candidate_id': f'{group}_w{width}_lr{lr:g}', 'feature_set': group, 'width': width, 'lr': lr}
        for group in ('F2','F3') for width in (32,64) for lr in (.0003,.001)]


def choose_candidate(records):
    good = [r for r in records if r.get('status') == 'complete' and len(r.get('folds', [])) == 3
            and np.isfinite(r.get('mean_mae', np.nan))]
    if len(good) != 8: raise ValueError('All eight candidates and three folds required before selection')
    best = min(r['mean_mae'] for r in good)
    tied = [r for r in good if r['mean_mae'] <= best+1e-6]
    return min(tied, key=lambda r: (r['parameters'], r['median_epochs'], r['candidate_id']))


def resource_snapshot():
    import psutil
    process = psutil.Process()
    return {'rss_mb':process.memory_info().rss/2**20, 'cpu_threads':process.num_threads(),
            'pid':os.getpid()}


def configure_runtime(seed, device='cpu'):
    # Called explicitly at fit time, never at import.
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    torch = _torch()
    try: torch.set_num_interop_threads(1)
    except RuntimeError: pass
    import psutil
    proc=psutil.Process()
    threads=min(8,max(1,math.floor(.8*(os.cpu_count() or 1))))
    if hasattr(proc,'cpu_affinity'):
        allowed=proc.cpu_affinity()
        threads=min(threads,len(allowed)); proc.cpu_affinity(allowed[:threads])
    torch.set_num_threads(threads)
    if device == 'cuda' and not torch.cuda.is_available(): raise RuntimeError('Frozen CUDA unavailable')
    if device == 'cuda': torch.cuda.reset_peak_memory_stats()
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    if hasattr(torch.backends, 'cuda'): torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False


def predict_model(model, samples, standardizer, device='cpu', batch_size=128):
    torch = _torch(); result = np.full(len(samples.y), np.nan, dtype=float)
    indices = np.flatnonzero(samples.input_valid)
    model.eval()
    with torch.no_grad():
        for begin in range(0,len(indices),batch_size):
            chosen=indices[begin:begin+batch_size]
            x=torch.as_tensor(standardizer.transform(samples.sequences[chosen]),device=device)
            known=torch.as_tensor(samples.known[chosen],dtype=torch.float32,device=device)
            result[chosen]=model(x,known).cpu().numpy().astype(float)*20.
    if not np.isfinite(result[indices]).all(): raise ValueError('Nonfinite neural issuance')
    return result


def fit_model(train, config, family, seed, device='cpu', stopping=None, fixed_epochs=None,
              checkpoint=None, signature=None, max_epochs=100, min_epochs=20, patience=10):
    """Atomic per-epoch restart including optimizer and random generator state."""
    if not 1<=min_epochs<=max_epochs<=100 or not 1<=patience<=100:
        raise ValueError('Epoch limits must satisfy 1<=minimum<=maximum<=100 and positive patience')
    if not train.eligible.all() or len(train.y)<672: raise ValueError('Need 672 eligible optimization rows')
    if stopping is not None and (not stopping.eligible.all() or len(stopping.y)<288 or
                                stopping.target_times.normalize().nunique()<5):
        raise ValueError('Need 288 stopping rows across five days')
    if stopping is not None and train.target_times.max()>=stopping.origin_times.min():
        raise ValueError('Optimization labels must precede first stopping origin')
    if fixed_epochs is None and stopping is None: raise ValueError('Stopping data or fixed epoch count required')
    if fixed_epochs is not None and not 1<=fixed_epochs<=100: raise ValueError('Invalid fixed epoch count')
    configure_runtime(seed,device); torch=_torch(); tick=time.perf_counter()
    scaler=Standardizer.fit(train); model=make_model(family,config['feature_set'],config['width']).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],weight_decay=1e-4)
    x=torch.as_tensor(scaler.transform(train.sequences),device=device)
    known=torch.as_tensor(train.known,dtype=torch.float32,device=device)
    y=torch.as_tensor(train.y/20.,dtype=torch.float32,device=device)
    start=0; history=[]; best=float('inf'); best_epoch=0; best_state=None; stale=0; prior_seconds=0.
    checkpoint=Path(checkpoint) if checkpoint else None
    if checkpoint is not None and checkpoint.exists():
        saved=torch.load(checkpoint,map_location=device,weights_only=False)
        if saved['signature']!=signature: raise ValueError('Checkpoint signature differs; new output folder required')
        model.load_state_dict(saved['model']); optimizer.load_state_dict(saved['optimizer'])
        start=saved['epoch']; history=saved['history']; best=saved['best']; best_epoch=saved['best_epoch']
        prior_seconds=float(saved.get('elapsed_seconds',0.))
        best_state=saved['best_state']; stale=saved['stale']; torch.set_rng_state(saved['torch_rng'].cpu())
        np.random.set_state(saved['numpy_rng']); random.setstate(saved['python_rng'])
        if device=='cuda': torch.cuda.set_rng_state_all([state.cpu() for state in saved['cuda_rng']])
    epochs=fixed_epochs or max_epochs
    for epoch in range(start,epochs):
        if fixed_epochs is None and epoch>=min_epochs and stale>=patience: break
        model.train(); order=torch.randperm(len(y),device=device); loss_sum=0.
        for begin in range(0,len(y),128):
            chosen=order[begin:begin+128]; optimizer.zero_grad(set_to_none=True)
            loss=torch.nn.functional.mse_loss(model(x[chosen],known[chosen]),y[chosen])
            if not torch.isfinite(loss): raise ValueError('Nonfinite training loss')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),1.); optimizer.step()
            loss_sum+=loss.item()*len(chosen)
        score=None
        if stopping is not None:
            raw=predict_model(model,stopping,scaler,device)
            score=float(np.mean(np.abs(raw-stopping.y)))
            if score < best-1e-5:
                best=score; best_epoch=epoch+1; stale=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else: stale+=1
        history.append({'epoch':epoch+1,'train_mse_normalized':loss_sum/len(y),'stopping_mae_mw_raw':score})
        resources=resource_snapshot()
        if resources['rss_mb']>16*1024: raise MemoryError('Neural process exceeds 16 GB RSS')
        if device=='cuda' and torch.cuda.max_memory_allocated()>12*1024**3:
            raise MemoryError('Neural process exceeds 12 GB CUDA allocation')
        if checkpoint is not None:
            checkpoint.parent.mkdir(parents=True,exist_ok=True)
            temp=checkpoint.with_suffix('.tmp')
            torch.save({'signature':signature,'model':model.state_dict(),'optimizer':optimizer.state_dict(),
                'epoch':epoch+1,'history':history,'best':best,'best_epoch':best_epoch,'best_state':best_state,
                'stale':stale,'torch_rng':torch.get_rng_state(),'numpy_rng':np.random.get_state(),
                'elapsed_seconds':prior_seconds+time.perf_counter()-tick,
                'python_rng':random.getstate(),'cuda_rng':torch.cuda.get_rng_state_all() if device=='cuda' else None},temp)
            os.replace(temp,checkpoint)
        print(json.dumps({'event':'epoch','family':family,'candidate':config['candidate_id'],
            'seed':seed,'epoch':epoch+1,'stopping_mae_mw_raw':score,'elapsed_seconds':time.perf_counter()-tick}),flush=True)
    if stopping is not None:
        if best_state is None: raise ValueError('No finite stopping epoch')
        model.load_state_dict(best_state)
    else: best_epoch=fixed_epochs
    return model,scaler,{'best_epoch':best_epoch,'epochs_run':len(history),'history':history,
        'parameters':sum(p.numel() for p in model.parameters()),'seed':seed,'device':device,
        'fit_rows':len(train.y),'fit_label_max_time':train.target_times.max().isoformat(),
        'fit_seconds':prior_seconds+time.perf_counter()-tick,'resumed_from_epoch':start,
        'standardizer':scaler.to_dict(),**resource_snapshot()}


def point_metrics(y, pred):
    y=np.asarray(y,float); pred=np.asarray(pred,float)
    if y.shape!=pred.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(pred).all():
        raise ValueError('Nonempty finite paired vectors required')
    error=pred-y
    return {'n':len(y),'mae_mw':float(np.abs(error).mean()),'rmse_mw':float(np.sqrt(np.square(error).mean())),
            'mbe_mw':float(error.mean()),'nmae_percent_capacity':float(5*np.abs(error).mean())}


def conformal_rank(n,alpha=.1):
    if not isinstance(n,(int,np.integer)) or n<1 or not 0<alpha<1:
        raise ValueError('Positive calibration count and valid alpha required')
    return int((Decimal(int(n)+1)*(Decimal(1)-Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))


def conformal_radius(scores, alpha=.1):
    scores=np.asarray(scores,float)
    if scores.ndim!=1 or not len(scores) or not np.isfinite(scores).all() or np.any(scores<0) or not 0<alpha<1:
        raise ValueError('Finite nonnegative scores and 0<alpha<1 required')
    rank=conformal_rank(len(scores),alpha)
    if rank>len(scores): return float('inf')
    return float(np.partition(scores,rank-1)[rank-1])


def interval_bounds(prediction, radius):
    if np.isnan(radius) or radius<0: raise ValueError('Nonnegative radius required')
    prediction=np.asarray(prediction,float)
    if not np.isfinite(prediction).all(): raise ValueError('Finite predictions required')
    point=np.clip(prediction,0,20)
    return np.clip(point-radius,0,20),np.clip(point+radius,0,20)


def interval_metrics(y,lower,upper,alpha=.1):
    y=np.asarray(y,float); lower=np.asarray(lower,float); upper=np.asarray(upper,float)
    if not 0<alpha<1 or not y.size or y.shape!=lower.shape or y.shape!=upper.shape or not np.isfinite([y,lower,upper]).all() or np.any(lower>upper):
        raise ValueError('Invalid interval vectors')
    width=upper-lower; coverage=(lower<=y)&(y<=upper)
    score=width+2/alpha*(np.maximum(lower-y,0)+np.maximum(y-upper,0))
    return {'n':len(y),'picp':float(coverage.mean()),'coverage_gap':float(coverage.mean()-(1-alpha)),
            'mpiw_mw':float(width.mean()),'interval_score_mw':float(score.mean())}


def paired_block_bootstrap(times,y,candidate,comparator,block_days=3,replicates=2000,seed=SEEDS[0]):
    times=pd.DatetimeIndex(times)
    if times.tz is None or not times.is_unique or not times.is_monotonic_increasing:
        raise ValueError('Unique ordered aware target times required')
    if block_days not in (1,3,7) or replicates!=2000: raise ValueError('Prespecified bootstrap only')
    y=np.asarray(y,float); a=np.asarray(candidate,float); b=np.asarray(comparator,float)
    point_metrics(y,a); point_metrics(y,b)
    if len(times)!=len(y): raise ValueError('Time length differs')
    days=times.normalize(); unique=days.unique().sort_values()
    starts=[i for i in range(len(unique)-block_days+1)
        if all(unique[j+1]-unique[j]==pd.Timedelta(days=1) for j in range(i,i+block_days-1))]
    if len(unique)<10 or len(starts)<5: raise ValueError('Insufficient eligible days/blocks')
    groups=[np.flatnonzero(days==day) for day in unique]
    # Daily sufficient statistics keep exactly the same paired sampled rows without materializing large matrices.
    sums=np.array([[len(g),np.abs(a[g]-y[g]).sum(),np.abs(b[g]-y[g]).sum(),
                    np.square(a[g]-y[g]).sum(),np.square(b[g]-y[g]).sum()] for g in groups])
    rng=np.random.default_rng(seed)
    selected=rng.choice(starts,size=(replicates,math.ceil(len(unique)/block_days)),replace=True)
    indices=(selected[:,:,None]+np.arange(block_days)).reshape(replicates,-1)[:,:len(unique)]
    totals=sums[indices].sum(axis=1)
    mae=(totals[:,1]-totals[:,2])/totals[:,0]
    rmse=np.sqrt(totals[:,3]/totals[:,0])-np.sqrt(totals[:,4]/totals[:,0])
    observed_mae=float(np.abs(a-y).mean()-np.abs(b-y).mean())
    observed_rmse=float(np.sqrt(np.square(a-y).mean())-np.sqrt(np.square(b-y).mean()))
    return {'replicates':replicates,'block_days':block_days,'eligible_days':len(unique),'eligible_blocks':len(starts),
        'seed':seed,'mae_difference_mw':observed_mae,'mae_ci95_mw':np.quantile(mae,[.025,.975]).tolist(),
        'rmse_difference_mw':observed_rmse,'rmse_ci95_mw':np.quantile(rmse,[.025,.975]).tolist(),
        'direction':'candidate minus comparator; negative favors candidate'}


def read_development(path=None,expected_hash=None):
    path=Path(path or THESIS/'data/development/station01_aug_nov2018_grid.csv')
    expected_hash=expected_hash or 'd4f1ee99717fe4d0532f9b22591bdce37c4fb581588c415f1bf1bb3556f01db4'
    if file_hash(path)!=expected_hash: raise ValueError('Development source changed')
    frame=pd.read_csv(path,usecols=['date_time_utc','date_time_local','power']+LMD_COLUMNS)
    utc=pd.DatetimeIndex(pd.to_datetime(frame.pop('date_time_utc'),utc=True))
    local=pd.DatetimeIndex(pd.to_datetime(frame.pop('date_time_local'),utc=True)).tz_convert(ZONE)
    if not utc.equals(local.tz_convert('UTC')): raise ValueError('UTC/local timestamps differ')
    frame.index=local.rename('observation_time'); validate_grid(frame)
    expected=pd.date_range(stamp('2018-08-01'),stamp('2018-12-01'),freq=STEP,inclusive='left')
    if not frame.index.equals(expected): raise ValueError('Development must equal August-November grid')
    return frame


def parse_archive_window(stream,begin,end):
    """Timestamp gate precedes numeric parsing; NWP values are never parsed."""
    begin=stamp(begin); end=stamp(end)
    iterator=iter(stream); header=next(csv.reader([next(iterator).decode('utf-8-sig').strip()]))
    required=['power']+LMD_COLUMNS
    if header[0]!='date_time' or not set(required).issubset(header): raise ValueError('Archive schema differs')
    offsets=[header.index(c) for c in required]; selected={}; conflicts=set(); duplicates=0; malformed=[]
    for raw in iterator:
        if not raw.strip(): continue
        timestamp=pd.Timestamp(raw.split(b',',1)[0].decode('ascii'),tz='UTC').tz_convert(ZONE)
        if not begin<=timestamp<end: continue
        if timestamp.minute%15 or timestamp.second or timestamp.microsecond: raise ValueError('Off-grid observation')
        if timestamp in selected:
            if selected[timestamp]==raw: duplicates+=1
            else: conflicts.add(timestamp)
        else: selected[timestamp]=raw
    values={}
    for timestamp,raw in selected.items():
        if timestamp in conflicts: continue
        cells=raw.strip().split(b',')
        if len(cells)!=len(header): malformed.append(timestamp.isoformat()); continue
        row=[]
        for offset in offsets:
            try: value=float(cells[offset])
            except ValueError: value=float('nan')
            row.append(value if np.isfinite(value) else float('nan'))
        values[timestamp]=row
    index=pd.date_range(begin,end,freq=STEP,inclusive='left',name='observation_time')
    frame=pd.DataFrame.from_dict(values,orient='index',columns=required).reindex(index)
    return frame,{'grid_rows':len(index),'missing_rows':sum(t not in selected for t in index),
        'identical_duplicates_collapsed':duplicates,'conflicting_timestamps':[t.isoformat() for t in sorted(conflicts)],
        'malformed_timestamps':malformed,'nwp_numeric_values_parsed':False,'imputation':False}


def load_later_history(archive,expected_hash,period,*,freeze_path=None,protocol_path=None,allow_later_data=False):
    if freeze_path is None or protocol_path is None:
        raise ValueError('Later numeric archive access requires an explicit frozen protocol')
    verify_later_freeze(freeze_path,protocol_path,allow_later_data=allow_later_data)
    if period not in ('calibration','evaluation'): raise ValueError('Invalid period')
    if file_hash(archive)!=expected_hash: raise ValueError('Archive changed')
    # January is historical context only; no January model selection or calibration.
    end=stamp('2019-01-01') if period=='calibration' else stamp('2019-06-01')
    with zipfile.ZipFile(archive) as z:
        with z.open('station01.csv') as stream:
            later,qc=parse_archive_window(stream,stamp('2018-12-01'),end)
    return pd.concat([read_development(),later]),qc


def baseline_features(frame,horizon):
    cleaned=clean_observations(frame); power=cleaned.power
    history={f'power_lag_{lag}':power.shift(lag) for lag in POWER_LAGS}
    for window in POWER_WINDOWS:
        rolling=power.shift(1).rolling(window,min_periods=window)
        history[f'power_roll_mean_{window}']=rolling.mean()
        history[f'power_roll_std_{window}']=rolling.std(ddof=1)
    for column in WEATHER_CHANNELS:
        for lag in WEATHER_LAGS: history[f'{column}_lag_{lag}']=cleaned[column].shift(lag)
        for window in WEATHER_WINDOWS:
            history[f'{column}_roll_mean_{window}']=cleaned[column].shift(1).rolling(window,min_periods=window).mean()
    result=target_geometry(frame.index)
    result=pd.concat([result,pd.DataFrame(history,index=frame.index).shift(horizon)],axis=1)
    result['y']=power; result['persistence']=power.shift(horizon+1)
    result['seasonal_naive']=power.shift(96 if horizon in (4,12) else 192)
    result['daylight']=result.solar_elevation_geometric>0
    result['realised_ramp_mw']=power.diff().abs()
    return result


def frozen_baseline_predict(history,horizon,start,end):
    """Use existing artifacts unchanged; SARIMA origin moved back one completed interval."""
    import joblib
    from threadpoolctl import threadpool_limits
    # Original research imports are deferred until explicit inference, never import-time.
    research=str(THESIS/'research')
    if research not in sys.path: sys.path.insert(0,research)
    sarima=importlib.import_module('sarima_runner')
    features=baseline_features(history,horizon)
    frame=features.loc[(features.index>=stamp(start))&(features.index<stamp(end))].copy()
    predictor_columns=F1_COLUMNS+[c for c in features if c.startswith('power_lag_') or c.startswith('power_roll_')
        or any(c.startswith(w+'_') for w in WEATHER_CHANNELS)]
    valid=np.isfinite(frame[predictor_columns+['persistence','seasonal_naive']].to_numpy(float)).all(axis=1)
    provenance=[]
    for family in FAMILIES:
        path=THESIS/f'evidence/development_models/models/{family}_h{horizon}_final.joblib'
        meta=read_json(path.with_suffix('.json'))
        if file_hash(path)!=meta['model_sha256']: raise ValueError('Frozen tree checksum differs')
        groups={'F1':F1_COLUMNS,
            'F2':F1_COLUMNS+[f'power_lag_{k}' for k in POWER_LAGS]+[f'power_roll_{s}_{w}' for w in POWER_WINDOWS for s in ('mean','std')],
            'F3':predictor_columns}
        if meta['group'] not in groups or meta['features']!=groups[meta['group']]:
            raise ValueError('Frozen tree feature schema differs')
        if stamp(meta['fit_label_max_time'])>=stamp(start)-horizon*STEP: raise ValueError('Tree label leak')
        model=joblib.load(path); frame[family+'_raw']=np.nan
        kwargs={'thread_count':8} if family=='CatBoost' else {}
        with threadpool_limits(limits=1): frame.loc[valid,family+'_raw']=model.predict(frame.loc[valid,meta['features']],**kwargs)
        frame[family]=np.clip(frame[family+'_raw'],0,20)
        provenance.append({'model':family,'artifact_sha256':file_hash(path),'fit_label_max_time':meta['fit_label_max_time']})
    selection=read_json(THESIS/f'evidence/sarima/final_selection_h{horizon}.json'); fitted=selection['fitted']
    if stamp(fitted['max_training_label'])>=stamp(start)-horizon*STEP: raise ValueError('SARIMA label leak')
    if stamp(selection['selection_label_max_time'])>=stamp(start)-horizon*STEP:
        raise ValueError('SARIMA selection label leak')
    power=clean_observations(history).power
    # batch_causal_means includes the observation at its supplied origin, so use t-15 and h+1.
    positions=history.index.get_indexer(frame.index-horizon*STEP-STEP)
    if np.any(positions<0): raise ValueError('SARIMA latest-source timestamp missing')
    with threadpool_limits(limits=1):
        raw=sarima.batch_causal_means(power.to_numpy(),fitted['signature']['candidate'],fitted['params'],positions,horizon+1)
    frame['SARIMA_raw']=raw; frame['SARIMA']=np.clip(raw,0,20)
    ridge_path=THESIS/f'evidence/development_stacking/Ridge_h{horizon}_final.joblib'
    coefficients=next(x for x in read_json(THESIS/'evidence/development_stacking/coefficients.json')
        if x['horizon_steps']==horizon and x['fold']=='final_pre_December')
    if stamp(coefficients['fit_label_max_time'])>=stamp(start)-horizon*STEP:
        raise ValueError('Ridge fit label leakage')
    ridge=joblib.load(ridge_path); frame['Ridge_raw']=np.nan
    with threadpool_limits(limits=1): frame.loc[valid,'Ridge_raw']=ridge.predict(frame.loc[valid,list(FAMILIES)])
    manual=frame.loc[valid,list(FAMILIES)].to_numpy()@np.array(coefficients['raw_mw_coefficients'])+coefficients['raw_mw_intercept']
    if not np.allclose(frame.loc[valid,'Ridge_raw'],manual,atol=1e-10,rtol=1e-10):
        raise ValueError('Ridge coefficients disagree with frozen artifact')
    frame['Ridge']=np.clip(frame.Ridge_raw,0,20)
    for name in ('persistence','seasonal_naive'): frame[name+'_raw']=frame[name]
    models=['persistence','seasonal_naive','SARIMA']+list(FAMILIES)+['Ridge']
    for name in models:
        if not np.isfinite(frame.loc[valid,name]).all(): raise ValueError('Model lost declared issuance rows: '+name)
    provenance.extend([{'model':'SARIMA','parameter_cache_key':fitted['cache_key'],'latest_observation':'origin-15min',
                        'forecast_steps':horizon+1}, {'model':'Ridge','artifact_sha256':file_hash(ridge_path)}])
    result=frame[['y','daylight','realised_ramp_mw']+[c for model in models for c in (model+'_raw',model)]].copy()
    result['baseline_inputs_valid']=valid
    return result,provenance
