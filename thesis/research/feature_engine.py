"""Causal F1-F3 features for the audited August-November 2018 development file.

No raw archive, December calibration file or January outcome file is opened.
Consumers MUST select columns through feature_groups; y/daylight/ramp are diagnostics.
"""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '2'

from datetime import datetime, timezone
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import numpy as np
import pandas as pd
import pvlib

THESIS = Path(__file__).resolve().parents[1]
SOURCE_PATH = THESIS/'data/development/station01_aug_nov2018_grid.csv'
SOURCE_SHA256 = 'd4f1ee99717fe4d0532f9b22591bdce37c4fb581588c415f1bf1bb3556f01db4'
PROTOCOL_PATH = THESIS/'protocol/protocol.json'
PROTOCOL_SHA256 = 'c34b928d40a43e329d5b1d46d09a70de18ad28e2e26d564dca7f2a46b5fcf831'
OUTPUT = THESIS/'evidence/features'
TIMEZONE = 'Asia/Shanghai'
START = pd.Timestamp('2018-08-01', tz=TIMEZONE)
END = pd.Timestamp('2018-12-01', tz=TIMEZONE)
STEP = pd.Timedelta(minutes=15)
HORIZONS = (4, 12, 96)
POWER_LAGS = (1, 2, 4, 8, 12, 24, 48, 96)
POWER_WINDOWS = (4, 12, 96)
WEATHER_LAGS = (1, 4, 12, 96)
WEATHER_WINDOWS = (4, 12)
LMD_COLUMNS = ['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure',
               'lmd_winddirection','lmd_windspeed']
WEATHER_CHANNELS = ['lmd_totalirrad','lmd_diffuseirrad','lmd_temperature','lmd_pressure',
                    'lmd_windspeed','lmd_winddirection_sin','lmd_winddirection_cos']
F1_COLUMNS = ['time_of_day_sin','time_of_day_cos','fractional_day_of_year_sin',
              'fractional_day_of_year_cos','solar_elevation_geometric',
              'solar_azimuth_sin','solar_azimuth_cos']
F2_ADDITIONS = [f'power_lag_{k}' for k in POWER_LAGS] + [
    f'power_roll_{stat}_{w}' for w in POWER_WINDOWS for stat in ('mean','std')]
F3_ADDITIONS = [name for col in WEATHER_CHANNELS for name in
               ([f'{col}_lag_{k}' for k in WEATHER_LAGS] +
                [f'{col}_roll_mean_{w}' for w in WEATHER_WINDOWS])]
feature_groups = {'F1': F1_COLUMNS.copy(), 'F2': F1_COLUMNS+F2_ADDITIONS,
                  'F3': F1_COLUMNS+F2_ADDITIONS+F3_ADDITIONS}
DIAGNOSTIC_COLUMNS = ['target_time','origin_time','y','persistence','seasonal_naive',
                      'daylight','realised_ramp_mw']


def _verified_bytes(path: Path, expected_sha: str) -> bytes:
    """Verify bytes before any parser sees file content."""
    payload = path.read_bytes()
    actual = sha256(payload).hexdigest()
    if actual != expected_sha:
        raise ValueError(f'Untrusted changed file: {path}; expected {expected_sha}, got {actual}')
    return payload


def _protocol() -> dict:
    return json.loads(_verified_bytes(PROTOCOL_PATH, PROTOCOL_SHA256))


def load_development() -> pd.DataFrame:
    """Load only the pinned derived development CSV, indexed in Asia/Shanghai."""
    _protocol()
    payload = _verified_bytes(SOURCE_PATH, SOURCE_SHA256)
    # usecols prevents even numeric parsing of the inadmissible NWP columns.
    columns = ['date_time_utc','date_time_local','power'] + LMD_COLUMNS
    frame = pd.read_csv(BytesIO(payload), usecols=columns,
                        dtype={c:'float64' for c in ['power']+LMD_COLUMNS})
    utc = pd.DatetimeIndex(pd.to_datetime(frame.pop('date_time_utc'), utc=True))
    local = pd.DatetimeIndex(pd.to_datetime(frame.pop('date_time_local'), utc=True)).tz_convert(TIMEZONE)
    if not utc.equals(local.tz_convert('UTC')):
        raise ValueError('UTC and local timestamps do not identify the same observations')
    frame.index = local.rename('observation_time')
    expected = pd.date_range(START, END, freq=STEP, inclusive='left', name='observation_time')
    if not frame.index.equals(expected):
        raise ValueError('Development timestamps must equal the unique complete August-November grid')
    if len(frame) != 11712:
        raise ValueError('Unexpected audited development row count')
    if not np.isfinite(frame.to_numpy()).all():
        raise ValueError('Audited development numeric values are no longer finite')
    frame.attrs = {'source':str(SOURCE_PATH),'source_sha256':SOURCE_SHA256,
                   'protocol_sha256':PROTOCOL_SHA256,'data_scope':'development_only',
                   'december_outcomes_read':False,'january_outcomes_read':False}
    return frame


def _validate_input(frame: pd.DataFrame) -> None:
    if not isinstance(frame.index, pd.DatetimeIndex) or frame.index.tz is None:
        raise ValueError('Need a timezone-aware DatetimeIndex')
    if str(frame.index.tz) != TIMEZONE:
        raise ValueError('Feature frame must use Asia/Shanghai')
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Need nonempty unique ordered observations')
    if not (frame.index >= START).all() or not (frame.index < END).all():
        raise ValueError('Only development timestamps may enter this engine')
    if len(frame) > 1 and not (frame.index[1:] - frame.index[:-1] == STEP).all():
        raise ValueError('Regular 15-minute grid required; preserve missing rows as NaN')
    if not set(['power']+LMD_COLUMNS).issubset(frame.columns):
        raise ValueError('Missing documented power or local-weather columns')


def _target_geometry(index: pd.DatetimeIndex) -> pd.DataFrame:
    day_fraction = (index.hour + index.minute/60 + index.second/3600)/24
    year_days = np.where(index.is_leap_year, 366.0, 365.0)
    year_fraction = (index.dayofyear-1+day_fraction)/year_days
    solar = pvlib.solarposition.get_solarposition(index, latitude=38.18306,
        longitude=117.45722, altitude=0.0, pressure=101325.0, temperature=12.0,
        method='nrel_numpy')
    return pd.DataFrame({
        'time_of_day_sin':np.sin(2*np.pi*day_fraction),
        'time_of_day_cos':np.cos(2*np.pi*day_fraction),
        'fractional_day_of_year_sin':np.sin(2*np.pi*year_fraction),
        'fractional_day_of_year_cos':np.cos(2*np.pi*year_fraction),
        'solar_elevation_geometric':solar['elevation'].to_numpy(),
        'solar_azimuth_sin':np.sin(np.deg2rad(solar['azimuth'].to_numpy())),
        'solar_azimuth_cos':np.cos(np.deg2rad(solar['azimuth'].to_numpy()))}, index=index)


def _build_from_frame(frame: pd.DataFrame, horizon: int, *, return_all: bool=False) -> pd.DataFrame:
    """Pure transformation for adversarial tests; production entry point verifies source bytes."""
    if horizon not in HORIZONS:
        raise ValueError('Only the proposal horizons 4, 12 and 96 are permitted')
    _validate_input(frame)
    numeric = frame[['power']+LMD_COLUMNS].astype('float64').replace([np.inf,-np.inf],np.nan)
    power = numeric['power'].where(numeric['power'].between(0,20))
    weather = numeric[LMD_COLUMNS].copy()
    for col in ['lmd_totalirrad','lmd_diffuseirrad','lmd_windspeed']:
        weather[col] = weather[col].where(weather[col] >= 0)
    weather['lmd_pressure'] = weather['lmd_pressure'].where(weather['lmd_pressure'] > 0)
    direction = weather.pop('lmd_winddirection')
    direction = direction.where(direction.between(0,360))
    weather['lmd_winddirection_sin'] = np.sin(np.deg2rad(direction))
    weather['lmd_winddirection_cos'] = np.cos(np.deg2rad(direction))

    # This intermediate history matrix is indexed by ORIGIN; only strictly prior rows enter it.
    history: dict[str,pd.Series] = {f'power_lag_{k}':power.shift(k) for k in POWER_LAGS}
    for w in POWER_WINDOWS:
        rolling = power.shift(1).rolling(w, min_periods=w)
        history[f'power_roll_mean_{w}'] = rolling.mean()
        history[f'power_roll_std_{w}'] = rolling.std(ddof=1)
    for col in WEATHER_CHANNELS:
        for k in WEATHER_LAGS:
            history[f'{col}_lag_{k}'] = weather[col].shift(k)
        for w in WEATHER_WINDOWS:
            history[f'{col}_roll_mean_{w}'] = weather[col].shift(1).rolling(w,min_periods=w).mean()
    history_at_target = pd.DataFrame(history, index=frame.index).shift(horizon)
    geometry = _target_geometry(frame.index)
    output = pd.DataFrame(index=frame.index.copy().rename('target_index'))
    output['target_time'] = output.index
    output['origin_time'] = output.index-horizon*STEP
    output['y'] = power.to_numpy()
    output['persistence'] = power.shift(horizon).to_numpy()
    output['seasonal_naive'] = power.shift(96).to_numpy()
    output['daylight'] = (geometry['solar_elevation_geometric'] > 0).to_numpy()
    output['realised_ramp_mw'] = power.diff().abs().to_numpy()
    for col in F1_COLUMNS:
        output[col] = geometry[col].to_numpy()
    for col in F2_ADDITIONS+F3_ADDITIONS:
        output[col] = history_at_target[col].to_numpy()
    required = feature_groups['F3']+['y','persistence','seasonal_naive']
    output['eligible_common'] = np.isfinite(output[required].to_numpy(dtype=float)).all(axis=1)
    if not return_all:
        output = output.loc[output['eligible_common']].drop(columns='eligible_common').copy()
    output.attrs = {**frame.attrs,'horizon_steps':horizon,'feature_groups':feature_groups,
        'tree_source_max_time_rule':'origin_time - 15 minutes',
        'tree_source_min_time_rule':'origin_time - 96 * 15 minutes',
        'naive_source_times':{'persistence':'origin_time','seasonal_naive':'target_time - 96 * 15 minutes'},
        'availability_assumption':'Conditional completed-observation at timestamp and zero telemetry delay; interval-label/actual release semantics unverified.',
        'nwp_excluded':True,'diagnostic_columns_not_predictors':DIAGNOSTIC_COLUMNS}
    return output


def build_features(horizon: int) -> pd.DataFrame:
    """Return complete common F3+naive cohort, target-indexed, from verified development bytes."""
    return _build_from_frame(load_development(), horizon)


def _summary(frame: pd.DataFrame) -> dict:
    if frame.empty:
        return {'rows':0,'calendar_days':0,'first_target':None,'last_target':None}
    return {'rows':len(frame),'calendar_days':int(frame.index.normalize().nunique()),
            'equivalent_full_days':len(frame)/96,
            'first_target':frame.index[0].isoformat(),'last_target':frame.index[-1].isoformat(),
            'first_origin':frame['origin_time'].iloc[0].isoformat(),'last_origin':frame['origin_time'].iloc[-1].isoformat()}


def cohort_report(frame: pd.DataFrame, horizon: int) -> dict:
    monthly = {str(period):_summary(part) for period,part in frame.groupby(frame.index.strftime('%Y-%m'))}
    stages = []
    for month in (9,10,11,12):
        b = pd.Timestamp(year=2018,month=month,day=1,tz=TIMEZONE)
        cutoff = b-horizon*STEP
        train = frame.loc[frame.index < cutoff]
        inner = []
        for i in range(3):
            ib = cutoff-pd.Timedelta(days=18-6*i)
            ie = ib+pd.Timedelta(days=6)
            ic = ib-horizon*STEP
            tr = frame.loc[frame.index < ic]
            va = frame.loc[(frame.index >= ib)&(frame.index < ie)]
            inner.append({'inner_block':i+1,'target_start':ib.isoformat(),'target_end_exclusive':ie.isoformat(),
                          'fit_label_cutoff_exclusive':ic.isoformat(),'train':_summary(tr),'validation':_summary(va),
                          'seven_full_train_days_met':len(tr)>=7*96,'three_full_validation_days_met':len(va)>=3*96,
                          'all_train_labels_before_first_validation_origin':bool(tr.empty or tr.index.max()<va['origin_time'].min())})
        stage={'stage':'final_pre_december_fit' if month==12 else f'OOF_{month:02d}',
               'target_start':b.isoformat(),'fit_label_cutoff_exclusive':cutoff.isoformat(),'train':_summary(train)}
        if month<12:
            be = b+pd.offsets.MonthBegin(1)
            va = frame.loc[(frame.index>=b)&(frame.index<be)]
            stage.update(validation=_summary(va),inner=inner,
                         all_train_labels_before_first_validation_origin=bool(train.index.max()<va['origin_time'].min()))
        else:
            # Final selector uses the monthly folds, never these retrospective weekly blocks.
            monthly_selection=[]
            for vm in (9,10,11):
                vb=pd.Timestamp(year=2018,month=vm,day=1,tz=TIMEZONE)
                ve=min(vb+pd.offsets.MonthBegin(1),cutoff)
                vc=vb-horizon*STEP
                tr=frame.loc[frame.index<vc]
                va=frame.loc[(frame.index>=vb)&(frame.index<ve)]
                monthly_selection.append({'month':f'2018-{vm:02d}','validation_target_end_exclusive':ve.isoformat(),
                    'fit_label_cutoff_exclusive':vc.isoformat(),'train':_summary(tr),'validation':_summary(va),
                    'selection_labels_all_before_final_origin':bool(va.index.max()<cutoff),
                    'all_train_labels_before_first_validation_origin':bool(tr.index.max()<va['origin_time'].min())})
            stage['final_monthly_selection_folds']=monthly_selection
            stage['not_used_for_final_selection']='six-day inner blocks: honest historical OOF only'
        stages.append(stage)
    return {'horizon_steps':horizon,'all_development':_summary(frame),'monthly':monthly,'stages':stages}


def export_features() -> dict:
    OUTPUT.mkdir(parents=True,exist_ok=True)
    source=load_development()
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),'protocol_sha256':PROTOCOL_SHA256,
        'source_path':str(SOURCE_PATH),'source_sha256':SOURCE_SHA256,'source_rows':len(source),
        'scope':'August-November development only; no fitted model performance',
        'december_outcomes_read':False,'january_outcomes_read':False,'nwp_numeric_columns_parsed':False,
        'feature_groups':feature_groups,'feature_counts':{k:len(v) for k,v in feature_groups.items()},
        'feature_schema_sha256':sha256(json.dumps(feature_groups,sort_keys=True).encode()).hexdigest(),
        'time_and_availability':{'timezone':TIMEZONE,'target_calendar':True,
            'power_and_weather_history':'strictly prior to origin; shift1; full-window counts',
            'benchmark_current_power':'at origin under conditional zero-telemetry-delay assumption',
            'interval_start_or_end_meaning_verified':False,
            'actual_measurement_latency_verified':False,
            'F1':'target-time deterministic calendar/geometric solar position',
            'solar_environment':'altitude=0, pressure=101325Pa, temperature=12C fixed defaults; geometric elevation used',
            'F4':'excluded; row-specific issue/publication availability unverified'},
        'runtime':{'python':platform.python_version(),'pandas':pd.__version__,'numpy':np.__version__,'pvlib':pvlib.__version__,'threads':2},
        'engine_sha256':sha256(Path(__file__).read_bytes()).hexdigest(),'horizons':{}}
    reports=[]
    for h in HORIZONS:
        all_rows=_build_from_frame(source,h,return_all=True)
        frame=all_rows.loc[all_rows['eligible_common']].drop(columns='eligible_common').copy()
        frame.attrs=all_rows.attrs
        files={}
        for ext in ('pkl','csv'):
            path=OUTPUT/f'development_features_h{h}.{ext}'
            if ext=='pkl':frame.to_pickle(path)
            else:frame.to_csv(path,index=True,float_format='%.17g')
            files[ext]={'path':str(path),'sha256':sha256(path.read_bytes()).hexdigest(),'bytes':path.stat().st_size}
        report=cohort_report(frame,h);reports.append(report)
        required=feature_groups['F3']+['y','persistence','seasonal_naive']
        manifest['horizons'][str(h)]={**_summary(frame),'files':files,
            'excluded_rows':len(source)-len(frame),'expected_history_warmup_plus_horizon_rows':96+h,
            'nonexclusive_missing_counts_before_common_filter':all_rows[required].isna().sum().astype(int).to_dict(),
            'remaining_nonfinite_feature_values':int((~np.isfinite(frame[feature_groups['F3']].to_numpy())).sum()),
            'target_unique':frame.index.is_unique,'source_timestamp_bounds_verified':True}
    manifest_path=OUTPUT/'feature_manifest.json'
    manifest_path.write_text(json.dumps(manifest,indent=2)+'\n',encoding='utf-8')
    (OUTPUT/'cohort_report.json').write_text(json.dumps(reports,indent=2)+'\n',encoding='utf-8')
    lines=['CAUSAL DEVELOPMENT FEATURE COHORTS',
       'Source SHA256 verified before numeric parsing: '+SOURCE_SHA256,
       'Frozen protocol: '+PROTOCOL_SHA256,
       'F1=7; F2=21; F3=63 cumulative predictors. F4/NWP excluded.',
       'Realised ramp/daylight and naive predictions are diagnostic fields, never model feature columns.',
       'Measurement release remains a conditional completed-observation / zero-telemetry-latency assumption.',
       'No December/January outcomes, raw archives, or full-station CSVs opened.', '']
    for r in reports:
        h=r['horizon_steps'];m=manifest['horizons'][str(h)]
        lines.append(f'Horizon {h}: {m["rows"]} common rows; {m["excluded_rows"]} initial history/origin exclusions; no other missing-feature exclusions.')
        for st in r['stages']:
            lines.append(f'  {st["stage"]}: train={st["train"]["rows"]}, cutoff<{st["fit_label_cutoff_exclusive"]}')
            if 'validation' in st:lines.append(f'    validation={st["validation"]["rows"]}; inner train/validation='+', '.join(f'{x["train"]["rows"]}/{x["validation"]["rows"]}' for x in st['inner']))
            if 'final_monthly_selection_folds' in st:lines.append('    final monthly train/validation='+', '.join(f'{x["train"]["rows"]}/{x["validation"]["rows"]}' for x in st['final_monthly_selection_folds']))
    (OUTPUT/'Development_Feature_Cohorts.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    return manifest


if __name__=='__main__':
    result=export_features()
    print(json.dumps({'feature_counts':result['feature_counts'],
                      'rows':{h:m['rows'] for h,m in result['horizons'].items()},
                      'source_sha256':result['source_sha256'],'january_outcomes_read':False},indent=2))
