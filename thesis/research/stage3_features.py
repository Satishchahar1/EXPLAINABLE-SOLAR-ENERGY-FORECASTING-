"""Frozen F1-F3 formulas extended to the prespecified December/January windows.

The original development engine remains unchanged. Stage loaders enforce access.
"""
import numpy as np
import pandas as pd
from feature_engine import (HORIZONS,LMD_COLUMNS,WEATHER_CHANNELS,POWER_LAGS,POWER_WINDOWS,
    WEATHER_LAGS,WEATHER_WINDOWS,F1_COLUMNS,F2_ADDITIONS,F3_ADDITIONS,feature_groups,
    DIAGNOSTIC_COLUMNS,STEP,_target_geometry)

def validate_stage_input(frame):
    if not isinstance(frame.index,pd.DatetimeIndex) or str(frame.index.tz)!='Asia/Shanghai':
        raise ValueError('Asia/Shanghai grid required')
    if frame.empty or not frame.index.is_unique or not frame.index.is_monotonic_increasing:
        raise ValueError('Nonempty unique ordered grid required')
    if frame.index.min()<pd.Timestamp('2018-08-01',tz='Asia/Shanghai') or frame.index.max()>=pd.Timestamp('2019-02-01',tz='Asia/Shanghai'):
        raise ValueError('Outside prespecified study')
    if len(frame)>1 and not (frame.index[1:]-frame.index[:-1]==STEP).all():raise ValueError('Regular grid required')
    if not set(['power']+LMD_COLUMNS).issubset(frame.columns):raise ValueError('Missing input columns')

def build_stage_features(frame: pd.DataFrame, horizon: int, *, return_all: bool=False) -> pd.DataFrame:
    """Pure transformation for adversarial tests; production entry point verifies source bytes."""
    if horizon not in HORIZONS:
        raise ValueError('Only the proposal horizons 4, 12 and 96 are permitted')
    validate_stage_input(frame)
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

