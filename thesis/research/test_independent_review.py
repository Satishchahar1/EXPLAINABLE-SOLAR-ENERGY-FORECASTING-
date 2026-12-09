"""Independent adversarial checks. Synthetic observations only; no estimator fit.

Expected values are calculated directly from origin positions, rather than
using the engine's lag/window helpers or its exported feature evidence.
"""
import numpy as np
import pandas as pd
import pytest

from feature_engine import _build_from_frame, feature_groups


@pytest.fixture
def synthetic():
    index = pd.date_range('2018-08-01', periods=900, freq='15min', tz='Asia/Shanghai')
    t = np.arange(len(index), dtype=float)
    return pd.DataFrame({
        'power': 8 + 3*np.sin(t/19),
        'lmd_totalirrad': 300 + t/2,
        'lmd_diffuseirrad': 50 + t/9,
        'lmd_temperature': 20 + np.cos(t/15),
        'lmd_pressure': 1000 + t/30,
        'lmd_winddirection': (357 + 13*t) % 360,
        'lmd_windspeed': 2 + t/400,
    }, index=index)


@pytest.mark.parametrize('h',[4,12,96])
def test_every_history_column_against_origin_arithmetic(synthetic,h):
    origin_position = 300
    target_position = origin_position+h
    row = _build_from_frame(synthetic,h,return_all=True).iloc[target_position]
    assert row.origin_time == synthetic.index[origin_position]
    assert row.target_time == synthetic.index[target_position]
    for lag in (1,2,4,8,12,24,48,96):
        assert row[f'power_lag_{lag}'] == synthetic.power.iloc[origin_position-lag]
    for window in (4,12,96):
        previous = synthetic.power.iloc[origin_position-window:origin_position].to_numpy()
        assert row[f'power_roll_mean_{window}'] == pytest.approx(sum(previous)/window)
        expected_std = np.sqrt(sum((previous-sum(previous)/window)**2)/(window-1))
        assert row[f'power_roll_std_{window}'] == pytest.approx(expected_std)
    histories = {column: synthetic[column].to_numpy() for column in synthetic if column not in ('power','lmd_winddirection')}
    histories['lmd_winddirection_sin'] = np.sin(synthetic.lmd_winddirection.to_numpy()*np.pi/180)
    histories['lmd_winddirection_cos'] = np.cos(synthetic.lmd_winddirection.to_numpy()*np.pi/180)
    for column,values in histories.items():
        for lag in (1,4,12,96):
            assert row[f'{column}_lag_{lag}'] == pytest.approx(values[origin_position-lag])
        for window in (4,12):
            assert row[f'{column}_roll_mean_{window}'] == pytest.approx(sum(values[origin_position-window:origin_position])/window)
    assert row.persistence == synthetic.power.iloc[origin_position]
    assert row.seasonal_naive == synthetic.power.iloc[target_position-96]


@pytest.mark.parametrize('h',[4,12,96])
def test_origin_and_all_future_values_cannot_change_predictors(synthetic,h):
    origin_position=300
    target_time=synthetic.index[origin_position+h]
    original=_build_from_frame(synthetic,h,return_all=True)
    changed=synthetic.copy()
    changed.iloc[origin_position:,changed.columns.get_loc('power')]=19.0
    for column in ('lmd_totalirrad','lmd_diffuseirrad','lmd_windspeed','lmd_temperature'):
        changed.iloc[origin_position:,changed.columns.get_loc(column)] += 100.0
    changed.iloc[origin_position:,changed.columns.get_loc('lmd_pressure')]=900.0
    changed.iloc[origin_position:,changed.columns.get_loc('lmd_winddirection')]=7.0
    actual=_build_from_frame(changed,h,return_all=True)
    np.testing.assert_allclose(original.loc[target_time,feature_groups['F3']].astype(float),
                               actual.loc[target_time,feature_groups['F3']].astype(float),rtol=0,atol=1e-12)
    assert actual.loc[target_time,'y']==19.0
    assert actual.loc[target_time,'persistence']==19.0


@pytest.mark.parametrize('h',[4,12,96])
def test_appending_future_records_cannot_revise_past_predictors(synthetic,h):
    prefix=_build_from_frame(synthetic.iloc[:600],h,return_all=True)
    complete=_build_from_frame(synthetic,h,return_all=True)
    pd.testing.assert_frame_equal(prefix[feature_groups['F3']],complete.loc[prefix.index,feature_groups['F3']])


@pytest.mark.parametrize('h',[4,12,96])
def test_missing_previous_record_is_never_backfilled(synthetic,h):
    origin_position=300
    modified=synthetic.copy()
    modified.iloc[origin_position-1,modified.columns.get_loc('power')]=np.nan
    all_rows=_build_from_frame(modified,h,return_all=True)
    row=all_rows.iloc[origin_position+h]
    assert np.isnan(row.power_lag_1)
    assert np.isnan(row.power_roll_mean_4)
    assert not row.eligible_common
    eligible=_build_from_frame(modified,h)
    assert synthetic.index[origin_position+h] not in eligible.index


@pytest.mark.parametrize('h',[4,12,96])
def test_predictor_schema_excludes_targets_and_evaluation_strata(synthetic,h):
    forbidden={'y','persistence','seasonal_naive','daylight','realised_ramp_mw','target_time','origin_time'}
    assert [len(feature_groups[g]) for g in ('F1','F2','F3')]==[7,21,63]
    assert not forbidden.intersection(feature_groups['F3'])
    assert not any('nwp' in name.lower() for name in feature_groups['F3'])
    rows=_build_from_frame(synthetic,h)
    assert len(rows)==900-(96+h)
    assert rows.index[0]==synthetic.index[96+h]
    if h==96:
        np.testing.assert_array_equal(rows.persistence,rows.seasonal_naive)
