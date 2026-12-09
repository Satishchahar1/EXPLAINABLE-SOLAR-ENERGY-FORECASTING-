"""Adversarial checks of independent arithmetic, only synthetic held-out rows."""
import math
from io import BytesIO
import numpy as np
import pandas as pd
import pytest
import stage3_pipeline as p
import verify_stage3 as v
from stage3_features import build_stage_features
from stage3_rules import paired_day_indices
from feature_engine import load_development,feature_groups
from test_stage3_pipeline import synthetic_frame

def test_independent_scalar_metrics_hand_values():
    point=v.scalar_point([1,3],[2,1])
    assert point=={'mae_mw':1.5,'rmse_mw':math.sqrt(2.5),'mbe_mw':-.5,'nmae_percent_capacity':7.5}
    intervals=v.scalar_interval([1,4],[0,1],[2,3])
    assert intervals=={'picp':.5,'coverage_gap':-.4,'mpiw_mw':2.,'interval_score_mw':12.}

def test_independent_radius_rank_and_endpoints():
    assert v.exact_radius(list(range(100)),.1)==(90.,91)
    assert v.exact_radius([1,2],0)==(math.inf,3)
    assert v.exact_radius([1,2],1)==(0.,0)
    assert v.exact_radius([1,2],.1)==(math.inf,3)
    with pytest.raises(ValueError):v.exact_radius([math.nan],.1)

@pytest.mark.parametrize('block',[1,3,7])
def test_independent_paired_draws_reproduce_frozen_rng(block):
    days=list(pd.date_range(p.JAN,periods=31,freq='D'))
    independent,n=v.independent_day_draws(days,block,4)
    expected,count=paired_day_indices(days,block,2000,1229678)
    np.testing.assert_array_equal(independent,expected)
    assert n==count==32-block

@pytest.mark.parametrize('h',[4,12,96])
def test_direct_windows_match_shift_features(h):
    dev=load_development();targets=dev.index[-480:]
    actual,diag,power=v.independent_features(dev,targets,h)
    expected=build_stage_features(dev,h,return_all=True).loc[targets]
    std=[c for c in actual if c.startswith('power_roll_std')]
    other=[c for c in feature_groups['F3'] if c not in std]
    np.testing.assert_allclose(actual[other],expected[other],atol=1e-10,rtol=1e-10)
    np.testing.assert_allclose(actual[std]**2,expected[std]**2,atol=1e-10,rtol=1e-10)
    native=v.native_numeric_features(dev,targets,h,actual,power)
    np.testing.assert_allclose(native[feature_groups['F3']],expected[feature_groups['F3']],atol=1e-10,rtol=1e-10)
    for c,values in diag.items():np.testing.assert_allclose(values,expected[c] if c!='eligible_forecast' else expected.eligible_common,equal_nan=True)

@pytest.mark.parametrize('h',[4,12,96])
def test_independent_model_and_forecast_checks_on_synthetic_december(h,tmp_path):
    dev=load_development();idx=pd.date_range(p.DEC,periods=96,freq=p.STEP)
    synthetic=pd.DataFrame({c:np.repeat(float(dev[c].iloc[-1]),96) for c in dev},index=idx)
    history=pd.concat([dev,synthetic]);f,qc=p.frozen_predict(history,p.DEC,p.DEC+pd.Timedelta(days=1),h)
    p.save_csv(tmp_path/f'h{h}_predictions.csv',f);p.atomic_json(tmp_path/'prediction_qc.json',[qc])
    a=v.Audit();v.verify_forecasts(a,tmp_path,history,h,p.DEC,p.DEC+pd.Timedelta(days=1),native=(h==4))
    assert all(c['passed'] for c in a.checks)

def test_independent_aci_replay_and_detects_mutated_alpha(tmp_path):
    pool=[1.]*100;pd.DataFrame({'SARIMA_score':pool}).to_csv(tmp_path/'h4_scores.csv',index=False)
    frame=synthetic_frame(110);frame['y']=20.;frame.iloc[0,frame.columns.get_loc('y')]=np.nan
    frame.iloc[0,frame.columns.get_loc('eligible_common')]=False
    intervals,updates=p.make_intervals(frame,4,[{'horizon_steps':4,'model':'SARIMA','q_mw':1.}],tmp_path)
    issued=intervals.loc[intervals.method=='ACI'].copy();a=v.Audit()
    v.replay_aci(a,frame,issued,updates,pool);assert all(x['passed'] for x in a.checks)
    issued.iloc[10,issued.columns.get_loc('alpha_issued')]+=.01
    with pytest.raises(AssertionError,match='causal alpha'):v.replay_aci(v.Audit(),frame,issued,updates,pool)

def test_scalar_interval_boundary_inclusive():
    assert v.scalar_interval([0,20],[0,20],[0,20])=={'picp':1.,'coverage_gap':.09999999999999998,'mpiw_mw':0.,'interval_score_mw':0.}

def test_audit_rejects_changed_shapes_and_values():
    with pytest.raises(AssertionError):v.Audit().close('shape',[1,2],[1])
    with pytest.raises(AssertionError):v.Audit().close('value',[1],[2])

def test_independent_parser_correct_columns_and_timestamp_gate():
    row=b'2018-11-30 16:00:00,'+b','.join(str(i).encode() for i in range(1,15))+b'\n'
    future=b'2018-12-31 16:00:00,'+b'\xffdo-not-decode\n'
    blob=(','.join(p.FIELDS)+'\n').encode()+row+future
    result,counts=v.independently_decode_window(iter(BytesIO(blob)),p.DEC,p.DEC+p.STEP)
    assert result.iloc[0].tolist()==[14.,8.,9.,10.,11.,12.,13.]
    assert counts['source_unique_timestamps']==1
