"""Access, prediction, feedback and paired-inference checks before holdouts open."""
from io import BytesIO
import json
import numpy as np
import pandas as pd
import pytest
import stage3_pipeline as p
from feature_engine import load_development,LMD_COLUMNS

def raw_row(stamp,power=b'5'):
    values=[stamp.encode()]+[b'1']*13+[power]
    return b','.join(values)+b'\n'

def test_intake_timestamp_gate_never_parses_january_numeric_bytes():
    blob=(','.join(p.FIELDS)+'\n').encode()+raw_row('2018-11-30 16:00:00')+raw_row('2018-12-31 16:00:00',b'\xffsecret-not-a-number')
    frame,qc=p.parse_window(iter(BytesIO(blob)),p.DEC,p.DEC+p.STEP)
    assert frame.power.tolist()==[5.] and not qc['nwp_numeric_values_parsed']

def test_intake_duplicate_missing_invalid_and_no_target_clipping():
    a=raw_row('2018-11-30 16:00:00');b=raw_row('2018-11-30 16:15:00')
    blob=(','.join(p.FIELDS)+'\n').encode()+a+a+b+raw_row('2018-11-30 16:15:00',b'6')+raw_row('2018-11-30 16:30:00',b'21')
    frame,qc=p.parse_window(iter(BytesIO(blob)),p.DEC,p.DEC+4*p.STEP)
    assert frame.power.iloc[0]==5 and np.isnan(frame.power.iloc[1]) and frame.power.iloc[2]==21 and np.isnan(frame.power.iloc[3])
    assert qc['identical_duplicates_collapsed']==1 and len(qc['conflicting_timestamps'])==1 and qc['missing_source_rows']==1

def synthetic_frame(n=24):
    index=pd.date_range(p.JAN,periods=n,freq=p.STEP,name='target_index')
    f=pd.DataFrame(index=index)
    f['target_time']=index;f['origin_time']=index-4*p.STEP;f['y']=10.;f['daylight']=True;f['realised_ramp_mw']=0.
    f['eligible_common']=True;f['eligible_forecast']=True
    for m in p.MODELS:f[m]=10.
    return f

def test_aci_issuance_does_not_use_future_target_validity(tmp_path):
    pd.DataFrame({'SARIMA_score':[1.]*100}).to_csv(tmp_path/'h4_scores.csv',index=False)
    f=synthetic_frame();f.loc[f.index[0],'y']=np.nan;f.loc[f.index[0],'eligible_common']=False
    q=[{'horizon_steps':4,'model':'SARIMA','q_mw':1.}]
    result,updates=p.make_intervals(f,4,q,tmp_path);aci=result.loc[result.method=='ACI']
    assert len(aci)==len(f) and len(updates)==len(f)
    assert updates[0]['status']=='missing_no_update' and aci.alpha_issued.iloc[4]==.1
    assert aci.eligible_common.sum()==len(f)-1

def test_aci_updates_only_after_maturity_and_has_no_daily_reset(tmp_path):
    pd.DataFrame({'SARIMA_score':[1.]*100}).to_csv(tmp_path/'h4_scores.csv',index=False)
    f=synthetic_frame(110);f['y']=20.
    q=[{'horizon_steps':4,'model':'SARIMA','q_mw':1.}]
    a,u=p.make_intervals(f,4,q,tmp_path);a=a.loc[a.method=='ACI']
    assert np.all(a.alpha_issued.iloc[:4]==.1) and a.alpha_issued.iloc[4]==pytest.approx(.0955)
    assert a.alpha_issued.iloc[100]!=.1
    assert len({x['target'] for x in u})==110
    assert all(pd.Timestamp(x['observed_at'])>=pd.Timestamp(x['target']) for x in u)

def test_bootstrap_recomputes_row_rmse_and_reuses_pairing():
    index=pd.date_range(p.JAN,periods=12*96,freq=p.STEP)
    f=pd.DataFrame({'y':np.zeros(len(index)),'daylight':True,'realised_ramp_mw':.1},index=index)
    a=np.zeros(len(index));a[96:]=4;b=np.zeros(len(index))
    rows,arrays=p.bootstrap_pair(f,('A',a),('B',b),4,'point')
    x=next(r for r in rows if r['stratum']=='all_hours' and r['block_days']==3 and r.get('metric')=='rmse_mw')
    assert x['observed_effect']==pytest.approx(np.sqrt(np.mean(a*a)))
    draw=arrays['indices_b3'][0]
    sampled=np.concatenate([a[i*96:(i+1)*96] for i in draw])
    assert arrays['point_A_minus_B_all_hours_b3_rmse_mw'][0]==pytest.approx(np.sqrt(np.mean(sampled**2)))
    assert x['observed_effect']!=pytest.approx(np.mean([np.sqrt(np.mean(a[i*96:(i+1)*96]**2)) for i in range(12)]))

@pytest.mark.parametrize('h',[4,12,96])
def test_saved_models_predict_synthetic_december_without_fitting(h):
    dev=load_development();idx=pd.date_range(p.DEC,periods=96,freq=p.STEP)
    synthetic=pd.DataFrame({c:np.repeat(float(dev[c].iloc[-1]),96) for c in dev},index=idx)
    frame,qc=p.frozen_predict(pd.concat([dev,synthetic]),p.DEC,p.DEC+pd.Timedelta(days=1),h)
    assert len(frame)==96 and frame.eligible_forecast.all() and frame.eligible_common.all()
    assert np.isfinite(frame[p.MODELS].to_numpy()).all() and qc['models_refitted']==0
    assert all(pd.Timestamp(x['fit_label_max_time'])<frame.origin_time.min() for x in qc['provenance'])
    if h==96:np.testing.assert_array_equal(frame.persistence,frame.seasonal_naive)

def test_model_prediction_does_not_depend_on_current_target_label():
    dev=load_development();idx=pd.date_range(p.DEC,periods=4,freq=p.STEP)
    synthetic=pd.DataFrame({c:np.repeat(float(dev[c].iloc[-1]),4) for c in dev},index=idx)
    a,_=p.frozen_predict(pd.concat([dev,synthetic]),p.DEC,p.DEC+4*p.STEP,4)
    synthetic.loc[:,'power']=np.nan
    b,_=p.frozen_predict(pd.concat([dev,synthetic]),p.DEC,p.DEC+4*p.STEP,4)
    np.testing.assert_array_equal(a[p.MODELS].to_numpy(),b[p.MODELS].to_numpy())
    assert b.eligible_forecast.all() and not b.eligible_common.any()

def test_no_automatic_second_test_attempt(tmp_path,monkeypatch):
    monkeypatch.setattr(p,'OUT',tmp_path)
    monkeypatch.setattr(p,'verify_freeze',lambda:{})
    for name in ['precalibration_freeze.json','calibration/manifest.json','calibration/independent_validation.json','calibration/quantiles.json']:
        q=tmp_path/name;q.parent.mkdir(exist_ok=True);q.write_text('{"artifacts":{}}')
    lock={'status':'frozen_before_january_outcomes'}
    for key,name in [('precalibration_freeze','precalibration_freeze.json'),('calibration_manifest','calibration/manifest.json'),('calibration_validation','calibration/independent_validation.json'),('quantiles','calibration/quantiles.json')]:lock[key+'_sha256']=p.sha(tmp_path/name)
    (tmp_path/'january_freeze.json').write_text(json.dumps(lock))
    (tmp_path/'january').mkdir();(tmp_path/'january/started.json').write_text('{}')
    with pytest.raises(ValueError,match='Single January attempt'):p.january()
