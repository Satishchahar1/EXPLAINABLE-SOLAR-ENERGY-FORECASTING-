import numpy as np
import pandas as pd
import pytest
from development_comparison import threshold_record, score_strata, select_lowest, load_predictions
from tree_runner import stamp

def test_ramp_threshold_never_uses_unavailable_tail():
    idx=pd.date_range(stamp('2018-11-29'),periods=192,freq='15min')
    frame=pd.DataFrame({'daylight':True,'realised_ramp_mw':np.arange(192,dtype=float)},index=idx)
    cutoff=stamp('2018-11-30')
    a=threshold_record(frame,cutoff)
    frame.loc[frame.index>=cutoff,'realised_ramp_mw']=10000
    b=threshold_record(frame,cutoff)
    assert a==b and a['fit_rows']==96
    assert a['low_upper_mw']==pytest.approx(95/3)

def test_condition_metrics_include_night_counts_and_empty_bins():
    idx=pd.date_range(stamp('2018-10-01'),periods=4,freq='15min')
    frame=pd.DataFrame({'y':[1,2,3,4],'test':[2,1,4,3],'daylight':[False,False,True,True],
                        'realised_ramp_mw':[0,0,.5,2]},index=idx)
    out={x['stratum']:x for x in score_strata(frame,'test',{'low_upper_mw':0.,'medium_upper_mw':1.})}
    assert out['all_hours']['n']==4 and out['all_hours']['mae_mw']==1
    assert out['ramp_low_daylight']['n']==0 and out['ramp_low_daylight']['mae_mw'] is None
    assert out['ramp_high_daylight']['n']==1

def test_frozen_tie_priority():
    assert select_lowest({'Ridge':1.,'persistence':1.},['persistence','Ridge'])=='persistence'

def test_missing_prediction_rows_fail_instead_of_denominator_change(tmp_path):
    idx=pd.date_range(stamp('2018-10-01'),periods=4,freq='15min')
    expected=pd.DataFrame({'y':np.arange(4.)},index=idx)
    path=tmp_path/'partial.csv'
    pd.DataFrame({'target_time':idx[:3],'y':np.arange(3.),'prediction':np.arange(3.)}).to_csv(path,index=False)
    with pytest.raises(ValueError,match='coverage differs'):load_predictions(path,expected,['prediction'])
