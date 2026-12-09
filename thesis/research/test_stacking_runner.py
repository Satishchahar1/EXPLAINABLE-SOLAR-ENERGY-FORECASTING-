import numpy as np
import pandas as pd
import pytest
from stacking_runner import fit_ridge, independent_split, stamp, FAMILIES

@pytest.mark.parametrize('h',[4,12,96])
def test_meta_cannot_see_labels_unavailable_at_first_origin(h):
    index=pd.date_range(stamp('2018-09-01'),stamp('2018-12-01'),freq='15min',inclusive='left')
    frame=pd.DataFrame({'origin_time':index-pd.Timedelta(minutes=15*h)},index=index)
    train,valid,cutoff=independent_split(frame,'2018-10',h)
    assert len(train)==2880-h
    assert train.index.max()<valid.origin_time.min()

def test_scaler_and_coefficients_use_only_meta_training():
    index=pd.date_range(stamp('2018-09-01'),periods=100,freq='15min')
    rng=np.random.default_rng(2)
    frame=pd.DataFrame(rng.normal(size=(100,3)),columns=FAMILIES,index=index)
    frame['y']=2*frame.ExtraTrees-frame.CatBoost+.3
    model,record=fit_ridge(frame.iloc[:60],FAMILIES)
    np.testing.assert_allclose(record['scaler_means'],frame.iloc[:60][FAMILIES].mean())
    expected=frame.iloc[60:][FAMILIES].to_numpy()@record['raw_mw_coefficients']+record['raw_mw_intercept']
    np.testing.assert_allclose(expected,model.predict(frame.iloc[60:][FAMILIES]),atol=1e-12)
