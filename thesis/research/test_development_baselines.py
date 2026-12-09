import pandas as pd
import pytest
import json
from development_baselines import prepare_series, forecast, load_audited_development


def test_unapproved_input_rejected_before_pandas_reads_values(tmp_path, monkeypatch):
    candidate=tmp_path/'wrong.csv'
    candidate.write_text('time,power\n2019-01-01T00:00:00+08:00,99\n',encoding='utf-8')
    audit=tmp_path/'audit.json'
    audit.write_text(json.dumps({'development':{'sha256':'0'*64}}),encoding='utf-8')
    def forbidden(*args,**kwargs):
        raise AssertionError('numeric CSV reader must not run for an unapproved hash')
    monkeypatch.setattr(pd,'read_csv',forbidden)
    with pytest.raises(ValueError,match='no values parsed'):
        load_audited_development(candidate,audit)


def test_rejects_calibration_and_final_test_rows():
    for date in ['2018-12-01T00:00:00+08:00', '2019-01-01T00:00:00+08:00']:
        with pytest.raises(ValueError,match='outside Aug-Nov'):
            prepare_series(pd.DataFrame({'time':[date], 'power':[3.0]}),'time','power','MW')


def test_timestamp_lookup_does_not_bridge_a_missing_row():
    index=pd.date_range('2018-08-31T00:00:00+08:00',periods=196,freq='15min')
    values=pd.Series(5.0,index=index)
    values=values.drop(pd.Timestamp('2018-08-31T23:00:00+08:00'))
    result=forecast(values,4)
    row=result[result.target_time==pd.Timestamp('2018-09-01T00:00:00+08:00')].iloc[0]
    assert not row.eligible and pd.isna(row.persistence_mw)


def test_twenty_four_hour_baselines_share_the_same_source():
    index=pd.date_range('2018-08-31T00:00:00+08:00',periods=196,freq='15min')
    values=pd.Series([float(i%20) for i in range(len(index))],index=index)
    result=forecast(values,96)
    valid=result[result.eligible]
    assert len(valid)>0
    assert (valid.persistence_mw==valid.seasonal_naive_mw).all()
    assert (valid.origin_time==valid.seasonal_source_time).all()


def test_invalid_generation_is_excluded_not_imputed():
    index=pd.date_range('2018-08-31T00:00:00+08:00',periods=196,freq='15min')
    values=pd.Series(5.0,index=index)
    values.loc[pd.Timestamp('2018-09-01T00:00:00+08:00')]=-0.01
    result=forecast(values,4)
    row=result[result.target_time==pd.Timestamp('2018-09-01T00:00:00+08:00')].iloc[0]
    assert not row.eligible and row.actual_mw==-0.01
