"""Boundary, search-budget and orchestration checks; no heavy model training."""
import numpy as np
import pandas as pd
import pytest
from tree_runner import candidates, inner_blocks, monthly_blocks, partitions, choose_group, choose_candidate, metrics, stamp, make_model, FAMILIES

@pytest.mark.parametrize('h',[4,12,96])
def test_fixed_unique_search_budget(h):
    import json
    for family in FAMILIES:
        pool=candidates(family,h)
        assert len(pool)==16
        assert len(set(json.dumps(p,sort_keys=True) for p in pool))==16
        assert pool==candidates(family,h)

@pytest.mark.parametrize('h',[4,12,96])
def test_first_inner_counts_include_both_purges(h):
    begin=stamp('2018-08-01')+pd.Timedelta(minutes=15*(96+h))
    idx=pd.date_range(begin,stamp('2018-12-01'),freq='15min',inclusive='left')
    frame=pd.DataFrame({'origin_time':idx-pd.Timedelta(minutes=h*15)},index=idx)
    b,e=inner_blocks(stamp('2018-09-01'),h)[0]
    train,valid,cutoff=partitions(frame,b,e,h)
    assert len(train)=={4:1140,12:1116,96:864}[h]
    assert len(valid)==576
    assert train.index.max()<valid.origin_time.min()
    assert cutoff==b-pd.Timedelta(minutes=15*h)

@pytest.mark.parametrize('h',[4,12,96])
def test_final_selection_tail_is_excluded(h):
    blocks=monthly_blocks(h,final=True)
    assert blocks[-1][1]==stamp('2018-12-01')-pd.Timedelta(minutes=15*h)
    assert monthly_blocks(h,False)[-1][1]==stamp('2018-12-01')

def test_feature_tie_prefers_smaller_group_within_tolerance():
    rows=[{'group':'F1','mean_mae':1.0000005,'std_mae':1,'status':'ok'},
          {'group':'F2','mean_mae':1.0,'std_mae':0,'status':'ok'},
          {'group':'F3','mean_mae':None,'std_mae':None,'status':'failed'}]
    assert choose_group(rows)=='F1'
    with pytest.raises(RuntimeError):choose_group([rows[-1]])

def test_failed_search_slot_cannot_rank_and_ties_stable():
    rows=[{'candidate_id':i,'mean_mae':1.,'std_mae':.1,'status':'ok'} for i in [3,0,2]]
    rows.append({'candidate_id':1,'mean_mae':None,'std_mae':None,'status':'failed'})
    assert choose_candidate(rows)==0
    with pytest.raises(RuntimeError):choose_candidate([rows[-1]])

def test_metrics_bias_sign_and_capacity_units():
    out=metrics([1,3],[3,2])
    assert out['mae_mw']==1.5 and out['mbe_mw']==.5
    assert out['rmse_mw']==np.sqrt(2.5) and out['nmae_percent_capacity']==7.5

@pytest.mark.parametrize('family',FAMILIES)
def test_estimator_budget_and_no_early_stopping(family):
    model=make_model(family,candidates(family,4)[0]);p=model.get_params()
    assert p.get('n_jobs',p.get('thread_count'))==8
    assert p.get('early_stopping_rounds') is None

def test_insufficient_history_fails_before_fit():
    idx=pd.date_range(stamp('2018-09-01'),periods=400,freq='15min')
    frame=pd.DataFrame({'origin_time':idx-pd.Timedelta(hours=1)},index=idx)
    with pytest.raises(ValueError):partitions(frame,idx[10],idx[-1],4)
