"""Adversarial synthetic and development-only checks; never opens held-out values."""
from copy import deepcopy
from datetime import datetime,timedelta,timezone
import math
import numpy as np
import pandas as pd
import pytest
from stage3_rules import DelayedACI,point_metrics,interval_metrics,paired_day_indices,conformal_radius,STEP
from stage3_features import build_stage_features
from feature_engine import _build_from_frame,load_development,feature_groups,LMD_COLUMNS

B=datetime(2018,12,31,23,tzinfo=timezone(timedelta(hours=8)))

def test_duplicate_feedback_now_fails_without_mutation():
    a=DelayedACI([1]*100);a.issue(B,10);a.observe(B+4*STEP,{B+4*STEP:10})
    before=deepcopy(a)
    with pytest.raises(ValueError,match='Duplicate feedback'):a.observe(B+5*STEP,{B+4*STEP:10})
    assert a==before

@pytest.mark.parametrize('bad',[float('nan'),float('inf'),-1,21])
def test_invalid_batch_is_atomic(bad):
    a=DelayedACI([1]*100);a.issue(B,10);a.issue(B+STEP,10);before=deepcopy(a)
    with pytest.raises(ValueError):a.observe(B+5*STEP,{B+4*STEP:20,B+5*STEP:bad})
    assert a==before

def test_exact_four_step_delay_and_issued_interval_feedback():
    a=DelayedACI([1]*100);issued=a.issue(B,10)
    for i in range(1,4):a.observe(B+i*STEP,{});a.issue(B+i*STEP,10)
    assert a.alpha==.1
    before=deepcopy(a)
    with pytest.raises(ValueError):a.observe(B+3*STEP+timedelta(seconds=1),{issued.target:20})
    assert a==before
    a.observe(B+4*STEP,{issued.target:20});next_item=a.issue(B+4*STEP,10)
    assert next_item.alpha==pytest.approx(.0955)
    assert issued.alpha==.1 and (issued.lower,issued.upper)==(9,11)

def test_missing_feedback_consumed_once_no_midnight_reset_and_pool_immutable():
    original=[1]*100;a=DelayedACI(original,alpha=.08);original[0]=100
    a.issue(B,10);a.observe(B+4*STEP,{B+4*STEP:None})
    assert a.alpha==.08 and a.scores==(1.,)*100
    assert a.updates[-1]['status']=='missing_no_update'
    assert a.issue(B+4*STEP,10).alpha==.08
    with pytest.raises(ValueError):a.observe(B+5*STEP,{B+4*STEP:10})

def test_unissued_backward_and_unprocessed_events_rejected():
    a=DelayedACI([1]*100);a.issue(B,10)
    with pytest.raises(ValueError):a.observe(B-STEP,{})
    with pytest.raises(ValueError):a.observe(B,{B:10})
    a.observe(B,{})
    with pytest.raises(ValueError):a.observe(B,{})
    with pytest.raises(ValueError):a.issue(B,10)
    with pytest.raises(ValueError,match='matured'):a.issue(B+4*STEP,10)

def test_feedback_sorted_but_backwards_late_target_rejected():
    a=DelayedACI([1]*100);a.issue(B,10);a.issue(B+STEP,10)
    a.observe(B+5*STEP,{B+5*STEP:20,B+4*STEP:10})
    assert [r['target'] for r in a.updates]==[(B+4*STEP).isoformat(),(B+5*STEP).isoformat()]
    b=DelayedACI([1]*100);b.issue(B,10);b.issue(B+STEP,10)
    b.observe(B+5*STEP,{B+5*STEP:20})
    with pytest.raises(ValueError,match='Backward feedback'):b.observe(B+6*STEP,{B+4*STEP:20})

@pytest.mark.parametrize('alpha,expected',[(0,(0,20)),(1,(10,10))])
def test_endpoint_intervals(alpha,expected):
    a=DelayedACI([1]*100,alpha=alpha);x=a.issue(B,10)
    assert (x.lower,x.upper)==expected

def test_projection_is_recorded():
    a=DelayedACI([0]*1000,alpha=.001);a.issue(B,10);a.observe(B+4*STEP,{B+4*STEP:20})
    assert a.alpha==0 and a.updates[-1]['projection_hit']
    b=DelayedACI([0]*100,alpha=.9999);b.issue(B,10);b.observe(B+4*STEP,{B+4*STEP:10})
    assert b.alpha==1 and b.updates[-1]['projection_hit']

def test_conformal_rank_and_interval_score_independent_hand_example():
    assert conformal_radius(list(range(1,20)),.1)==18
    assert math.isinf(conformal_radius([1]*8,.1))
    m=interval_metrics([2,7,5],[3,3,3],[6,6,6])
    assert m['picp']==pytest.approx(1/3)
    assert m['mpiw_mw']==3 and m['interval_score_mw']==pytest.approx(49/3)
    p=point_metrics([0,0],[0,4]);assert p['rmse_mw']==pytest.approx(math.sqrt(8))
    assert p['mae_mw']==2 and p['mbe_mw']==2 and p['nmae_percent_capacity']==10

@pytest.mark.parametrize('block',[1,3,7])
def test_blocks_keep_consecutive_order_pairing_and_seed(block):
    days=[B.replace(hour=0)+timedelta(days=i) for i in range(31)]
    indices,count=paired_day_indices(days,block,2000,1229678)
    assert indices.shape==(2000,31) and count==32-block
    np.testing.assert_array_equal(indices,paired_day_indices(days,block,2000,1229678)[0])
    for start in range(0,31,block):
        piece=indices[:,start:min(31,start+block)]
        assert np.all(np.diff(piece,axis=1)==1)
    values=np.arange(31);assert np.all((values+2)[indices]-values[indices]==2)

def test_blocks_do_not_stitch_gaps_or_fake_sufficiency():
    days=[B.replace(hour=0)+timedelta(days=i*2) for i in range(31)]
    with pytest.raises(ValueError):paired_day_indices(days,3,2000,1)
    with pytest.raises(ValueError):paired_day_indices(days[:9],1,2000,1)

@pytest.mark.parametrize('h',[4,12,96])
def test_extended_features_exactly_match_frozen_development(h):
    frame=load_development()
    pd.testing.assert_frame_equal(build_stage_features(frame,h),_build_from_frame(frame,h))

@pytest.mark.parametrize('h',[4,12,96])
def test_future_poison_does_not_change_origin_features(h):
    idx=pd.date_range('2018-12-28',periods=5*96,freq='15min',tz='Asia/Shanghai')
    frame=pd.DataFrame({c:np.arange(len(idx))*.001+1 for c in ['power']+LMD_COLUMNS},index=idx)
    origin=idx[200];target=origin+h*pd.Timedelta(minutes=15)
    before=build_stage_features(frame,h,return_all=True)
    poisoned=frame.copy();poisoned.loc[poisoned.index>=origin]=17
    after=build_stage_features(poisoned,h,return_all=True)
    np.testing.assert_array_equal(before.loc[target,feature_groups['F3']].to_numpy(),after.loc[target,feature_groups['F3']].to_numpy())
    assert before.loc[target,'y']!=after.loc[target,'y']

def test_extended_features_reject_out_of_scope_and_irregular_grid():
    frame=load_development().iloc[:200].copy()
    with pytest.raises(ValueError):build_stage_features(frame.iloc[[0,2]],4)
    frame.index=frame.index-pd.Timedelta(days=31)
    with pytest.raises(ValueError):build_stage_features(frame,4)
