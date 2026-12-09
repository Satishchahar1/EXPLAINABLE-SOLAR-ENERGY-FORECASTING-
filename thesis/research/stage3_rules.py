"""Versioned calibration/test safeguards. Original frozen temporal_rules is preserved."""
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
import math
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'protocol'))
from temporal_rules import conformal_radius, clipped_interval, require_aware, STEP

@dataclass(frozen=True)
class IssuedInterval:
    origin: datetime
    target: datetime
    prediction: float
    alpha: float
    radius: float
    lower: float
    upper: float

@dataclass
class DelayedACI:
    """Fixed December pool; atomic, exactly-once, ordered four-step feedback."""
    scores: tuple[float,...]
    alpha: float=0.1
    gamma: float=0.005
    pending: dict=field(default_factory=dict,init=False)
    processed_targets: set=field(default_factory=set,init=False)
    last_origin: datetime|None=field(default=None,init=False)
    last_observation_event: datetime|None=field(default=None,init=False)
    last_feedback_target: datetime|None=field(default=None,init=False)
    updates: list=field(default_factory=list,init=False)

    def __post_init__(self):
        self.scores=tuple(float(s) for s in self.scores)
        conformal_radius(list(self.scores),self.alpha)
        if not math.isfinite(self.gamma) or self.gamma<=0:raise ValueError('Invalid gamma')

    def observe(self,now,observations):
        require_aware(now,*observations)
        if self.last_origin is not None and now<self.last_origin:raise ValueError('Backward observation event')
        if self.last_observation_event is not None and now<=self.last_observation_event:raise ValueError('Duplicate or backward observation event')
        for target,y in observations.items():
            if target>now:raise ValueError('Future feedback')
            if target in self.processed_targets:raise ValueError('Duplicate feedback target')
            if self.last_feedback_target is not None and target<=self.last_feedback_target:raise ValueError('Backward feedback target')
            if target not in self.pending:raise ValueError('Unissued forecast feedback')
            if y is not None and (not math.isfinite(y) or not 0<=y<=20):raise ValueError('Invalid target must be explicitly missing')
        # Validate the complete batch before mutating alpha, queue or event clocks.
        new_alpha=self.alpha;records=[]
        for target in sorted(observations):
            item=self.pending[target];y=observations[target];old=new_alpha
            if y is None:
                records.append(dict(target=target.isoformat(),observed_at=now.isoformat(),status='missing_no_update',alpha_before=old,alpha_after=old,miss=None,projection_hit=False))
            else:
                miss=int(not item.lower<=y<=item.upper)
                unprojected=old+self.gamma*(0.1-miss)
                new_alpha=min(1.,max(0.,unprojected))
                records.append(dict(target=target.isoformat(),observed_at=now.isoformat(),status='updated',miss=miss,alpha_before=old,alpha_after=new_alpha,projection_hit=unprojected<0 or unprojected>1))
        self.alpha=new_alpha;self.last_observation_event=now
        for target in observations:
            self.pending.pop(target);self.processed_targets.add(target)
        if observations:self.last_feedback_target=max(observations)
        self.updates.extend(records)

    def issue(self,origin,prediction):
        require_aware(origin)
        if self.last_origin is not None and origin<=self.last_origin:raise ValueError('Duplicate or backward origin')
        if self.last_observation_event is not None and origin<self.last_observation_event:raise ValueError('Issue before observed event')
        if any(t<=origin for t in self.pending):raise ValueError('Process all matured feedback before issuing')
        radius=conformal_radius(list(self.scores),self.alpha)
        lower,upper=clipped_interval(prediction,radius)
        item=IssuedInterval(origin,origin+4*STEP,float(np.clip(prediction,0,20)),self.alpha,radius,lower,upper)
        self.pending[item.target]=item;self.last_origin=origin
        return item

def point_metrics(y,pred):
    y=np.asarray(y,float);pred=np.asarray(pred,float)
    if y.shape!=pred.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(pred).all():raise ValueError('Invalid paired vectors')
    error=pred-y
    return {'n':len(y),'mae_mw':float(np.mean(abs(error))),'rmse_mw':float(np.sqrt(np.mean(error**2))),
            'mbe_mw':float(np.mean(error)),'nmae_percent_capacity':float(np.mean(abs(error))*5)}

def interval_metrics(y,lower,upper,alpha=.1):
    y=np.asarray(y,float);lower=np.asarray(lower,float);upper=np.asarray(upper,float)
    if y.shape!=lower.shape or y.shape!=upper.shape or not y.size:raise ValueError('Invalid interval shapes')
    if not np.isfinite(np.array([y,lower,upper])).all() or np.any(lower>upper):raise ValueError('Invalid intervals')
    if not 0<alpha<1:raise ValueError('Invalid interval alpha')
    width=upper-lower
    score=width+2/alpha*np.maximum(lower-y,0)+2/alpha*np.maximum(y-upper,0)
    picp=float(np.mean((lower<=y)&(y<=upper)))
    return {'n':len(y),'picp':picp,'coverage_gap':picp-.9,'mpiw_mw':float(width.mean()),'interval_score_mw':float(score.mean())}

def paired_day_indices(days,block_length,replicates,seed):
    days=list(days)
    require_aware(*days)
    if len(days)!=len(set(days)) or days!=sorted(days):raise ValueError('Unique ordered days required')
    if block_length not in (1,3,7):raise ValueError('Prespecified block sizes only')
    starts=[i for i in range(len(days)-block_length+1) if all(days[j+1]-days[j]==timedelta(days=1) for j in range(i,i+block_length-1))]
    if len(days)<10 or len(starts)<5:raise ValueError('Insufficient eligible days or blocks')
    rng=np.random.default_rng(seed)
    selected=rng.choice(starts,size=(replicates,math.ceil(len(days)/block_length)),replace=True)
    indices=(selected[:,:,None]+np.arange(block_length)).reshape(replicates,-1)[:,:len(days)]
    return indices,len(starts)
