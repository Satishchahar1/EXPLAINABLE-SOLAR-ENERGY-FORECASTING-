"""Executable protocol safeguards. Synthetic tests only; this is not a fitted forecaster."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal, ROUND_CEILING
import math
import random

STEP = timedelta(minutes=15)
HORIZONS = (4, 12, 96)


def require_aware(*times: datetime) -> None:
    if any(t.tzinfo is None or t.utcoffset() is None for t in times):
        raise ValueError("Timezone-aware timestamps are required")


def target_time(origin: datetime, horizon: int) -> datetime:
    require_aware(origin)
    if horizon not in HORIZONS:
        raise ValueError("The proposal permits only 4, 12 and 96 steps")
    return origin + horizon * STEP


def earliest_origin(target_block_start: datetime, horizon: int) -> datetime:
    require_aware(target_block_start)
    if horizon not in HORIZONS:
        raise ValueError("Unsupported horizon")
    return target_block_start - horizon * STEP


def eligible_training_target(label_time: datetime, block_start: datetime, horizon: int) -> bool:
    """Freeze all fitting and selection strictly before the earliest forecast origin."""
    require_aware(label_time, block_start)
    return label_time < earliest_origin(block_start, horizon)


def eligible_final_selection_target(label_time: datetime, horizon: int) -> bool:
    """Monthly September-November selection evidence must predate first December origin."""
    require_aware(label_time)
    september_start = label_time.replace(year=2018, month=9, day=1, hour=0, minute=0, second=0, microsecond=0)
    december_start = september_start.replace(month=12)
    return september_start <= label_time < earliest_origin(december_start, horizon)


def assert_oof_provenance(origin: datetime, target: datetime, horizon: int,
                          max_training_label: datetime, max_selection_label: datetime) -> None:
    require_aware(origin, target, max_training_label, max_selection_label)
    if target != target_time(origin, horizon):
        raise ValueError("Origin/target mismatch")
    if max_training_label >= origin or max_selection_label >= origin:
        raise ValueError("Training or selection used an unavailable label")


def eligible_calibration(target: datetime, january_start: datetime, horizon: int) -> bool:
    """December residuals must already exist at the earliest January origin."""
    require_aware(target, january_start)
    if (january_start.year, january_start.month, january_start.day,
            january_start.hour, january_start.minute) != (2019, 1, 1, 0, 0):
        raise ValueError("This protocol is restricted to the January 2019 test")
    december_start = january_start.replace(year=2018, month=12, day=1)
    return december_start <= target < earliest_origin(january_start, horizon)


def nwp_is_available(*, origin: datetime, target: datetime, valid_time: datetime,
                     issue_time: datetime | None, availability_time: datetime | None,
                     evidence_verified: bool) -> bool:
    if not evidence_verified or issue_time is None or availability_time is None:
        return False
    require_aware(origin, target, valid_time, issue_time, availability_time)
    return issue_time < origin and issue_time <= availability_time <= origin and valid_time == target


def lag_times(origin: datetime, lags: tuple[int, ...]) -> tuple[datetime, ...]:
    require_aware(origin)
    if any(k < 1 for k in lags):
        raise ValueError("Historical tree features are strictly before origin")
    return tuple(origin - k * STEP for k in lags)


def rolling_times(origin: datetime, window: int) -> tuple[datetime, ...]:
    if window < 2:
        raise ValueError("Sample standard deviation requires at least two observations")
    return lag_times(origin, tuple(range(window, 0, -1)))


def first_inner_training_count(study_start: datetime, outer_target_start: datetime,
                               horizon: int, maximum_history_steps: int = 96,
                               inner_blocks: int = 3, inner_block_days: int = 6) -> int:
    """Exact complete-grid feasibility, including history warmup and both horizon cutoffs."""
    require_aware(study_start, outer_target_start)
    first_training_target = study_start + (maximum_history_steps + horizon) * STEP
    outer_cutoff = earliest_origin(outer_target_start, horizon)
    first_inner_start = outer_cutoff - timedelta(days=inner_blocks * inner_block_days)
    first_inner_cutoff = earliest_origin(first_inner_start, horizon)
    return max(0, int((first_inner_cutoff - first_training_target) // STEP))


def conformal_radius(scores: list[float], alpha: float) -> float:
    """Ceil((n+1)(1-alpha)) order statistic; no linear interpolation or clamp to max."""
    if not scores or any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("Need finite nonnegative calibration scores")
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be in [0,1]")
    if alpha == 1:
        return 0.0  # Explicit proposal-projected endpoint convention: singleton interval.
    k = int(((len(scores) + 1) * (Decimal(1) - Decimal(str(alpha)))).to_integral_value(rounding=ROUND_CEILING))
    if k > len(scores):
        return math.inf
    return sorted(scores)[k - 1]


def clipped_interval(prediction: float, radius: float, capacity: float = 20.0) -> tuple[float, float]:
    if not math.isfinite(prediction) or radius < 0 or math.isnan(radius) or capacity <= 0:
        raise ValueError("Invalid interval input")
    center = min(capacity, max(0.0, prediction))
    return max(0.0, center - radius), min(capacity, center + radius)


@dataclass
class PendingForecast:
    origin: datetime
    target: datetime
    lower: float
    upper: float


@dataclass
class DelayedACI:
    """Four-step ACI with fixed score pool. Outcomes are supplied only when observed."""
    scores: list[float]
    alpha: float = 0.1
    gamma: float = 0.005
    pending: list[PendingForecast] = field(default_factory=list)
    processed_targets: set[datetime] = field(default_factory=set)
    last_origin: datetime | None = None
    last_observation_event: datetime | None = None
    updates: list[dict] = field(default_factory=list)

    def observe(self, now: datetime, observations: dict[datetime, float | None]) -> None:
        require_aware(now, *observations.keys())
        if any(t > now for t in observations):
            raise ValueError("Future observations cannot be supplied")
        if self.last_origin is not None and now < self.last_origin:
            raise ValueError("The event stream cannot move backwards")
        if self.last_observation_event is not None and now < self.last_observation_event:
            raise ValueError("Observation time cannot move backwards")
        self.last_observation_event = now
        remaining = []
        for item in sorted(self.pending, key=lambda x: x.target):
            if item.target > now or item.target not in observations:
                remaining.append(item)
                continue
            if item.target in self.processed_targets:
                raise ValueError("Duplicate feedback update")
            self.processed_targets.add(item.target)
            y = observations[item.target]
            if y is None:
                self.updates.append({"target": item.target.isoformat(), "status": "missing_no_update"})
                continue
            if not math.isfinite(y) or not 0 <= y <= 20:
                raise ValueError("Invalid target must be treated as missing")
            miss = int(not item.lower <= y <= item.upper)
            old = self.alpha
            self.alpha = min(1.0, max(0.0, self.alpha + self.gamma * (0.1 - miss)))
            self.updates.append({"target": item.target.isoformat(), "observed_at": now.isoformat(),
                                 "miss": miss, "alpha_before": old, "alpha_after": self.alpha})
        self.pending = remaining

    def issue(self, origin: datetime, prediction: float) -> tuple[float, float]:
        require_aware(origin)
        if self.last_origin is not None and origin <= self.last_origin:
            raise ValueError("Issue each increasing origin once")
        if self.last_observation_event is not None and origin < self.last_observation_event:
            raise ValueError("Cannot issue a historical prediction after seeing newer outcomes")
        interval = clipped_interval(prediction, conformal_radius(self.scores, self.alpha))
        self.pending.append(PendingForecast(origin, target_time(origin, 4), *interval))
        self.last_origin = origin
        return interval


def common_cohort(*model_ids: list[str]) -> list[str]:
    if not model_ids:
        raise ValueError("Need model row-id lists")
    if any(len(ids) != len(set(ids)) for ids in model_ids):
        raise ValueError("Duplicate row ids can silently duplicate paired observations")
    common = set(model_ids[0]).intersection(*map(set, model_ids[1:]))
    return [i for i in model_ids[0] if i in common]


def moving_day_blocks(days: list[datetime], block_length: int, seed: int) -> list[int]:
    """Non-wrapping moving blocks over consecutive calendar days; shared paired index."""
    require_aware(*days)
    if len(days) != len(set(days)) or days != sorted(days):
        raise ValueError("Unique ordered calendar days required")
    if not 1 <= block_length <= len(days):
        raise ValueError("Invalid block length")
    starts = [i for i in range(len(days) - block_length + 1)
              if all(days[j + 1] - days[j] == timedelta(days=1)
                     for j in range(i, i + block_length - 1))]
    if not starts:
        raise ValueError("No consecutive eligible blocks; do not stitch a missing day")
    rng = random.Random(seed)
    result = []
    while len(result) < len(days):
        start = rng.choice(starts)
        result.extend(range(start, start + block_length))
    return result[:len(days)]
