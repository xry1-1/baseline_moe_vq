"""Observed active durations, serializable rolling loss/time, and explicit ETA scope."""
from __future__ import annotations

from collections import deque
from contextlib import contextmanager
import math
import time

import torch


def should_log(step: int) -> bool:
    return step > 0 and (step % 100 == 0 if step <= 1000 else step % 1000 == 0)


@contextmanager
def timed_section(device=None):
    """Yield {'seconds':...}; measure monotonic elapsed with CUDA boundary sync.

    Task5 must time each logical update around data waiting plus perform_update
    and pass that outer elapsed to record_update. Outside-update validation,
    checkpoint, I/O and other events are measured separately. Do not double-count
    data waiting as overhead or nest overhead inside the logical update timer.
    """
    device = torch.device(device) if device is not None else None
    if device is not None and device.type == 'cuda':
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    result = {}
    try:
        yield result
    finally:
        if device is not None and device.type == 'cuda':
            torch.cuda.synchronize(device)
        result['seconds'] = time.perf_counter() - started


def _finite_nonnegative(value, name):
    if isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value) or value < 0:
        raise ValueError(f'{name} must be finite and nonnegative')
    return float(value)


def _count(value, name, minimum=0):
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f'{name} must be an integer >= {minimum}')
    return value


class TrainingClock:
    """No wall timestamps, sleeps, threads or output; downtime is never inferred.

    record_update follows a successful optimizer update; seconds must include
    caller data waiting. loss_sum is SSE, not mean loss. report(step,total)
    requires step==recorded successful updates. Optional remaining_overhead
    maps io/validation/checkpoint/other to future event counts, supplied by the
    caller's schedule. Measured per-event means enter total ETA; missing event
    counts or required unmeasured costs leave the total unknown. Durations since
    the last saved state may be lost on power failure and are explicitly unknown.
    """
    def __init__(self):
        self._updates = deque(maxlen=1000)
        self._count = 0
        self._seconds = 0.0
        self._loss_sum = 0.0
        self._hidden_count = 0
        self._overheads = {key: 0.0 for key in ('io', 'validation', 'checkpoint', 'other')}
        self._overhead_counts = {key: 0 for key in self._overheads}
        self._measured = set()

    def record_update(self, seconds: float, loss_sum: float, hidden_count: int):
        seconds = _finite_nonnegative(seconds, 'seconds')
        loss_sum = _finite_nonnegative(loss_sum, 'loss_sum')
        hidden_count = _count(hidden_count, 'hidden_count', 1)
        self._updates.append((seconds, loss_sum, hidden_count))
        self._count += 1
        self._seconds += seconds
        self._loss_sum += loss_sum
        self._hidden_count += hidden_count

    def record_overhead(self, kind: str, seconds: float):
        if kind not in self._overheads:
            raise ValueError('overhead kind must be io, validation, checkpoint, or other')
        seconds = _finite_nonnegative(seconds, 'seconds')
        self._overheads[kind] += seconds
        self._overhead_counts[kind] += 1
        self._measured.add(kind)

    def report(self, step: int, total: int, *, remaining_overhead: dict | None = None) -> dict:
        _count(step, 'step')
        _count(total, 'total')
        if step != self._count or total < step:
            raise ValueError('step must equal clock completed_updates and be <= total')
        n = len(self._updates)
        mean = sum(row[0] for row in self._updates) / n if n else None
        hidden = sum(row[2] for row in self._updates)
        remaining = (total - step) * mean if mean is not None else (0.0 if total == step else None)
        budget = {} if remaining_overhead is None else remaining_overhead
        if not isinstance(budget, dict) or not set(budget) <= set(self._overheads):
            raise ValueError('remaining_overhead must map known categories to event counts')
        for kind, event_count in budget.items():
            _count(event_count, f'remaining_overhead[{kind}]')
        overhead_remaining = {}
        for kind in self._overheads:
            event_count = budget.get(kind)
            if event_count == 0:
                overhead_remaining[kind] = 0.0
            elif event_count is not None and self._overhead_counts[kind]:
                overhead_remaining[kind] = (self._overheads[kind]
                                            / self._overhead_counts[kind] * event_count)
            else:
                overhead_remaining[kind] = None
        unknown = sorted(kind for kind, value in overhead_remaining.items() if value is None)
        known_remaining = (remaining + sum(value for value in overhead_remaining.values() if value is not None)
                           if remaining is not None else None)
        total_remaining = known_remaining if not unknown else None
        active = self._seconds + sum(self._overheads.values())
        return dict(completed_updates=self._count, total_updates=total,
                    window_count=n, window_mean_seconds=mean,
                    window_loss=sum(row[1] for row in self._updates) / hidden if hidden else None,
                    update_seconds=self._seconds, loss_sum=self._loss_sum,
                    hidden_count=self._hidden_count, overhead_seconds=dict(self._overheads),
                    overhead_event_counts=dict(self._overhead_counts),
                    recorded_active_seconds=active,
                    remaining_update_seconds=remaining,
                    estimated_total_update_seconds=self._seconds + remaining if remaining is not None else None,
                    remaining_overhead_seconds=overhead_remaining,
                    known_remaining_seconds=known_remaining,
                    remaining_seconds=total_remaining,
                    estimated_total_seconds=active + total_remaining if total_remaining is not None else None,
                    unknown_overheads=unknown,
                    eta_excludes_unknown_overheads=bool(unknown),
                    eta_scope='recent_update_mean_plus_measured_event_means_times_caller_event_counts',
                    downtime_included=False, unmeasured_tail_seconds=None,
                    duration_scope='recorded_updates_and_reported_overheads_only')

    def state_dict(self) -> dict:
        return dict(schema='moment-training-clock-v1', window_updates=1000,
                    updates=[list(row) for row in self._updates],
                    completed_updates=self._count, update_seconds=self._seconds,
                    loss_sum=self._loss_sum, hidden_count=self._hidden_count,
                    overhead_seconds=dict(self._overheads),
                    overhead_event_counts=dict(self._overhead_counts),
                    measured_overheads=sorted(self._measured))

    def load_state_dict(self, state: dict):
        # Validate all fields before replacing live cumulative state.
        if state.get('schema') != 'moment-training-clock-v1' or state.get('window_updates') != 1000:
            raise ValueError('Unsupported timing state schema or window')
        count = _count(state['completed_updates'], 'completed_updates')
        seconds = _finite_nonnegative(state['update_seconds'], 'update_seconds')
        loss_sum = _finite_nonnegative(state['loss_sum'], 'loss_sum')
        hidden = _count(state['hidden_count'], 'hidden_count')
        updates = []
        for row in state['updates']:
            if len(row) != 3:
                raise ValueError('Malformed timing update')
            updates.append((_finite_nonnegative(row[0], 'seconds'),
                            _finite_nonnegative(row[1], 'loss_sum'),
                            _count(row[2], 'hidden_count', 1)))
        if len(updates) != min(count, 1000):
            raise ValueError('Timing window length differs from completed updates')
        for index, cumulative in enumerate((seconds, loss_sum, hidden)):
            window_sum = sum(row[index] for row in updates)
            if cumulative < window_sum and not math.isclose(cumulative, window_sum, rel_tol=1e-12):
                raise ValueError('Timing cumulative totals are smaller than window')
            if count <= 1000 and not math.isclose(cumulative, window_sum, rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError('Timing cumulative totals differ from complete window')
        if set(state['overhead_seconds']) != set(self._overheads):
            raise ValueError('Timing overhead categories differ')
        overheads = {key: _finite_nonnegative(value, key)
                     for key, value in state['overhead_seconds'].items()}
        if set(state['overhead_event_counts']) != set(overheads):
            raise ValueError('Timing overhead count categories differ')
        overhead_counts = {key: _count(value, f'overhead_event_counts[{key}]')
                           for key, value in state['overhead_event_counts'].items()}
        if any(overhead_counts[key] == 0 and value != 0 for key, value in overheads.items()):
            raise ValueError('Timing overhead duration without observed event')
        measured = set(state['measured_overheads'])
        if measured != {key for key, count in overhead_counts.items() if count > 0}:
            raise ValueError('Timing measured overhead categories differ')
        self._updates = deque(updates, maxlen=1000)
        self._count, self._seconds = count, seconds
        self._loss_sum, self._hidden_count = loss_sum, hidden
        self._overheads, self._measured = overheads, measured
        self._overhead_counts = overhead_counts
