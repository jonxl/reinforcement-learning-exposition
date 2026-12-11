"""Optional runner-owned benchmark measurements; never alter learning or its RNGs."""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
import time

import numpy as np
import torch

SUCCESS_THRESHOLDS = (0.01, 0.05, 0.10)
PATH_STEPS = 40  # traced paths keep x0..x40, the length of the exact optimal path in the problem figure
_current = ContextVar('benchmark_telemetry', default=None)
# Process-wide, never reset: seed-steps trained so far. The worker heartbeat thread
# publishes it, so the scheduler can measure total throughput on a device.
_seed_steps = 0
_probe = None  # Active compute probe (see probing), or None during real training.


class ProbeFinished(BaseException):
    """Ends a throughput probe from inside any training loop (not an Exception, so never swallowed)."""


def seed_steps():
    return _seed_steps


@contextmanager
def probing(settle, window, min_calls=8):
    """Time steady training: skip `settle` seconds after the first step, then measure `window` seconds."""
    global _probe
    _probe = dict(settle=settle, window=window, min_calls=min_calls,
                  first=None, start=None, start_steps=0, calls=0, end=None, steps=0)
    try:
        yield _probe
    finally:
        _probe = None


class Measurements:
    def __init__(self, seeds, problem, device='cpu', paths=False):
        self.count = len(seeds)
        self.device = device
        self.started = time.perf_counter()
        self.evaluation_seconds = 0.
        self.rows = []
        self.observations = None
        self.active_steps = np.zeros(self.count,dtype=np.int64)
        self.first_failure = np.full(self.count,-1,dtype=np.int64)
        self.failure_reason = np.full(self.count,'',dtype='<U64')
        self.horizon = 64
        self.states = np.full((self.count,self.horizon,problem.n_state),np.nan)
        self.controls = np.full((self.count,self.horizon,problem.n_control),np.nan)
        self.trajectory_checkpoint = np.full(self.count,-1,dtype=np.int64)
        self.paths = paths  # keep every checkpoint's greedy path (--traces), not only the latest

    def synchronize(self):
        if str(self.device).startswith('cuda'):
            torch.cuda.synchronize(self.device)

    def export(self, result):
        if not self.rows:
            return {}  # Historical scalar reproduction has its own instrumentation.
        if not np.array_equal([r['step'] for r in self.rows],result['steps']):
            raise ValueError('Telemetry checkpoints do not match training checkpoints')
        output = {key:np.stack([r[key] for r in self.rows],axis=1)
                  for key in self.rows[0] if key != 'step'}
        output.update(trajectory_states=self.states,trajectory_actions=self.controls,
            trajectory_checkpoint=self.trajectory_checkpoint,
            failure_step=self.first_failure,failure_reason=self.failure_reason)
        output['measurement_protocol'] = dict(
            version=1,success_thresholds=list(SUCCESS_THRESHOLDS),
            clock='monotonic seconds; synchronized at checkpoint boundaries on CUDA',
            timing='batch elapsed includes initialization and evaluation; training excludes checkpoint scoring',
            active_interactions='transitions collected while the seed was active, including the failing rollout block',
            failure_step='first detected training failure; -1 means none observed; PPO detects at rollout boundaries',
            trajectory='first 64 pre-action states/actions of the latest observed checkpoint; first fixed planner stream',
            evaluation_cost='raw evaluated cost, averaged across fixed planner streams; missing evaluations are NaN')
        if self.paths:
            output['measurement_protocol']['paths'] = ('states x0..x40 of the greedy evaluation rollout '
                'at every checkpoint (--traces); first planner stream; NaN where a checkpoint observed no rollout')
        return output


@contextmanager
def collect(seeds, problem, device='cpu', paths=False):
    measurements = Measurements(seeds,problem,device,paths)
    token = _current.set(measurements)
    try:
        yield measurements
    finally:
        _current.reset(token)


def checkpoint(step_of=lambda step: step):
    """Decorate an algorithm's existing score function, without additional evaluations."""
    def decorate(function):
        @wraps(function)
        def wrapped(step, *args, **kwargs):
            audit = _current.get()
            if audit is None:
                return function(step,*args,**kwargs)
            audit.synchronize()
            start = time.perf_counter()
            audit.observations = []
            try:
                value = function(step,*args,**kwargs)
                audit.synchronize()
                now = time.perf_counter()
                audit.evaluation_seconds += now-start
                costs = np.zeros(audit.count)
                counts = np.zeros(audit.count,dtype=int)
                diverged = np.zeros(audit.count,dtype=bool)
                path = (np.full((audit.count,PATH_STEPS+1,audit.states.shape[2]),np.nan,dtype=np.float32)
                        if audit.paths else None)
                for ids,cost,failed,states,actions in audit.observations:
                    first = counts[ids] == 0
                    costs[ids] += cost
                    counts[ids] += 1
                    diverged[ids] |= failed
                    if states is not None:
                        chosen = ids[first]
                        length = min(audit.horizon,states.shape[1])
                        audit.states[chosen] = np.nan
                        audit.controls[chosen] = np.nan
                        audit.states[chosen,:length] = states[first,:length]
                        audit.controls[chosen,:length] = actions[first,:length]
                        audit.trajectory_checkpoint[chosen] = step_of(step)
                        if path is not None:
                            length = min(PATH_STEPS+1,states.shape[1])
                            path[chosen,:length] = states[first,:length]
                costs = np.divide(costs,counts,out=np.full(audit.count,np.nan),where=counts>0)
                audit.rows.append(dict(step=step_of(step),
                    checkpoint_clock_seconds=np.full(audit.count,now),
                    batch_elapsed_seconds=np.full(audit.count,now-audit.started),
                    training_seconds=np.full(audit.count,now-audit.started-audit.evaluation_seconds),
                    evaluation_seconds=np.full(audit.count,audit.evaluation_seconds),
                    evaluation_cost=costs,evaluation_observed=counts>0,
                    measured_evaluation_diverged=diverged,
                    training_failed=audit.first_failure>=0,
                    scheduled_interactions=np.full(audit.count,step_of(step),dtype=np.int64),
                    active_interactions=audit.active_steps.copy(),
                    **({} if path is None else {'paths': path})))
                return value
            finally:
                audit.observations = None
        return wrapped
    return decorate


def enabled():
    audit = _current.get()
    return audit is not None and audit.observations is not None


def observe(evaluation, indices=None, streams=1):
    audit = _current.get()
    if audit is None or audit.observations is None:
        return
    count = len(evaluation['J'])//streams
    ids = np.arange(count) if indices is None else np.asarray(indices)
    if len(ids) != count or (len(ids) and ids.max() >= audit.count):
        raise ValueError('Evaluation seed mapping does not match telemetry')
    cost = np.asarray(evaluation['J']).reshape(count,streams).mean(1)
    failed = np.asarray(evaluation['diverged']).reshape(count,streams).any(1)
    states,actions = evaluation.get('states'),evaluation.get('controls')
    if states is not None:
        # Copy only a short trajectory; never retain an entire evaluator allocation.
        states = states[:audit.horizon].reshape(-1,count,streams,states.shape[-1])[:,:,0].transpose(1,0,2).copy()
        actions = actions[:audit.horizon].reshape(-1,count,streams,actions.shape[-1])[:,:,0].transpose(1,0,2).copy()
    audit.observations.append((ids,cost,failed,states,actions))


def interactions(count, alive):
    global _seed_steps
    alive = np.asarray(alive,dtype=np.int64)
    _seed_steps += int(alive.sum())*count
    audit = _current.get()
    if audit is not None:
        audit.active_steps += alive*count
    if _probe is not None:
        _probe_step()


def _probe_step():
    now = time.monotonic()
    probe = _probe
    if probe['first'] is None:
        probe['first'] = now
    elif probe['start'] is None and now-probe['first'] >= probe['settle']:
        probe['start'], probe['start_steps'] = now, _seed_steps
    elif probe['start'] is not None:
        probe['calls'] += 1
        if now-probe['start'] >= probe['window'] and probe['calls'] >= probe['min_calls']:
            probe['end'], probe['steps'] = now, _seed_steps-probe['start_steps']
            raise ProbeFinished


def failure(step, failed, reason):
    audit = _current.get()
    if audit is not None:
        first = np.asarray(failed)&(audit.first_failure<0)
        audit.first_failure[first] = step
        audit.failure_reason[first] = reason
