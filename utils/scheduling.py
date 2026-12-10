"""Problem queues feeding bounded CPU and GPU batch workers."""

from collections import Counter, OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from threading import Event, Lock, RLock, Thread
import multiprocessing as mp
import gc
import json
import os
import signal
import sys
import time
import traceback

import numpy as np

from algos.families import get_algorithm
from utils import envs, gpu, optim, resources, rollouts
from utils.progress import ComparisonProgress

# Live compute probe: before a GPU batch starts, train throwaway seeds briefly next to
# whatever already runs and measure the device's total seed-steps per second.
PROBE_SETTLE = 5.    # seconds skipped after the probe's first training step
PROBE_WINDOW = 10.   # seconds measured
PROBE_GAIN = 1.1     # more work must raise total throughput by at least 10%
STEADY_WAIT = 30.    # longest wait for running batches to leave warmup before measuring
# Batch sizes earlier runs chose, per GPU model and configuration: the next run's probe starts there.
# Algorithms whose seeds of different problems (same config, shape and discount) train in one
# large batch: their training sees a problem only through batched calls (envs.MixedProblem).
POOLED = ('ppo-nn', 'ppo-lg', 'td3-nn', 'td3-lg', 'sac-nn', 'ddpg-nn', 'td-mpc2-nn')
FULL_BATCH = 0.9  # a large batch this close to its size counts as full for growing it
JOIN_WAIT = 10.   # seconds without a new problem before a pool stops waiting for the rest
PROBE_SIZES = Path(os.environ.get('XDG_CACHE_HOME', Path.home()/'.cache'))/'rl-exposition'/'probe_sizes.json'


SEED_COSTS = PROBE_SIZES.with_name('seed_costs.json')  # measured memory per seed, same keys


def _load_costs():
    try:
        return {k: resources.SeedCost(**v) for k, v in json.loads(SEED_COSTS.read_text()).items()}
    except (OSError, ValueError, AttributeError, TypeError):
        return {}


def _load_sizes():
    try:
        return {k: int(v) for k, v in json.loads(PROBE_SIZES.read_text()).items()}
    except (OSError, ValueError, AttributeError):
        return {}  # No file yet, or unreadable: probe from the first size.


def _worker_main(connection, path, device, compile_threads):
    if os.name == 'nt':
        from platform_support.windows import worker_job
        job_handle = worker_job()  # Retained until OS process teardown.
    # Own a process group so interruption also stops compiler descendants.
    if hasattr(os, 'setsid'):
        os.setsid()
    optim.configure_worker_compilation(compile_threads)
    stop = Event()
    sample_lock = RLock()

    def publish():
        with sample_lock:
            resources.publish_worker(path, device)

    def sample():
        while not stop.wait(1):
            try:
                publish()
            except OSError:
                pass

    thread = Thread(target=sample, daemon=True)
    try:
        publish()
        thread.start()
        connection.send(('ready', None))
        while True:
            command = connection.recv()
            if command is None:
                break
            function, args = command
            try:
                gpu.reset_peak(device)  # The next published peak belongs to this batch.
                result = function(*args)
                connection.send(('result', result))
                del result
            except BaseException:
                connection.send(('error', traceback.format_exc()))
            finally:
                del function, args, command
                gc.collect()
                gpu.release_worker_cache(device)
                publish()
            connection.send(('clean', None))
    except (EOFError, BrokenPipeError):
        pass
    finally:
        stop.set()
        if thread.is_alive():
            thread.join()
        connection.close()


class Worker:
    """One explicitly assigned process, with a private command/result pipe."""
    def __init__(self, device, path, changed, compile_threads=1):
        self.device, self.path, self.changed = device, path, changed
        self.state = 'starting'
        self.future = None
        self.compatibility = None
        self.baseline = resources.MemoryNeed(0)
        self.peak_ram = 0  # Highest sampled PSS during the current batch.
        self.idle_since = self.started = self.batch_started = time.monotonic()
        self.startup_seconds = None
        context = mp.get_context('spawn')
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_worker_main, args=(child, path, device, compile_threads))
        self.process.start()
        child.close()
        self.monitor = Thread(target=self._listen, daemon=True)
        self.monitor.start()

    def _listen(self):
        payload, error = None, None
        try:
            while True:
                if not self.connection.poll(.5):
                    if not self.process.is_alive():
                        break
                    continue
                event, value = self.connection.recv()
                if event == 'ready':
                    self.startup_seconds = time.monotonic()-self.started
                    record = resources.fresh_record(self.path)
                    self.baseline = resources.MemoryNeed(resources.process_tree_memory(self.process.pid),
                                                         record.get('gpu_reserved', 0))
                    self.state = 'running' if self.future else 'ready'
                elif event == 'result':
                    payload = value
                elif event == 'error':
                    error = RuntimeError(value)
                elif event == 'clean':
                    self.state = 'saving'
                    if error is not None:
                        self.future.set_exception(error)
                    else:
                        self.future.set_result(payload)
                    payload, error = None, None
                self.changed()
        except (EOFError, OSError):
            pass
        finally:
            self.process.join(timeout=2)
            if self.process.is_alive():
                self.process.kill()
                self.process.join(timeout=2)
            # A crashed worker may leave compiler descendants holding its pipe.
            if hasattr(os, 'killpg'):
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            self.state = 'stopped'
            if self.future is not None and not self.future.done():
                self.future.set_exception(RuntimeError(f'Worker {self.process.pid} exited ({self.process.exitcode})'))
            self.connection.close()
            Path(self.path).unlink(missing_ok=True)
            self.changed()

    def submit(self, function, args, compatibility=None):
        self.future = Future()
        self.compatibility = compatibility
        self.peak_ram = 0
        self.batch_started = time.monotonic()
        if self.state != 'starting':
            self.state = 'running'
        self.connection.send((function, args))
        return self.future

    def saved(self):
        if self.state != 'stopped':
            self.future = None
            self.state = 'idle'
            self.idle_since = time.monotonic()

    def retire(self):
        if self.state not in ('ready', 'idle'):
            return False
        self.state = 'retiring'
        try:
            self.connection.send(None)
        except (BrokenPipeError, OSError):
            pass
        return True

    def terminate(self):
        if os.name == 'nt':
            if self.process.is_alive():
                self.process.terminate()  # Job Object also stops compiler children.
            self.monitor.join(timeout=2)
            return
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if not self.process.is_alive():
                break
            try:
                if hasattr(os, 'killpg') and os.getpgid(self.process.pid) == self.process.pid:
                    os.killpg(self.process.pid, sig)
                elif sig == signal.SIGTERM:
                    self.process.terminate()
                else:
                    self.process.kill()
            except ProcessLookupError:
                break
            # The monitor owns process.join(), avoiding concurrent waitpid races.
            self.monitor.join(timeout=2)


class WorkerPool:
    def __init__(self, max_workers, device, directory, changed, compile_threads=1):
        self._max_workers = max_workers
        self.device, self.directory, self.changed = device, directory, changed
        self.compile_threads = compile_threads
        self.workers = []
        self.counter = 0

    def idle(self, compatibility=None):
        candidates = [w for w in self.workers if w.state in ('ready', 'idle')]
        return min(candidates, key=lambda w: (w.compatibility != compatibility, w.idle_since), default=None)

    def capacity(self):
        return sum(w.state != 'stopped' for w in self.workers) < self._max_workers

    def create(self):
        self.counter += 1
        worker = Worker(self.device, str(Path(self.directory)/f'{self.device.replace(":", "-")}-{self.counter}.json'),
                        self.changed, self.compile_threads)
        self.workers.append(worker)
        return worker

    def shutdown(self, abort=False):
        for worker in self.workers:
            if abort:
                worker.terminate()
            elif worker.state in ('ready', 'idle'):
                worker.retire()
        for worker in self.workers:
            worker.monitor.join(timeout=5)
            if worker.process.is_alive():
                worker.terminate()
                worker.monitor.join(timeout=3)


class SharedBatchQueue:
    """Rotate ready problem batches independently on each device.

    Coordinators only load/save results. The device pools bound resident training
    processes; admitting another problem does not create another training process.
    """
    def __init__(self, workers_per_gpu=2, cpu_workers=4, display=None, resources=None,
                 idle_timeout=30, retirement_cooldown=5, compile_threads=1):
        if min(workers_per_gpu, cpu_workers) < 1:
            raise ValueError('Worker counts must be positive')
        self.workers_per_gpu = workers_per_gpu
        self.cpu_workers = cpu_workers
        self.resources = resources
        self.costs = {}  # (algorithm, configuration, problem size, device) -> measured SeedCost
        self.heartbeats = {}  # worker path -> (device, deque of (time, cumulative seed-steps))
        self.probe_locks = {}  # device -> Lock: one probe at a time per GPU
        self.sizes = {}  # same key -> batch size the last probe chose (next probe starts there)
        # Probe once: key (configuration + device) -> batch size from one probe sequence, then
        # concurrent batches raised one at a time while real finished batches show more throughput.
        self.plans = {}
        self.problem_pools = {}  # algo + config + shape + discount + devices -> problems sharing large batches
        self.expected = Counter()  # algorithm -> problems queued for it; a pool waits for them before its first batch
        self.one_batch = False  # seeds per problem already fill the GPU: a pool's batch is all of them
        self.saved_sizes = _load_sizes()  # GPU model + configuration -> size chosen in earlier runs
        self.saved_costs = _load_costs()  # same keys -> memory per seed measured in earlier runs
        self.batches_done = 0  # real batches finished; waiting jobs re-probe when it changes
        self.probe_log = []
        self.needs = {}
        self.assignments = {}
        self.queued_at = {}
        self.queue_wait_seconds = 0.
        self.directory = TemporaryDirectory(prefix='rl-workers-')
        self.idle_timeout, self.retirement_cooldown = idle_timeout, retirement_cooldown
        self.compile_threads = compile_threads
        self.last_retirement = 0.
        self.poller = None
        self.display = display
        self.activities = {}
        self.pools = {}
        self.pending = {}
        self.active = {}
        self.last_problem = {}
        self.device_cache = {}
        self.lock = RLock()
        self.stopped = Event()

    def __enter__(self):
        self.poller = Thread(target=self._poll_resources,daemon=True)
        self.poller.start()
        return self

    def _changed(self):
        with self.lock:
            if not self.stopped.is_set():
                for device in list(self.pending):
                    self._dispatch(device)

    def _poll_resources(self):
        while not self.stopped.wait(1):
            with self.lock:
                now = time.monotonic()
                for pool in self.pools.values():
                    for worker in pool.workers:
                        if worker.state == 'idle' and now-worker.idle_since >= self.idle_timeout:
                            worker.retire()
                        elif worker.state == 'running':
                            worker.peak_ram = max(worker.peak_ram, resources.process_tree_memory(worker.process.pid))
                        if worker.state != 'stopped':
                            record = resources.worker_record(worker.path)
                            if 'seed_steps' in record:
                                _, samples = self.heartbeats.setdefault(worker.path, (pool.device, deque(maxlen=900)))
                                if not samples or record['time'] > samples[-1][0]:
                                    samples.append((record['time'], record['seed_steps']))
                for device in list(self.pending):
                    self._dispatch(device)
                self._show_resources()

    def _retire_idle(self):
        now = time.monotonic()
        if now-self.last_retirement < self.retirement_cooldown:
            return
        candidates = [w for pool in self.pools.values() for w in pool.workers
                      if w.state == 'idle' and now-w.idle_since >= self.retirement_cooldown]
        if candidates:
            # Stop one at a time, then wait for exit and a fresh memory measurement.
            max(candidates, key=lambda w: resources.process_tree_memory(w.process.pid)).retire()
            self.last_retirement = now

    def _show_resources(self):
        if self.display is None or self.resources is None:
            return
        lines = []
        workers = [w for pool in self.pools.values() for w in pool.workers if w.state != 'stopped']
        counts = {state: sum(w.state == state for w in workers)
                  for state in ('starting', 'ready', 'running', 'saving', 'idle', 'retiring')}
        active = sum(resources.process_tree_memory(w.process.pid) for w in workers
                     if w.state in ('starting', 'running', 'saving'))
        idle = sum(resources.process_tree_memory(w.process.pid) for w in workers if w.state in ('idle', 'ready'))
        try:
            snapshot = resources.read_snapshot('cpu')
            growth = self.resources.growth('cpu')
            unit = resources.GiB
            lines.append(f'RAM GiB: available {snapshot.ram_available/unit:.2f} | active {active/unit:.2f} | '
                         f'idle {idle/unit:.2f} | estimated growth {growth.ram/unit:.2f} | '
                         f'headroom {max(2*unit, .1*snapshot.ram_total)/unit:.2f}')
            for device in self.pools:
                if device == 'cpu':
                    continue
                snapshot = resources.read_snapshot(device)
                growth = self.resources.growth(device)
                allocated = sum(resources.fresh_record(w.path).get('gpu_allocated', 0)
                                for w in workers if w.device == device)
                lines.append(f'{device} GiB: tensor allocated {allocated/unit:.2f} | free {snapshot.gpu_available/unit:.2f} | '
                             f'estimated growth {growth.gpu/unit:.2f}')
        except (OSError, RuntimeError):
            lines.append('Memory observations unavailable; admission remains conservative')
        lines.append('Workers: ' + ' | '.join(f'{state} {count}' for state, count in counts.items()))
        self.display.resource_status(lines)

    def restored(self, label, count):
        if self.display is not None:
            self.display.restored(label, count)

    def select_devices(self, request, *, supports_gpu, label):
        key = (request, supports_gpu)
        with self.lock:
            if key not in self.device_cache:
                self.device_cache[key] = gpu.select_devices(request, supports_gpu=supports_gpu, label=label)
            return list(self.device_cache[key])

    def _choose_device(self, devices):
        return min(devices, key=lambda device: self.active.get(device, 0) +
                   sum(len(q) for q in self.pending.get(device, {}).values()))

    def _submit(self, device, function, args, problem=None, activity=None, need=None):
        """Enqueue a lightweight batch descriptor, not its networks or replay."""
        result = Future()
        with self.lock:
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            if device not in self.pools:
                count = self.cpu_workers if device == 'cpu' else self.workers_per_gpu
                self.pools[device] = WorkerPool(count, device, self.directory.name, self._changed, self.compile_threads)
                self.pending[device] = OrderedDict()
                self.active[device] = 0
            if need is not None:
                self.needs[result] = need
            if activity is not None:
                self.activities[result] = activity
            self.queued_at[result] = time.monotonic()
            self.pending[device].setdefault(problem, deque()).append((result, function, args))
            self._dispatch(device)
        return result

    def _dispatch(self, device):
        """Called with the lock held; each problem gets one turn before rotating."""
        limit = self.cpu_workers if device == 'cpu' else self.workers_per_gpu
        queues = self.pending[device]
        blocked = 0
        while queues and self.active[device] < limit and not self.stopped.is_set():
            first = next(iter(queues))
            if blocked == 0 and len(queues) > 1 and first == self.last_problem.get(device):
                queues.move_to_end(first)
            candidate = next(iter(queues))
            token = queues[candidate][0][0]
            pool = self.pools[device]
            compatibility = self.activities.get(token, ('',))[0].rsplit(': ', 1)[-1]
            worker = pool.idle(compatibility)
            if worker is None and not pool.capacity():
                break
            if self.resources is not None and token in self.needs and not token.cancelled():
                try:
                    baseline = worker.baseline if worker and resources.fresh_record(worker.path) else resources.MemoryNeed(0)
                    decision = self.resources.check(self.needs[token], device, baseline)
                    allowed, reason = decision.allowed, decision.reason
                    need = self.needs[token]
                    additional = need.additional(baseline) if isinstance(need, resources.BatchMemory) else need
                    if not allowed:
                        host = reason == 'waiting for RAM'
                        required = additional.ram if host else additional.gpu
                        budget = decision.ram_budget if host else decision.gpu_budget
                        reason += f': needs {required/resources.GiB:.2f} GiB; budget {budget/resources.GiB:.2f} GiB'
                except (OSError, RuntimeError, KeyError, ValueError):
                    allowed, reason = False, 'waiting for memory information'
                if not allowed:
                    if self.display is not None and token in self.activities:
                        self.display.waiting(self.activities[token][0], reason)
                    self._retire_idle()
                    queues.move_to_end(candidate)
                    blocked += 1
                    if blocked >= len(queues):
                        break
                    continue
            blocked = 0
            problem, batches = queues.popitem(last=False)
            result, function, args = batches.popleft()
            self.queue_wait_seconds += time.monotonic()-self.queued_at.pop(result, time.monotonic())
            if batches:
                queues[problem] = batches
            if result.cancelled():
                continue
            self.last_problem[device] = problem
            self.active[device] += 1
            if self.display is not None and result in self.activities:
                self.display.started(result, self.activities[result])
            try:
                worker = worker or pool.create()
                if self.resources is not None and result in self.needs:
                    self.resources.reserve(result, self.needs[result], device, worker.path)
                self.assignments[result] = worker
                future = worker.submit(function, args, compatibility)
            except BaseException as error:
                self.active[device] -= 1
                if worker is not None:
                    worker.terminate()
                if self.display is not None:
                    self.display.finished(result)
                self.activities.pop(result, None)
                if self.resources is not None:
                    self.resources.release(result)
                self.assignments.pop(result, None)
                self.needs.pop(result, None)
                result.set_exception(error)
                continue
            future.add_done_callback(lambda future, device=device, result=result:
                                     self._finished(device, result, future))

    def _finished(self, device, result, future):
        with self.lock:
            self.active[device] -= 1
            if self.display is not None:
                self.display.finished(result)
            if not result.done():
                try:
                    result.set_result(future.result())
                except BaseException as error:
                    result.set_exception(error)
            if result not in self.activities:
                self._saved(result)

    def _saved(self, result):
        """Only the coordinator acknowledges persistence; the worker then becomes reusable."""
        with self.lock:
            worker = self.assignments.pop(result, None)
            if worker is not None:
                worker.saved()
            if self.resources is not None:
                self.resources.release(result)
            self.needs.pop(result, None)
            self.activities.pop(result, None)
            self._changed()

    def _learn(self, key, worker, count):
        """Record what a finished batch really used: fixed worker RAM, RAM and VRAM per seed."""
        record = resources.worker_record(worker.path)
        # Fixed RAM is measured after the batch: CUDA/PyTorch libraries load during the
        # first batch, so the start-up PSS would count them as per-seed memory.
        settled = resources.process_tree_memory(worker.process.pid)
        if not count or not worker.peak_ram or not settled:
            return  # No complete observation (e.g. a batch shorter than one sample).
        observed = resources.SeedCost(
            ram_fixed=settled,
            ram_seed=max(0, worker.peak_ram-settled)//count,
            gpu_seed=record.get('gpu_peak_reserved', 0)//count)
        known = self.costs.get(key)
        # Keep the largest observation: a later batch may meet memory an earlier one did not.
        self.costs[key] = observed if known is None else resources.SeedCost(
            *(max(a, b) for a, b in zip((known.ram_fixed, known.ram_seed, known.gpu_seed),
                                        (observed.ram_fixed, observed.ram_seed, observed.gpu_seed))))
        self._remember_cost(key)

    def _restore_cost(self, key):
        """Memory measured for this key in an earlier run, until this run measures it."""
        with self.lock:
            if key not in self.costs:
                saved = self.saved_costs.get(self._saved_key(key))
                if saved is not None:
                    self.costs[key] = saved

    def _remember_cost(self, key):
        """Called with the lock held."""
        self.saved_costs[self._saved_key(key)] = self.costs[key]
        try:
            SEED_COSTS.parent.mkdir(parents=True, exist_ok=True)
            temporary = SEED_COSTS.with_suffix(f'.{os.getpid()}.tmp')
            merged = {**{k: asdict(v) for k, v in _load_costs().items()},
                      **{k: asdict(v) for k, v in self.saved_costs.items()}}
            temporary.write_text(json.dumps(merged, indent=1))
            temporary.replace(SEED_COSTS)
        except OSError:
            pass  # Remembering is an optimization; the run itself is unaffected.

    @staticmethod
    def _steps_at(samples, t):
        """Cumulative seed-steps of one worker at time t, interpolated between its own heartbeats."""
        if t <= samples[0][0]:
            return samples[0][1]
        if t >= samples[-1][0]:
            return samples[-1][1]
        for (t0, s0), (t1, s1) in zip(samples, list(samples)[1:]):
            if t0 <= t <= t1:
                return s0+(s1-s0)*(t-t0)/max(t1-t0, 1e-9)
        return samples[-1][1]

    def _rate(self, device, start, end, exclude=()):
        """Total seed-steps per second on a device over [start, end], from worker heartbeats."""
        with self.lock:
            series = [list(samples) for path, (dev, samples) in self.heartbeats.items()
                      if dev == device and path not in exclude and samples]
        steps = sum(self._steps_at(s, end)-self._steps_at(s, start) for s in series)
        return steps/max(end-start, 1e-9)

    def _wait_steady(self, device):
        """Measure a baseline only once running batches are past start-up and warmup."""
        deadline = time.monotonic()+STEADY_WAIT
        window = PROBE_WINDOW
        while time.monotonic() < deadline and not self.stopped.is_set():
            now = time.monotonic()
            with self.lock:
                pool = self.pools.get(device)
                running = [(w.path, w.batch_started) for w in (pool.workers if pool else []) if w.state == 'running']
            steady = True
            for path, started in running:
                if now-started < 2*window:
                    steady = False
                    break
                with self.lock:
                    samples = list(self.heartbeats.get(path, (None, ()))[1])
                if not samples:
                    steady = False
                    break
                recent = self._steps_at(samples, now)-self._steps_at(samples, now-window)
                before = self._steps_at(samples, now-window)-self._steps_at(samples, now-2*window)
                if recent <= 0 or abs(recent-before) > .2*max(recent, before):
                    steady = False
                    break
            if steady:
                return
            time.sleep(1)

    def _fits(self, need, device):
        try:
            return self.resources.check(need, device).allowed
        except (OSError, RuntimeError):
            return False

    def _probe_total(self, device, task, n, need, key):
        """Run a probe of n throwaway seeds; return (total, probe, others) seed-steps per second.
        The probe also measures memory: its seeds allocate buffers at their real size, so the
        next size is checked against this measurement instead of the worst-case estimate."""
        algo, problem, gamma, params, worker_cfg, label, problem_id = task
        future = self._submit(device, rollouts._probe_chunk,
            (algo, problem, gamma, params, np.arange(n, dtype=np.int64), worker_cfg, PROBE_SETTLE, PROBE_WINDOW),
            problem=f'{problem_id} probe', activity=(label, n, device), need=need)
        try:
            measured = future.result()
        finally:
            with self.lock:
                worker = self.assignments.get(future)
                if worker is not None and future.done() and future.exception() is None:
                    self._learn(key, worker, n)
            self._saved(future)
        time.sleep(1.5)  # Let other workers publish heartbeats past the probe's window.
        start, end = measured['start'], measured['end']
        own = measured['steps']/max(end-start, 1e-9)
        others = self._rate(device, start, end, exclude={worker.path} if worker else set())
        return own+others, own, others

    @staticmethod
    def _saved_key(key):
        """The size key with the device replaced by its GPU model, valid across runs."""
        try:
            name = gpu.torch.cuda.get_device_name(key[-1])
        except (RuntimeError, AssertionError, ValueError, AttributeError):
            name = key[-1]
        return json.dumps([name, *key[:-1]])

    def _remember_size(self, key, size):
        with self.lock:
            self.saved_sizes[self._saved_key(key)] = size
            try:
                PROBE_SIZES.parent.mkdir(parents=True, exist_ok=True)
                temporary = PROBE_SIZES.with_suffix(f'.{os.getpid()}.tmp')
                temporary.write_text(json.dumps({**_load_sizes(), **self.saved_sizes}, indent=1))
                temporary.replace(PROBE_SIZES)
            except OSError:
                pass  # Remembering is an optimization; the run itself is unaffected.

    def _device_load(self, device):
        """Batches running or queued on device. Call with the lock held."""
        return self.active.get(device, 0)+sum(len(q) for q in self.pending.get(device, {}).values())

    def _record_plan(self, key, device, size, label, first):
        """After the one probe sequence: fix the batch size; concurrency is measured next."""
        with self.lock:
            if key in self.plans:
                return
            self.plans[key] = dict(size=size or first, slots=1, final=False, best=0., best_slots=1,
                                   start=None, seeds=0, batches=0)
        print(f'{label}: plan for {device}: {size or first} seeds per batch (no more probes); '
              f'measuring concurrent batches on real work', flush=True)

    def _plan_started(self, key, device):
        """Call with the lock held after a launch: a level is measured once all its slots are filled."""
        plan = self.plans.get(key)
        if plan and not plan['final'] and plan['start'] is None and self._device_load(device) >= plan['slots']:
            plan['start'], plan['seeds'], plan['batches'] = time.monotonic(), 0, 0

    def _plan_finished(self, key, seeds, label):
        """A real batch finished: after 2 batches per slot, keep more concurrency only if it paid."""
        with self.lock:
            plan = self.plans.get(key)
            if not plan or plan['final'] or plan['start'] is None:
                return
            plan['seeds'] += seeds
            plan['batches'] += 1
            if plan['batches'] < 2*plan['slots']:
                return
            rate = plan['seeds']/max(time.monotonic()-plan['start'], 1e-9)
            slots = plan['slots']
            print(f'{label}: {slots} concurrent batches: {rate:.1f} seeds/s', flush=True)
            if rate >= PROBE_GAIN*plan['best'] and slots < self.workers_per_gpu:
                plan['best'], plan['best_slots'] = rate, slots
                plan['slots'], plan['start'] = slots+1, None
                return
            if rate >= PROBE_GAIN*plan['best']:
                plan['best_slots'] = slots  # Gained, but the worker limit allows no more.
            plan['final'], plan['slots'] = True, plan['best_slots']
            size, slots = plan['size'], plan['slots']
        print(f'{label}: plan frozen: {size} seeds per batch, {slots} concurrent batches', flush=True)

    def _choose_size(self, device, task, key, first, most, need_for, hint=None):
        """Seeds for the next batch on device: grow while total throughput still rises.
        0 means the device is saturated (or out of workers/memory) right now. ``hint`` is a
        start size from a similar configuration, used when this key has none of its own."""
        # The caller holds the device's probe lock until the chosen batch is queued.
        with self.lock:
            if self.active.get(device, 0) >= self.workers_per_gpu:
                return 0
            # Queued batches count: they will share the device once admitted.
            running = self.active.get(device, 0)+sum(len(q) for q in self.pending.get(device, {}).values())
        if running:
            self._wait_steady(device)
        now = time.monotonic()
        base = self._rate(device, now-PROBE_WINDOW, now) if running else 0.
        start = self.sizes.get(key) or self.saved_sizes.get(self._saved_key(key)) or hint or first
        n = min(max(start, first), most)
        if n > first and key not in self.costs:
            # Unmeasured: a worst-case estimate that does not fit would never be admitted, so
            # measure a small batch first and grow from real memory.
            with self.lock:
                need = need_for(n)
            if need is not None and not self._fits(need, device):
                n = first
        best, best_total = 0, base
        while not self.stopped.is_set():
            with self.lock:
                need = need_for(n)
            if (best or running) and need is not None and not self._fits(need, device):
                source = 'measured' if key in self.costs else 'estimated'
                print(f'{task[5]}: {n} seeds would not fit in {device} memory ({source}); '
                      f'stopping at {best or "the running batches"}', flush=True)
                break  # Memory, not compute, is the limit for this size.
            total, own, others = self._probe_total(device, task, n, need, key)
            entry = dict(label=task[5], device=device, seeds=n, base=round(base), total=round(total),
                         probe=round(own), others=round(others), time=time.monotonic())
            self.probe_log.append(entry)
            if self.display is None or not self.display.console.is_terminal:
                print(f'{task[5]}: probe {n} seeds on {device}: total {total:.0f} seed-steps/s '
                      f'(others {others:.0f}, before {base:.0f})', flush=True)
            gained = total > 0 if not (best or running) else total >= PROBE_GAIN*best_total
            if not gained:
                break
            best, best_total = n, total
            if n >= most:
                break
            n = min(2*n, most)
        if best:
            self.sizes[key] = best
            if best >= most:  # Capped by the job's seeds: only a lower bound for the GPU.
                best_known = max(best, self.saved_sizes.get(self._saved_key(key), 0))
                self._remember_size(key, best_known)
            else:
                self._remember_size(key, best)
        return best

    def _problem_key(self, algo, cfg, settings, instance, identity, device):
        """Probe key: every problem is probed for itself (bottom-up), on every device."""
        worker_cfg = replace(cfg, device=device) if hasattr(cfg, 'device') else cfg
        key = (algo, settings, instance.n_state, instance.n_control, identity, device)
        self._restore_cost(key)
        return worker_cfg, key

    def _need(self, algo, instance, key, worker_cfg, device, count, lone):
        """Called with the lock held: measured memory if known, else the conservative estimate."""
        if self.resources is None:
            return None
        cost = self.costs.get(key)
        if cost is not None:
            return resources.measured_batch(cost, count, device)
        need = resources.estimate_batch(algo, instance, worker_cfg, count, device)
        if lone:
            # A lone chunk whose estimate exceeds the machine runs alone instead of never.
            try:
                need = resources.cap_unmeasured(need, resources.read_snapshot(device))
            except (OSError, RuntimeError):
                pass
        return need

    def seeds_to_fill(self, job, problems, low, high=None):
        """Seeds per problem for ``problems`` problems of job's algorithm sharing large batches:
        the probe grows past the job's own seeds until total GPU throughput stops rising or memory
        is full (size S), then n = S / problems, at least ``low``, at most ``high``.
        Algorithms that cannot share a large GPU batch keep ``low``."""
        algo = job['algo_name']
        definition = get_algorithm(algo)
        if algo not in POOLED or job.get('seed_batch_size') != 'auto' or self.resources is None:
            return low
        devices = self.select_devices(job['device'], supports_gpu='cuda' in definition.devices, label=algo)
        if 'cpu' in devices:
            return low
        params = dict(job.get('problem_params') or {})
        instance = envs.make_problem(job['problem_name'], job['gamma'], **params)
        if hasattr(instance, 'cost_tail_bound'):
            return low
        cfg = rollouts.make_config(rollouts.get_algo(algo), job.get('overrides'))
        settings = json.dumps({k: v for k, v in asdict(cfg).items() if k != 'device'}, sort_keys=True, default=str)
        identity = json.dumps([job['problem_name'], job['gamma'], params], sort_keys=True, default=str)
        with self.lock:
            device = self._choose_device(devices)
        worker_cfg, key = self._problem_key(algo, cfg, settings, instance, identity, device)
        piece = rollouts.AUTO_CHUNK
        most = problems*high if high else sys.maxsize  # no ceiling: throughput or memory stops it
        label = f'{algo}: seed count'
        task = (algo, job['problem_name'], job['gamma'], params, worker_cfg, label, f'{algo} sizing')
        with self.lock:
            probe_lock = self.probe_locks.setdefault(device, Lock())
        with probe_lock:
            filled = self._choose_size(device, task, key, piece, most,
                                       lambda n: self._need(algo, instance, key, worker_cfg, device, n, n <= piece))
        n = max(low, filled // problems)
        n = min(n, high) if high else n
        print(f'{algo}: GPU full at {filled} seeds across {problems} problems -> {n} seeds per problem '
              f'(minimum {low}, maximum {high or "none"})', flush=True)
        return n

    def _await_members(self, algo, pool):
        """Before the first probe or batch, wait until every problem of this algorithm in the queue
        has joined: started earlier, they would size and fill batches from the first arrival alone.
        Stops waiting once no problem has joined for JOIN_WAIT seconds (finished or unpooled jobs)."""
        expected = self.expected.get(algo, 0)
        count, since = -1, time.monotonic()
        while not self.stopped.is_set():
            with self.lock:
                joined = len(pool.members)
            if joined >= expected:
                return
            if joined != count:
                count, since = joined, time.monotonic()
            elif time.monotonic()-since >= JOIN_WAIT:
                print(f'{algo}: {joined} of {expected} problems joined the large batches; starting', flush=True)
                return
            time.sleep(.1)

    def run(self, algo, problem, gamma, params, chunks, cfg, devices, progress, completed, grow=True):
        """Train chunks; grow=True lets the probe join chunks into bigger GPU batches,
        grow=False keeps every batch exactly one chunk (a fixed --seed-batch-size)."""
        items = deque(enumerate(chunks))
        pending = {}
        problem_id = progress.label.rsplit(':', 1)[0]
        instance = envs.make_problem(problem,gamma,**params)
        settings = json.dumps({k: v for k, v in asdict(cfg).items() if k != 'device'}, sort_keys=True, default=str)
        identity = json.dumps([problem, gamma, params], sort_keys=True, default=str)

        def context(device):
            return self._problem_key(algo, cfg, settings, instance, identity, device)

        def need_for(key, worker_cfg, device, count, lone):
            return self._need(algo, instance, key, worker_cfg, device, count, lone)

        def launch(device, size):
            worker_cfg, key = context(device)
            group = [items.popleft()]
            while items and sum(len(c) for _, c in group)+len(items[0][1]) <= size:
                group.append(items.popleft())
            with self.lock:
                need = need_for(key, worker_cfg, device, sum(len(c) for _, c in group), len(group) == 1)
                # Memory may have changed since the probe: return chunks that no longer fit.
                while len(group) > 1 and need is not None and not self._fits(need, device):
                    items.appendleft(group.pop())
                    need = need_for(key, worker_cfg, device, sum(len(c) for _, c in group), len(group) == 1)
            seeds = np.concatenate([chunk for _, chunk in group])
            future = self._submit(device, rollouts._run_chunk,
                (algo, problem, gamma, params, seeds, worker_cfg), problem=problem_id,
                activity=(progress.label, len(seeds), device), need=need)
            pending[future] = (group, key)

        def fill():
            """Launch batches until more work would not raise the device's throughput."""
            while items and not self.stopped.is_set():
                with self.lock:
                    device = self._choose_device(devices)
                first = len(items[0][1])
                if device == 'cpu' or self.resources is None or not grow:
                    # Fixed batches: one chunk each. On GPU each problem keeps one batch ready and
                    # the device queue admits them across problems by worker limit and memory.
                    limit = self.cpu_workers if devices == ['cpu'] else 1
                    if len(pending) >= limit:
                        return
                    launch(device, first)
                    continue
                worker_cfg, key = context(device)
                most = sum(len(c) for _, c in items)
                task = (algo, problem, gamma, params, worker_cfg, progress.label, problem_id)
                with self.lock:
                    probe_lock = self.probe_locks.setdefault(device, Lock())
                with probe_lock:  # Held until the batch is queued, so the next probe sees it.
                    with self.lock:
                        plan = dict(self.plans.get(key) or {})
                        load = self._device_load(device)
                    if plan:
                        # Probed once already: fill from the plan, no new probe.
                        if load >= plan['slots']:
                            return  # Full: a finished batch frees a slot and refills.
                        launch(device, plan['size'])
                        with self.lock:
                            self._plan_started(key, device)
                        continue
                    try:
                        size = self._choose_size(device, task, key, first, most,
                            lambda n: need_for(key, worker_cfg, device, n, n <= first))
                        self._record_plan(key, device, size, progress.label, first)
                    except Exception as error:  # A failed probe must not stop training.
                        print(f'{progress.label}: probe failed ({type(error).__name__}: {error}); '
                              f'using {first} seeds', flush=True)
                        size = 0 if pending else first
                    if size == 0:
                        with self.lock:
                            busy = self.active.get(device, 0) > 0 or any(self.pending.get(device, {}).values())
                        if pending or busy:
                            return  # Saturated: the plan is frozen; refill from it as batches finish.
                        size = first  # Nothing runs on the device: always make progress.
                    launch(device, size)

        if (grow and self.resources is not None and algo in POOLED and 'cpu' not in devices
                and not hasattr(instance, 'cost_tail_bound')):
            member = SimpleNamespace(items=items, outstanding=0, completed=completed, progress=progress,
                                     label=progress.label, problem_id=problem_id, problem=problem,
                                     gamma=gamma, params=params, instance=instance, context=context,
                                     need_for=need_for)
            pool_key = (algo, settings, instance.n_state, instance.n_control, gamma, tuple(devices))
            return self._run_pooled(algo, devices, pool_key, member)

        fill()
        seen = self.batches_done
        while pending or items:
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            if not pending:
                # Saturated by other jobs: wait until any real batch finishes, then re-probe.
                time.sleep(.5)
                if self.batches_done != seen:
                    seen = self.batches_done
                    fill()
                continue
            done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            for future in done:
                group, key = pending.pop(future)
                result = future.result()
                sizes = [len(chunk) for _, chunk in group]
                with self.lock:
                    worker = self.assignments.get(future)
                    if worker is not None:
                        self._learn(key, worker, sum(sizes))
                self._plan_finished(key, sum(sizes), progress.label)
                # Save the original chunks, so batch folders and resume are unchanged.
                parts = [result] if len(group) == 1 else rollouts.split_batch(result, sizes)
                for (index, chunk), part in zip(group, parts):
                    completed(index, part)
                self._saved(future)
                with self.lock:
                    self.batches_done += 1
                for index, chunk in group:
                    progress.complete_batch(index, chunk)
                count = int(progress.bars.tasks[0].completed)
                self.restored(progress.label, count)
                if self.display is None or not self.display.console.is_terminal:
                    print(f'{progress.label}: {count}/{progress.total} seeds saved', flush=True)
            if done or self.batches_done != seen:
                seen = self.batches_done
                fill()

    def _run_pooled(self, algo, devices, pool_key, member):
        """Join the pool of problems that share large batches; one member leads, the rest wait
        until the leader has trained and saved all of their seeds."""
        with self.lock:
            pool = self.problem_pools.setdefault(pool_key, SimpleNamespace(members=[], leader=None, error=None, size=None, measured=None,
                                                                   best_rate=0., best_size=None, growing=True))
            pool.members.append(member)
        while True:
            with self.lock:
                if pool.error is not None:
                    raise RuntimeError(f'{member.label}: a pooled batch failed') from pool.error
                if not member.items and not member.outstanding:
                    return
                lead = pool.leader is None
                if lead:
                    pool.leader = member
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            if not lead:
                time.sleep(.2)
                continue
            try:
                self._lead_pool(algo, devices, pool)
            except BaseException as error:
                with self.lock:
                    pool.error = error
                raise
            finally:
                with self.lock:
                    pool.leader = None

    def _lead_pool(self, algo, devices, pool):
        """Probe each problem once, then run one large batch at a time, filled in order by each
        problem's measured memory, until no member has seeds left."""
        if not getattr(pool, 'joined', False):
            self._await_members(algo, pool)
            pool.joined = True
        pending = {}
        while True:
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            with self.lock:
                live = [m for m in pool.members if m.items]
                device = self._choose_device(devices)
                idle = self._device_load(device) == 0
            if not live and not pending:
                return
            if live and not pending and idle:
                if pool.size is None and self.one_batch:
                    self._size_one_batch(device, pool, live)
                elif pool.size is None and not self._resume_pool(device, pool, live):
                    self._probe_member(algo, device, live[0], live, pool)  # The pool's only probe.
                    continue
                group, need, worker_cfg = self._fill_large_batch(algo, device, live, pool)
                pieces = []
                for m, _, chunk, _ in group:
                    if pieces and pieces[-1][0] is m:
                        pieces[-1][1].append(chunk)
                    else:
                        pieces.append((m, [chunk]))
                total = sum(len(chunk) for _, _, chunk, _ in group)
                args = (algo, [(m.problem, m.gamma, m.params, np.concatenate(cs)) for m, cs in pieces], worker_cfg)
                label = pieces[0][0].label if len(pieces) == 1 else f'{algo}: large batch ({len(pieces)} problems)'
                print(f'{algo}: large batch of {total} seeds: ' +
                      ', '.join(f'{m.problem_id} {sum(map(len, cs))}' for m, cs in pieces), flush=True)
                future = self._submit(device, rollouts._run_mixed_chunk, args, problem=f'{algo} pool',
                                      activity=(label, total, device), need=need)
                pending[future] = (group, time.monotonic())
                continue
            if not pending:
                time.sleep(.2)  # Another algorithm's batch holds the device.
                continue
            done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            for future in done:
                group, started = pending.pop(future)
                try:
                    self._deliver_large_batch(future, group, pool)
                except RuntimeError as error:
                    if not _out_of_memory(error) or len(group) == 1:
                        raise
                    self._retry_smaller(future, group, pool)
                    continue
                self._grow_pool(pool, sum(len(chunk) for _, _, chunk, _ in group), time.monotonic()-started)

    def _retry_smaller(self, future, group, pool):
        """A large batch ran out of GPU memory (its measured memory missed a later peak, e.g. PPO's
        first update after the probe window): free its worker, return every piece to its problem in
        order and halve the batch. Seeds per problem are unchanged; only the grouping is."""
        self._saved(future)  # The worker survived the error and released its cache; reuse it.
        total = sum(len(chunk) for _, _, chunk, _ in group)
        with self.lock:
            for m, index, chunk, _ in reversed(group):
                m.items.appendleft((index, chunk))
                m.outstanding -= 1
            pool.size, pool.growing = max(len(group[0][2]), total // 2), False
        print(f'{group[0][0].label.rsplit(":", 1)[-1].strip()}: {total} seeds ran out of GPU memory; '
              f'retrying with {pool.size} seeds per large batch', flush=True)

    def _size_one_batch(self, device, pool, live):
        """Seeds per problem were chosen to fill the GPU: the batch is every seed of every problem.
        No remembered size and no second probe; memory, checked piece by piece, splits it."""
        with self.lock:
            pool.size, pool.growing = sum(len(chunk) for m in live for _, chunk in m.items), False
            pool.measured = next((key for key in (m.context(device)[1] for m in live) if key in self.costs), None)
        print(f'{live[0].label.rsplit(":", 1)[-1].strip()}: one large batch of up to {pool.size} seeds '
              f'across {len(live)} problems', flush=True)

    def _grow_pool(self, pool, seeds, seconds):
        """Real batches set the size: after a full batch, double while seeds per second still rise
        by PROBE_GAIN, else return to the best size and keep it. The probe only gives the start."""
        if not pool.growing or seeds < FULL_BATCH*pool.size or seconds <= 0:
            return  # Only a (nearly) full batch says anything about the size; chunks rarely fit exactly.
        rate = seeds/seconds
        label = pool.members[0].label.rsplit(':', 1)[-1].strip()
        if rate >= PROBE_GAIN*pool.best_rate:
            pool.best_rate, pool.best_size = rate, pool.size
            pool.size *= 2
            print(f'{label}: large batch of {seeds} seeds ran at {rate:.1f} seeds/s; '
                  f'trying {pool.size}', flush=True)
        else:
            pool.size, pool.growing = pool.best_size, False
            print(f'{label}: {seeds} seeds ran at {rate:.1f} seeds/s, under {PROBE_GAIN:g}x the best; '
                  f'keeping {pool.size} seeds per large batch', flush=True)
            if pool.measured is not None:
                self._remember_size(pool.measured, pool.size)
                self._remember_size(self._pool_key(pool.measured), pool.size)

    @staticmethod
    def _pool_key(key):
        """A problem's size key without its identity: the pool's batch size depends on shape and
        GPU, not on which of its problems happened to arrive first."""
        return (*key[:4], key[-1])

    def _resume_pool(self, device, pool, live):
        """Skip the probe when an earlier run left both a batch size and measured memory for a
        problem of this pool. Returns whether the pool is ready to fill."""
        with self.lock:
            for m in live:
                key = m.context(device)[1]
                size = (self.saved_sizes.get(self._saved_key(self._pool_key(key)))
                        or self.sizes.get(key) or self.saved_sizes.get(self._saved_key(key)))
                if size and key in self.costs:
                    pool.size, pool.measured, pool.growing = size, key, False
                    print(f'{m.label}: {size} seeds per large batch and measured memory '
                          f'from an earlier run; no probe', flush=True)
                    break
            else:
                return False
        self._remember_size(self._pool_key(pool.measured), pool.size)  # outside the lock: it takes it
        return True

    def _probe_member(self, algo, device, member, live, pool):
        """Probe the pool's batch size once, on its first problem, while the device is idle.
        Every other problem is measured by the real large batches it trains in."""
        worker_cfg, key = member.context(device)

        def need(n):
            return member.need_for(key, worker_cfg, device, n, n <= first)

        first = len(member.items[0][1])
        most = sum(len(chunk) for m in live for _, chunk in m.items)  # A large batch may span problems.
        task = (algo, member.problem, member.gamma, member.params, worker_cfg, member.label, member.problem_id)
        with self.lock:
            probe_lock = self.probe_locks.setdefault(device, Lock())
        with probe_lock:
            try:
                size = self._choose_size(device, task, key, first, most, need, hint=pool.size)
            except Exception as error:  # A failed probe must not stop training.
                print(f'{member.label}: probe failed ({type(error).__name__}: {error}); '
                      f'using {first} seeds', flush=True)
                size = 0
        with self.lock:
            pool.size = size or first
            if key in self.costs:
                pool.measured = key
        print(f'{member.label}: probed on {device}: up to {pool.size} seeds per large batch', flush=True)

    def _batch_need(self, algo, device, worker_cfg, group, pool):
        """Memory of a large batch: each problem's seeds at that problem's measured cost; a problem
        not yet measured is taken to cost what the pool's measured problem does."""
        counts = {}
        for m, _, chunk, key in group:
            counts.setdefault(key, [m, 0])[1] += len(chunk)
        total = sum(c for _, c in counts.values())
        borrowed = self.costs.get(pool.measured)
        costs = [(self.costs.get(key, borrowed), c) for key, (_, c) in counts.items()]
        if any(cost is None for cost, _ in costs):  # Unmeasured: the conservative estimate.
            return resources.estimate_batch(algo, group[0][0].instance, worker_cfg, total, device)
        combined = resources.SeedCost(
            ram_fixed=max(cost.ram_fixed for cost, _ in costs),
            ram_seed=-(-sum(cost.ram_seed*c for cost, c in costs)//total),
            gpu_seed=-(-sum(cost.gpu_seed*c for cost, c in costs)//total))
        return resources.measured_batch(combined, total, device)

    def _fill_large_batch(self, algo, device, live, pool):
        """Take chunks in problem order until the probed size or free memory is reached; the
        rest carries over to the next large batch. Always takes at least one chunk.
        The seed cap is the pool's batch size; memory is checked piece by piece at each problem's
        measured cost, so a problem that needs more memory gets fewer seeds and the rest carry over."""
        group, need, total = [], None, 0
        worker_cfg = None
        with self.lock:
            cap = pool.size
            for m in live:
                cfg, key = m.context(device)
                worker_cfg = worker_cfg or cfg
                while m.items and (not group or total+len(m.items[0][1]) <= cap):
                    index, chunk = m.items[0]
                    trial = group+[(m, index, chunk, key)]
                    trial_need = self._batch_need(algo, device, worker_cfg, trial, pool)
                    if group and trial_need is not None and not self._fits(trial_need, device):
                        return group, need, worker_cfg
                    m.items.popleft()
                    m.outstanding += 1
                    group, need, total = trial, trial_need, total+len(chunk)
                if total >= cap:
                    break
        return group, need, worker_cfg

    def _deliver_large_batch(self, future, group, pool):
        """Split a finished large batch back into each problem's saved chunks."""
        result = future.result()
        sizes = [len(chunk) for _, _, chunk, _ in group]
        with self.lock:
            worker = self.assignments.get(future)
            keys = {key for *_, key in group}
            if worker is not None:
                # One problem: its own measurement. Several: only the batch average per seed is
                # observable, so it only fills in problems that have no measurement of their own.
                for key in keys:
                    if len(keys) == 1 or key not in self.costs:
                        self._learn(key, worker, sum(sizes))
                if pool.measured is None:
                    pool.measured = next(iter(keys))
        parts = [result] if len(group) == 1 else rollouts.split_batch(result, sizes)
        for (m, index, chunk, _), part in zip(group, parts):
            m.completed(index, part)
            m.progress.complete_batch(index, chunk)
        self._saved(future)
        members = []
        with self.lock:
            self.batches_done += 1
            for m, *_ in group:
                m.outstanding -= 1
                if m not in members:
                    members.append(m)
        for m in members:
            count = int(m.progress.bars.tasks[0].completed)
            self.restored(m.label, count)
            if self.display is None or not self.display.console.is_terminal:
                print(f'{m.label}: {count}/{m.progress.total} seeds saved', flush=True)

    def abort(self):
        with self.lock:
            if self.stopped.is_set():
                return
            self.stopped.set()
            for queues in self.pending.values():
                for batches in queues.values():
                    for result, _, _ in batches:
                        result.cancel()
                queues.clear()
            pools = list(self.pools.values())
        for pool in pools:
            pool.shutdown(abort=True)

    def __exit__(self, kind, value, traceback):
        self.stopped.set() if kind is None else self.abort()
        if kind is None:
            for pool in self.pools.values():
                pool.shutdown()
        if self.poller is not None:
            self.poller.join()
        self.directory.cleanup()
        if self.resources is not None:
            self.resources.close()


def run_comparison_jobs(jobs, workers_per_gpu=2, cpu_workers=4):
    """Admit every run; device capacity limits batches, never whole problems."""
    jobs = list(jobs)
    if not jobs:
        return
    with ComparisonProgress(jobs, workers_per_gpu, cpu_workers) as display, \
            SharedBatchQueue(workers_per_gpu, cpu_workers, display=display, resources=resources.ResourceController()) as batches:
        batches.expected.update(job['algo_name'] for job in jobs)
        batches.one_batch = any([job.pop('one_batch', False) for job in jobs])  # not run() arguments
        coordinators = ThreadPoolExecutor(max_workers=len(jobs))
        futures = [coordinators.submit(rollouts.run, **job, batch_queue=batches) for job in jobs]
        try:
            for future in as_completed(futures):
                future.result()
        except BaseException:
            batches.abort()
            for future in futures:
                future.cancel()
            raise
        finally:
            coordinators.shutdown(wait=True, cancel_futures=True)


def _out_of_memory(error):
    """A worker error that is a CUDA out-of-memory failure (workers report the traceback text)."""
    return 'OutOfMemoryError' in str(error) or 'CUDA out of memory' in str(error)


def seeds_to_fill(jobs, low, high=None, workers_per_gpu=1, cpu_workers=1):
    """Seeds per problem for one algorithm's jobs: at least ``low``, at most ``high`` (None: no
    ceiling), otherwise as many as fill the GPU when its problems share one large batch.
    Probes on the most common problem family (e.g. the ten NLQRs), whose count is the share."""
    if not jobs:
        return low
    names = Counter(job['problem_name'] for job in jobs)
    family, problems = names.most_common(1)[0]
    job = next(job for job in jobs if job['problem_name'] == family)
    definition = get_algorithm(job['algo_name'])
    if job['algo_name'] not in POOLED or job.get('seed_batch_size') != 'auto':
        return low
    if 'cpu' in gpu.select_devices(job['device'], supports_gpu='cuda' in definition.devices, label=job['algo_name']):
        return low
    with SharedBatchQueue(workers_per_gpu, cpu_workers, resources=resources.ResourceController()) as batches:
        return batches.seeds_to_fill(job, problems, low, high)

