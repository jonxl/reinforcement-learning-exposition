"""Problem queues feeding bounded CPU and GPU batch workers."""

from collections import OrderedDict, deque
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, RLock, Thread
import multiprocessing as mp
import gc
import os
import signal
import time
import traceback

from utils import envs, gpu, optim, resources, rollouts
from utils.progress import ComparisonProgress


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
        self.idle_since = self.started = time.monotonic()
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

    def run(self, algo, problem, gamma, params, chunks, cfg, devices, progress, completed):
        jobs = iter(enumerate(chunks))
        pending = {}
        problem_id = progress.label.rsplit(':', 1)[0]
        instance = envs.make_problem(problem,gamma,**params)

        def submit():
            item = next(jobs, None)
            if item is None:
                return
            index, chunk = item
            with self.lock:
                device = self._choose_device(devices)
                worker_cfg = replace(cfg, device=device) if hasattr(cfg, 'device') else cfg
                future = self._submit(device, rollouts._run_chunk,
                    (algo, problem, gamma, params, chunk, worker_cfg), problem=problem_id,
                    activity=(progress.label, len(chunk), device),
                    need=resources.estimate_batch(algo,instance,worker_cfg,len(chunk),device) if self.resources is not None else None)
            pending[future] = (index, chunk)

        # Each GPU run contributes one ready batch. CPU jobs may contribute more
        # to keep the CPU pool busy even when only one baseline remains.
        for _ in range(min(len(chunks), self.cpu_workers if devices == ['cpu'] else 1)):
            submit()
        while pending:
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            for future in done:
                index, chunk = pending.pop(future)
                result = future.result()
                completed(index, result)
                self._saved(future)
                progress.complete_batch(index, chunk)
                count = int(progress.bars.tasks[0].completed)
                self.restored(progress.label, count)
                if self.display is None or not self.display.console.is_terminal:
                    print(f'{progress.label}: {count}/{progress.total} seeds saved', flush=True)
                submit()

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
