"""Problem queues feeding bounded CPU and GPU batch workers."""
from collections import OrderedDict, deque
from concurrent.futures import (Future, ProcessPoolExecutor, ThreadPoolExecutor,
                                as_completed, wait, FIRST_COMPLETED)
from dataclasses import replace
import multiprocessing as mp
from threading import Event, RLock


class SharedBatchQueue:
    """Rotate ready problem batches independently on each device.

    Coordinators only load/save results. The device pools bound resident training
    processes; admitting another problem does not create another training process.
    """
    def __init__(self, workers_per_gpu=2, cpu_workers=4, display=None):
        if min(workers_per_gpu, cpu_workers) < 1:
            raise ValueError('Worker counts must be positive')
        self.workers_per_gpu = workers_per_gpu
        self.cpu_workers = cpu_workers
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
        return self

    def restored(self, label, count):
        if self.display is not None:
            self.display.restored(label, count)

    def select_devices(self, request, *, supports_gpu, label):
        from utils import gpu
        key = (request, supports_gpu)
        with self.lock:
            if key not in self.device_cache:
                self.device_cache[key] = gpu.select_devices(request, supports_gpu=supports_gpu, label=label)
            return list(self.device_cache[key])

    def _choose_device(self, devices):
        return min(devices, key=lambda device: self.active.get(device, 0) +
                   sum(len(q) for q in self.pending.get(device, {}).values()))

    def _submit(self, device, function, args, problem=None, activity=None):
        """Enqueue a lightweight batch descriptor, not its networks or replay."""
        result = Future()
        with self.lock:
            if self.stopped.is_set():
                raise RuntimeError('Comparison queue stopped')
            if device not in self.pools:
                count = self.cpu_workers if device == 'cpu' else self.workers_per_gpu
                self.pools[device] = ProcessPoolExecutor(max_workers=count, mp_context=mp.get_context('spawn'))
                self.pending[device] = OrderedDict()
                self.active[device] = 0
            if activity is not None:
                self.activities[result] = activity
            self.pending[device].setdefault(problem, deque()).append((result, function, args))
            self._dispatch(device)
        return result

    def _dispatch(self, device):
        """Called with the lock held; each problem gets one turn before rotating."""
        limit = self.cpu_workers if device == 'cpu' else self.workers_per_gpu
        queues = self.pending[device]
        while queues and self.active[device] < limit and not self.stopped.is_set():
            first = next(iter(queues))
            if len(queues) > 1 and first == self.last_problem.get(device):
                queues.move_to_end(first)
            problem, batches = queues.popitem(last=False)
            result, function, args = batches.popleft()
            if batches:
                queues[problem] = batches
            if result.cancelled():
                continue
            self.last_problem[device] = problem
            self.active[device] += 1
            if self.display is not None and result in self.activities:
                self.display.started(result, self.activities[result])
            try:
                worker = self.pools[device].submit(function, *args)
            except BaseException as error:
                self.active[device] -= 1
                if self.display is not None:
                    self.display.finished(result)
                self.activities.pop(result, None)
                result.set_exception(error)
                continue
            worker.add_done_callback(lambda future, device=device, result=result:
                                     self._finished(device, result, future))

    def _finished(self, device, result, worker):
        with self.lock:
            self.active[device] -= 1
            if self.display is not None:
                self.display.finished(result)
            self.activities.pop(result, None)
            if not result.cancelled():
                try:
                    result.set_result(worker.result())
                except BaseException as error:
                    result.set_exception(error)
            self._dispatch(device)

    def run(self, algo, problem, gamma, params, chunks, cfg, devices, progress, completed):
        from utils.rollouts import _run_chunk
        jobs = iter(enumerate(chunks))
        pending = {}
        problem_id = progress.label.rsplit(':', 1)[0]

        def submit():
            item = next(jobs, None)
            if item is None:
                return
            index, chunk = item
            with self.lock:
                device = self._choose_device(devices)
                worker_cfg = replace(cfg, device=device) if hasattr(cfg, 'device') else cfg
                future = self._submit(device, _run_chunk,
                    (algo, problem, gamma, params, chunk, worker_cfg), problem=problem_id,
                    activity=(progress.label, len(chunk), device))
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
            # Python 3.12 lacks ProcessPoolExecutor.terminate_workers().
            processes = list((getattr(pool, '_processes', None) or {}).values())
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=2)
            pool.shutdown(wait=False, cancel_futures=True)

    def __exit__(self, kind, value, traceback):
        if kind is not None:
            self.abort()
        else:
            for pool in self.pools.values():
                pool.shutdown(wait=True)


def run_comparison_jobs(jobs, workers_per_gpu=2, cpu_workers=4):
    """Admit every run; device capacity limits batches, never whole problems."""
    from utils.rollouts import run
    jobs = list(jobs)
    if not jobs:
        return
    from utils.progress import ComparisonProgress
    with ComparisonProgress(jobs, workers_per_gpu, cpu_workers) as display, \
            SharedBatchQueue(workers_per_gpu, cpu_workers, display=display) as batches:
        coordinators = ThreadPoolExecutor(max_workers=len(jobs))
        futures = [coordinators.submit(run, **job, batch_queue=batches) for job in jobs]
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
