"""Problem queues feeding bounded CPU and GPU batch workers."""

from collections import OrderedDict, deque
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor, as_completed, wait, FIRST_COMPLETED
from dataclasses import replace
from threading import Event, RLock, Thread
import multiprocessing as mp

from utils import envs, gpu, resources, rollouts
from utils.progress import ComparisonProgress


class SharedBatchQueue:
    """Rotate ready problem batches independently on each device.

    Coordinators only load/save results. The device pools bound resident training
    processes; admitting another problem does not create another training process.
    """
    def __init__(self, workers_per_gpu=2, cpu_workers=4, display=None, resources=None):
        if min(workers_per_gpu, cpu_workers) < 1:
            raise ValueError('Worker counts must be positive')
        self.workers_per_gpu = workers_per_gpu
        self.cpu_workers = cpu_workers
        self.resources = resources
        self.needs = {}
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
        if self.resources is not None:
            self.poller = Thread(target=self._poll_resources,daemon=True)
            self.poller.start()
        return self

    def _poll_resources(self):
        while not self.stopped.wait(2):
            with self.lock:
                for device in list(self.pending):
                    self._dispatch(device)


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
                self.pools[device] = ProcessPoolExecutor(max_workers=count, mp_context=mp.get_context('spawn'))
                self.pending[device] = OrderedDict()
                self.active[device] = 0
            if need is not None:
                self.needs[result] = need
            if activity is not None:
                self.activities[result] = activity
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
            if self.resources is not None and token in self.needs and not token.cancelled():
                try:
                    decision = self.resources.check(self.needs[token],device)
                    reason = decision.reason
                    allowed = decision.allowed
                except (OSError,RuntimeError,KeyError,ValueError):
                    allowed, reason = False, 'waiting for memory information'
                if not allowed:
                    if self.display is not None and token in self.activities:
                        self.display.waiting(self.activities[token][0],reason)
                    queues.move_to_end(candidate)
                    blocked += 1
                    if blocked >= len(queues):
                        break
                    continue
            blocked = 0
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
                if self.resources is not None and result in self.needs:
                    path = self.resources.reserve(result,self.needs[result],device)
                    worker = self.pools[device].submit(resources.measured_batch,function,args,path,device)
                else:
                    worker = self.pools[device].submit(function, *args)
            except BaseException as error:
                self.active[device] -= 1
                if self.display is not None:
                    self.display.finished(result)
                self.activities.pop(result, None)
                self.needs.pop(result,None)
                if self.resources is not None:
                    self.resources.release(result)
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
            self.needs.pop(result,None)
            if self.resources is not None:
                self.resources.release(result)
            if not result.cancelled():
                try:
                    result.set_result(worker.result())
                except BaseException as error:
                    result.set_exception(error)
            self._dispatch(device)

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
        self.stopped.set()
        if self.poller is not None:
            self.poller.join()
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
