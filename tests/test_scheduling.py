from concurrent.futures import Future
from pathlib import Path
from threading import Barrier
import time
import os
import subprocess
import sys

import numpy as np
import pytest

from main import build_parser
from utils import benchmarks, resources, scheduling, rollouts, gpu
from utils.scheduling import SharedBatchQueue, run_comparison_jobs


@pytest.fixture(autouse=True)
def ample_test_memory(monkeypatch):
    monkeypatch.setattr(resources,'read_snapshot',lambda device: resources.Snapshot(
        100*resources.GiB,128*resources.GiB,100*resources.GiB,128*resources.GiB))


def rendezvous(folder, index):
    """Both jobs must be running simultaneously to pass this barrier."""
    folder = Path(folder)
    (folder/str(index)).touch()
    deadline = time.monotonic()+10
    while len(list(folder.iterdir())) < 2:
        if time.monotonic() > deadline:
            raise RuntimeError('Jobs did not overlap')
        time.sleep(.01)
    return index


def test_shared_workers_overlap(tmp_path):
    with SharedBatchQueue(cpu_workers=2) as queue:
        first = queue._submit('cpu', rendezvous, (str(tmp_path), 0))
        second = queue._submit('cpu', rendezvous, (str(tmp_path), 1))
        assert first.result(timeout=20) == 0
        assert second.result(timeout=20) == 1
        assert len(queue.pools) == 1
        assert queue.pools['cpu']._max_workers == 2


def test_concurrent_runs_save_and_resume_independently(tmp_path):
    config = dict(total_steps=8,horizon=2,n_checkpoints=2,eval_horizon=32)
    jobs = [dict(algo_name='monte_carlo',problem_name=problem,n_seeds=3,workers=1,seed_batch_size=2,
                 gamma=.5,overrides=config,out_dir=tmp_path/name,resume=True)
            for name,problem in (('lqr_job','lqr'),('nlqr_job','nlqr_energy'))]
    run_comparison_jobs(jobs,workers_per_gpu=2)
    first, _ = rollouts.load(jobs[0]['out_dir'])
    second, _ = rollouts.load(jobs[1]['out_dir'])
    for job,actual in zip(jobs, (first,second)):
        reference = dict(job, out_dir=tmp_path/(job['out_dir'].name+'_serial'))
        rollouts.run(**reference)
        np.testing.assert_array_equal(actual['gaps'],rollouts.load(reference['out_dir'])[0]['gaps'])
    saved = {p:p.read_bytes() for p in tmp_path.rglob('*') if p.is_file()}
    run_comparison_jobs(jobs,workers_per_gpu=2)
    assert all(p.read_bytes() == value for p,value in saved.items())


def test_prepare_suite_does_not_train(tmp_path,monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError('Preparation must not start training')
    monkeypatch.setattr(rollouts,'run',unexpected)
    root = benchmarks.run_suite(tmp_path/'suite',count=1,seeds=1,steps=2000,
        gamma=.5,algorithms=['monte_carlo'],training_profile='matched',
        include_lqr_reference=False,prepare_only=True)
    assert (root/'problems.json').exists()
    assert not (root/'summary.json').exists()


def test_continue_cli_worker_default_and_override():
    parser = build_parser()
    defaults = parser.parse_args(['continue-comparison','a','b'])
    assert defaults.workers_per_gpu == 10
    assert defaults.cpu_workers == 4
    assert defaults.seed_batch_size == 'auto'
    assert parser.parse_args(['continue-comparison','a','b','--seed-batch-size','32']).seed_batch_size == 32
    assert parser.parse_args(['continue-comparison','a','b','--max-gpu-batches','3']).workers_per_gpu == 3
    assert parser.parse_args(['continue-comparison','a','b','--workers-per-gpu','1']).workers_per_gpu == 1


def wait_for_stop(folder):
    Path(folder,'started').touch()
    time.sleep(30)


def test_abort_stops_active_workers(tmp_path):
    with SharedBatchQueue(cpu_workers=1) as queue:
        queue._submit('cpu',wait_for_stop,(str(tmp_path),))
        deadline = time.monotonic()+10
        while not (tmp_path/'started').exists():
            assert time.monotonic() < deadline
            time.sleep(.01)
        workers = [w.process for w in queue.pools['cpu'].workers]
        queue.abort()
        assert all(not worker.is_alive() for worker in workers)
        assert queue.stopped.is_set()


class ManualWorker:
    def __init__(self, pool):
        self.pool = pool
        self.state = 'ready'
        self.compatibility = None
        self.baseline = resources.MemoryNeed(0)
        self.path = '/missing-test-heartbeat'
        self.idle_since = time.monotonic()

    def submit(self, function, args, compatibility=None):
        self.state = 'running'
        self.compatibility = compatibility
        future = Future()
        future.add_done_callback(lambda _: setattr(self, 'state', 'saving'))
        self.pool.submitted.append((args, future))
        return future

    def saved(self):
        self.state = 'idle'
        self.idle_since = time.monotonic()

    def retire(self):
        self.state = 'stopped'
        return True


class ManualPool:
    """Controllable explicitly assigned workers, without CUDA hardware."""
    def __init__(self, max_workers, *args, **kwargs):
        self.max_workers = self._max_workers = max_workers
        self.submitted = []
        self.workers = []

    def idle(self, compatibility=None):
        return next((w for w in self.workers if w.state in ('ready', 'idle')), None)

    def capacity(self):
        return sum(w.state != 'stopped' for w in self.workers) < self.max_workers

    def create(self):
        worker = ManualWorker(self)
        self.workers.append(worker)
        return worker

    def shutdown(self, **kwargs):
        pass


def test_queue_rotates_problems_and_separates_cpu_gpu(monkeypatch):
    monkeypatch.setattr(scheduling, 'WorkerPool', ManualPool)
    with SharedBatchQueue(workers_per_gpu=1,cpu_workers=1) as queue:
        a1 = queue._submit('cuda:0',str,('a1',),problem='A')
        a2 = queue._submit('cuda:0',str,('a2',),problem='A')
        a3 = queue._submit('cuda:0',str,('a3',),problem='A')
        b = queue._submit('cuda:0',str,('b',),problem='B')
        c = queue._submit('cuda:0',str,('c',),problem='C')
        cpu = queue._submit('cpu',str,('cpu',),problem='CPU')
        gpu_pool = queue.pools['cuda:0']
        cpu_pool = queue.pools['cpu']
        assert len(gpu_pool.submitted) == len(cpu_pool.submitted) == 1
        cpu_pool.submitted[0][1].set_result('cpu')
        assert cpu.result() == 'cpu' and not a1.done()
        for index, expected in enumerate(('a1','b','c','a2','a3')):
            args, future = gpu_pool.submitted[index]
            assert args == (expected,)
            assert queue.active['cuda:0'] == 1
            future.set_result(expected)
        assert [f.result() for f in (a1,a2,a3,b,c)] == ['a1','a2','a3','b','c']
        assert queue.active['cuda:0'] == 0


def test_every_problem_can_enqueue_even_with_one_gpu_slot(monkeypatch):
    barrier = Barrier(5)
    def coordinate(**job):
        # No run may block later problems from reaching their batch queue.
        assert job['batch_queue'].workers_per_gpu == 1
        barrier.wait(timeout=5)
    monkeypatch.setattr(rollouts,'run',coordinate)
    run_comparison_jobs([dict(out_dir=Path(f'/tmp/problem_{i}/monte_carlo'),
                             algo_name='monte_carlo',n_seeds=1) for i in range(5)],workers_per_gpu=1)


def test_dispatch_respects_gpu_capacity(monkeypatch):
    monkeypatch.setattr(scheduling,'WorkerPool',ManualPool)
    with SharedBatchQueue(workers_per_gpu=2) as queue:
        results = [queue._submit('cuda:0',str,(i,),problem=i) for i in range(10)]
        pool = queue.pools['cuda:0']
        assert len(pool.submitted) == 2
        for i in range(10):
            assert queue.active['cuda:0'] <= 2
            pool.submitted[i][1].set_result(i)
        assert [future.result() for future in results] == list(range(10))


def test_device_discovery_is_shared_and_placement_uses_all_gpus(monkeypatch):
    calls = []
    def discover(*args, **kwargs):
        calls.append(args)
        return ['cuda:0','cuda:1']
    monkeypatch.setattr(gpu,'select_devices',discover)
    monkeypatch.setattr(scheduling,'WorkerPool',ManualPool)
    with SharedBatchQueue(workers_per_gpu=1) as queue:
        devices = queue.select_devices('gpu',supports_gpu=True,label='first')
        assert queue.select_devices('gpu',supports_gpu=True,label='second') == devices
        assert len(calls) == 1
        assert queue._choose_device(devices) == 'cuda:0'
        queue._submit('cuda:0',str,(1,),problem='A')
        assert queue._choose_device(devices) == 'cuda:1'
        queue.pools['cuda:0'].submitted[0][1].set_result(1)


def test_memory_blocked_batch_retries_and_smaller_batch_can_run(monkeypatch):
    monkeypatch.setattr(scheduling,'WorkerPool',ManualPool)
    available = [4*resources.GiB]
    monkeypatch.setattr(resources,'read_snapshot',lambda device: resources.Snapshot(
        available[0],16*resources.GiB))
    controller = resources.ResourceController()
    with SharedBatchQueue(cpu_workers=1,resources=controller) as queue:
        large = queue._submit('cpu',str,('large',),problem='large',need=resources.MemoryNeed(4*resources.GiB))
        assert not queue.pools['cpu'].submitted
        small = queue._submit('cpu',str,('small',),problem='small',need=resources.MemoryNeed(resources.GiB))
        pool = queue.pools['cpu']
        assert len(pool.submitted) == 1
        assert pool.submitted[0][0] == ('small',)
        pool.submitted[0][1].set_result('small')
        assert small.result() == 'small' and not large.done()
        available[0] = 10*resources.GiB
        deadline = time.monotonic()+5
        while len(pool.submitted) < 2:
            assert time.monotonic() < deadline
            time.sleep(.02)
        pool.submitted[1][1].set_result('large')
        assert large.result() == 'large'


def crash_worker():
    os._exit(7)


def worker_pid():
    return os.getpid()


def test_worker_failure_resolves_future_and_replacement_runs():
    with SharedBatchQueue(cpu_workers=1) as queue:
        crashed = queue._submit('cpu', crash_worker, ())
        with pytest.raises(RuntimeError, match='exited'):
            crashed.result(timeout=20)
        assert queue._submit('cpu', worker_pid, ()).result(timeout=20) > 0


def test_idle_retirement_and_recreation():
    with SharedBatchQueue(cpu_workers=1, idle_timeout=.1) as queue:
        first = queue._submit('cpu', worker_pid, ()).result(timeout=20)
        worker = queue.pools['cpu'].workers[0]
        deadline = time.monotonic()+10
        while worker.state != 'stopped':
            assert time.monotonic() < deadline
            time.sleep(.05)
        second = queue._submit('cpu', worker_pid, ()).result(timeout=20)
        assert first != second


def test_worker_is_not_reused_until_save_acknowledged():
    with SharedBatchQueue(cpu_workers=1) as queue:
        first = queue._submit('cpu', worker_pid, (), activity=('first', 1, 'cpu'))
        pid = first.result(timeout=20)
        second = queue._submit('cpu', worker_pid, ())
        assert not second.done()
        assert queue.pools['cpu'].workers[0].state == 'saving'
        queue._saved(first)
        assert second.result(timeout=20) == pid


def test_memory_pressure_retires_only_idle_workers(monkeypatch):
    monkeypatch.setattr(scheduling, 'WorkerPool', ManualPool)
    available = [10*resources.GiB]
    monkeypatch.setattr(resources, 'read_snapshot', lambda device: resources.Snapshot(available[0],16*resources.GiB))
    monkeypatch.setattr(resources, 'process_tree_memory', lambda pid: resources.GiB)
    with SharedBatchQueue(cpu_workers=2, resources=resources.ResourceController(), retirement_cooldown=0) as queue:
        first = queue._submit('cpu', str, ('first',), need=resources.MemoryNeed(resources.GiB))
        pool = queue.pools['cpu']
        pool.workers[0].process = type('Process', (), {'pid': 123})()
        pool.submitted[0][1].set_result('first')
        assert first.result() == 'first'
        available[0] = 2*resources.GiB
        pending = queue._submit('cpu', str, ('second',), need=resources.MemoryNeed(resources.GiB))
        assert pool.workers[0].state == 'stopped'
        assert not pending.done()
        available[0] = 10*resources.GiB
        queue._changed()
        pool.submitted[1][1].set_result('second')
        assert pending.result() == 'second'


def child_process(folder):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    Path(folder, 'child').write_text(str(child.pid))
    return child.pid


def test_retiring_worker_stops_descendants(tmp_path):
    with SharedBatchQueue(cpu_workers=1, idle_timeout=.1) as queue:
        pid = queue._submit('cpu', child_process, (str(tmp_path),)).result(timeout=20)
        worker = queue.pools['cpu'].workers[0]
        deadline = time.monotonic()+10
        while worker.state != 'stopped':
            assert time.monotonic() < deadline
            time.sleep(.05)
        while Path(f'/proc/{pid}/status').exists():
            if 'State:\tZ' in Path(f'/proc/{pid}/status').read_text():
                break  # dead, awaiting the host's orphan reaper
            assert time.monotonic() < deadline
            time.sleep(.05)


def test_save_failure_aborts_without_claiming_completed_seeds(tmp_path, monkeypatch):
    def broken_save(*args, **kwargs):
        raise OSError('simulated disk failure')
    monkeypatch.setattr(rollouts, 'save_batch', broken_save)
    job = dict(algo_name='monte_carlo', problem_name='lqr', n_seeds=1, workers=1,
               seed_batch_size=1, gamma=.5, overrides=dict(total_steps=4,horizon=2,
               n_checkpoints=1,eval_horizon=16),out_dir=tmp_path/'problem'/'monte_carlo',resume=True)
    with pytest.raises(OSError, match='simulated disk'):
        run_comparison_jobs([job], cpu_workers=1)
    assert not (job['out_dir']/'meta.json').exists()
    assert not list(job['out_dir'].glob('batches/*/meta.json'))


def _sizing_queue(monkeypatch, filled):
    """A queue whose probe reports the GPU full at ``filled`` seeds; records the probe's ceiling."""
    batches = SharedBatchQueue(1, 1, resources=object())
    seen = {}
    monkeypatch.setattr(batches, 'select_devices', lambda *args, **kwargs: ['cuda:0'])
    monkeypatch.setattr(batches, '_restore_cost', lambda key: None)
    def probe(device, task, key, first, most, need_for, hint=None):
        seen.update(first=first, most=most)
        return min(filled, most)
    monkeypatch.setattr(batches, '_choose_size', probe)
    return batches, seen


def test_seed_count_fills_the_gpu_between_minimum_and_maximum(monkeypatch):
    job = dict(algo_name='ppo-nn', problem_name='nlqr', gamma=.99, problem_params={},
               overrides={}, device='gpu', seed_batch_size='auto')
    batches, seen = _sizing_queue(monkeypatch, 25_000)
    assert batches.seeds_to_fill(job, 10, 1000) == 2500  # the GPU's 25,000 shared by ten problems
    assert seen == dict(first=rollouts.AUTO_CHUNK, most=sys.maxsize)  # no ceiling: the GPU decides
    assert batches.seeds_to_fill(job, 10, 1000, 2000) == 2000 and seen['most'] == 20_000
    batches, _ = _sizing_queue(monkeypatch, 5_000)
    assert batches.seeds_to_fill(job, 10, 1000) == 1000  # the minimum holds when the GPU fills earlier
    probed = []
    monkeypatch.setattr(batches, '_choose_size', lambda *args, **kwargs: probed.append(1))
    assert batches.seeds_to_fill(dict(job, algo_name='monte_carlo'), 10, 1000) == 1000
    assert batches.seeds_to_fill(dict(job, seed_batch_size=32), 10, 1000) == 1000 and not probed


def test_pool_waits_for_every_problem_before_its_first_batch(monkeypatch):
    from threading import Thread
    from types import SimpleNamespace
    batches = SharedBatchQueue(1, 1)
    batches.expected['ppo-nn'] = 3
    pool = SimpleNamespace(members=['nlqr_05'])
    late = Thread(target=lambda: (time.sleep(.3), pool.members.extend(['nlqr_00', 'nlqr_01'])))
    late.start()
    batches._await_members('ppo-nn', pool)
    late.join()
    assert len(pool.members) == 3
    monkeypatch.setattr(scheduling, 'JOIN_WAIT', .2)
    batches.expected['ppo-nn'] = 4  # one problem never joins (already finished): stop waiting
    start = time.monotonic()
    batches._await_members('ppo-nn', pool)
    assert .2 <= time.monotonic()-start < 2


def test_sized_pool_takes_every_seed_of_every_problem(monkeypatch):
    from types import SimpleNamespace
    batches = SharedBatchQueue(1, 1)
    batches.costs['measured'] = resources.SeedCost(1, 1, 1)
    members = [SimpleNamespace(label=f'nlqr_0{i}: ppo-nn', items=[(0, np.arange(32)), (1, np.arange(19))],
                               context=lambda device, i=i: (None, 'measured' if i == 3 else f'key{i}'))
               for i in range(10)]
    pool = SimpleNamespace(size=None, growing=True, measured=None)
    batches._size_one_batch('cuda:0', pool, members)
    # A remembered size from an earlier run must not cap it: only memory may split the batch.
    assert (pool.size, pool.growing, pool.measured) == (510, False, 'measured')


def test_large_batch_out_of_memory_retries_half_with_the_same_seeds():
    from types import SimpleNamespace
    batches = SharedBatchQueue(1, 1)
    members = [SimpleNamespace(label=f'nlqr_0{i}: ppo-nn', items=__import__('collections').deque(),
                               outstanding=2) for i in range(2)]
    group = [(m, j, np.arange(32*j, 32*j+32), 'key') for m in members for j in range(2)]
    pool = SimpleNamespace(size=128, growing=True)
    error = RuntimeError('Traceback ...\ntorch.OutOfMemoryError: CUDA out of memory. Tried to allocate 3.89 GiB')
    assert scheduling._out_of_memory(error) and not scheduling._out_of_memory(RuntimeError('ValueError: x'))
    batches._retry_smaller(Future(), group, pool)
    for m in members:  # every piece back with its problem, in order; nothing left outstanding
        assert [index for index, _ in m.items] == [0, 1] and m.outstanding == 0
    assert (pool.size, pool.growing) == (64, False)
