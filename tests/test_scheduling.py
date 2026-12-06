from concurrent.futures import Future
from pathlib import Path
from threading import Barrier
import time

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
    assert defaults.seed_batch_size == 32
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
        workers = list(queue.pools['cpu']._processes.values())
        queue.abort()
        assert all(not worker.is_alive() for worker in workers)
        assert queue.stopped.is_set()


class ManualPool:
    """Controllable workers for testing dispatch order without CUDA hardware."""
    def __init__(self, max_workers, **kwargs):
        self.max_workers = max_workers
        self.submitted = []

    def submit(self, function, *args):
        future = Future()
        self.submitted.append((args, future))
        return future

    def shutdown(self, **kwargs):
        pass


def test_queue_rotates_problems_and_separates_cpu_gpu(monkeypatch):
    monkeypatch.setattr(scheduling, 'ProcessPoolExecutor', ManualPool)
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
    monkeypatch.setattr(scheduling,'ProcessPoolExecutor',ManualPool)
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
    monkeypatch.setattr(scheduling,'ProcessPoolExecutor',ManualPool)
    with SharedBatchQueue(workers_per_gpu=1) as queue:
        devices = queue.select_devices('gpu',supports_gpu=True,label='first')
        assert queue.select_devices('gpu',supports_gpu=True,label='second') == devices
        assert len(calls) == 1
        assert queue._choose_device(devices) == 'cuda:0'
        queue._submit('cuda:0',str,(1,),problem='A')
        assert queue._choose_device(devices) == 'cuda:1'
        queue.pools['cuda:0'].submitted[0][1].set_result(1)


def test_memory_blocked_batch_retries_and_smaller_batch_can_run(monkeypatch):
    monkeypatch.setattr(scheduling,'ProcessPoolExecutor',ManualPool)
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
        assert pool.submitted[0][0][1] == ('small',)  # measured_batch wrapper arguments
        pool.submitted[0][1].set_result('small')
        assert small.result() == 'small' and not large.done()
        available[0] = 10*resources.GiB
        deadline = time.monotonic()+5
        while len(pool.submitted) < 2:
            assert time.monotonic() < deadline
            time.sleep(.02)
        pool.submitted[1][1].set_result('large')
        assert large.result() == 'large'
