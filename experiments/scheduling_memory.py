"""Compare persistent executor and managed-worker memory on a small fixed workload.

uv run python -m experiments.scheduling_memory --mode managed --out /tmp/managed.json
Use separate invocations for executor and managed; no saved experiment is modified.
"""

from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
from threading import Event, Thread
import argparse
import json
import multiprocessing as mp
import os
import time

import numpy as np

from algos.families import get_algorithm
from utils import gpu, resources, rollouts, scheduling


def jobs(device):
    configs = {
        'ppo-nn': dict(total_steps=128, horizon=8, n_envs=2, epochs=1, minibatch_size=8,
                       hidden_size=16, n_checkpoints=1, eval_horizon=16),
        'td3-nn': dict(total_steps=128, hidden_sizes=(16, 16), warmup=4, batch_size=4,
                       n_checkpoints=1, eval_horizon=16),
        'ddpg-nn': dict(total_steps=128, hidden_sizes=(16, 16), batch_size=4,
                        n_checkpoints=1, eval_horizon=16),
        'td-mpc2-nn': dict(total_steps=128, hidden_size=16, encoder_dim=16, latent_dim=4, simnorm_dim=4, pretrain=False, num_bins=11,
                           candidates=4, elites=2, prior_candidates=1, horizon=2,
                           batch_size=4, replay_capacity=64, warmup=4, update_every=4,
                           eval_streams=1, n_checkpoints=1, eval_horizon=16),
    }
    return [(name, problem, .5, {}, np.array([11, 22], dtype=np.uint32),
             get_algorithm(name).Config(device=device, **config))
            for problem in ('lqr', 'nlqr_energy') for name, config in configs.items()]



def run_job(*args):
    result = rollouts._run_chunk(*args)
    result['benchmark_gpu_memory'] = gpu.worker_memory(args[-1].device)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=['executor', 'managed'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--compile-threads', type=int, default=1)
    args = parser.parse_args()
    samples, stop = [], Event()
    def observe():
        while not stop.wait(.2):
            samples.append(resources.process_tree_memory(os.getpid()))
    observer = Thread(target=observe, daemon=True)
    observer.start()
    workload = jobs(args.device)
    interactions = sum(len(job[4])*job[5].total_steps for job in workload)
    start = time.monotonic()
    if args.mode == 'executor':
        pool = ProcessPoolExecutor(max_workers=args.workers, mp_context=mp.get_context('spawn'))
        submit = lambda job: pool.submit(run_job, *job)
    else:
        pool = scheduling.SharedBatchQueue(workers_per_gpu=args.workers, cpu_workers=args.workers,
            idle_timeout=3, compile_threads=args.compile_threads)
        pool.__enter__()
        submit = lambda job: pool._submit(args.device, run_job, job, problem=job[1])
    output = dict(mode=args.mode, device=args.device, workers=args.workers,
                  managed_compiler_threads=args.compile_threads, epochs=[],
                  workload=[dict(algorithm=j[0], problem=j[1], seeds=j[4].tolist(), config=asdict(j[5])) for j in workload])
    try:
        for epoch in range(2):
            began = time.monotonic()
            results = [future.result() for future in [submit(job) for job in workload]]
            elapsed = time.monotonic()-began
            output['epochs'].append(dict(seconds=elapsed, steps_per_second=interactions/elapsed,
                gaps=[result['gaps'].tolist() for result in results],
                worker_gpu_peak_bytes=max(r['benchmark_gpu_memory'].get('gpu_peak_allocated', 0) for r in results)))
        output['resident_after_work_bytes'] = resources.process_tree_memory(os.getpid())
        # Compare idle retention after managed workers have time to retire.
        time.sleep(6)
        output['resident_after_idle_bytes'] = resources.process_tree_memory(os.getpid())
        output['wall_seconds'] = time.monotonic()-start
        if args.mode == 'managed':
            workers = [w for p in pool.pools.values() for w in p.workers]
            output['queue_wait_seconds'] = pool.queue_wait_seconds
            output['worker_starts'] = len(workers)
            output['worker_startup_seconds'] = sum(w.startup_seconds or 0 for w in workers)
    finally:
        if args.mode == 'executor':
            pool.shutdown()
        else:
            pool.__exit__(None, None, None)
        stop.set()
        observer.join()
    output['peak_tree_pss_bytes'] = max(samples, default=0)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2))
    print(json.dumps({k:v for k,v in output.items() if k not in ('epochs', 'workload')}, indent=2))
    print('Epoch seconds:', [e['seconds'] for e in output['epochs']])


if __name__ == '__main__':
    main()
