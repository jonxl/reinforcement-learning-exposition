"""Continue the fixed comparison from completed runs and complete seed batches."""

from itertools import zip_longest
from pathlib import Path
import fcntl
import json
import shutil

import numpy as np

from algos.families import get_algorithm
from utils import benchmarks, rollouts, scheduling
from utils.progress import ComparisonProgress


def inspect(root):
    """List saved seeds for every manifest case, including untouched problems."""
    root = Path(root)
    rows = []
    for group in ('lqr','nlqr'):
        manifest = root/group/'problems.json'
        if not manifest.exists():
            continue
        info = json.loads(manifest.read_text())
        for case in info['cases']:
            for name in info['algorithms']:
                folder = root/group/case['id']/name
                complete = (folder/'meta.json').exists() and (folder/'arrays.npz').exists()
                folders = [folder] if complete else [p.parent for p in sorted((folder/'batches').glob('*/meta.json'))]
                saved = set()
                for path in folders:
                    with np.load(path/'arrays.npz') as arrays:
                        if arrays['steps'][-1] == info['steps_per_seed']:
                            saved.update(arrays['seeds'].tolist())
                rows.append(dict(group=group,problem_id=case['id'],algorithm=name,
                    complete=complete,saved_seeds=len(saved),total_seeds=info['seeds'],
                    remaining_seeds=info['seeds']-len(saved)))
    return rows


def show_saved_progress(root, workers_per_gpu=2, cpu_workers=4):
    rows = inspect(root)
    jobs = [dict(out_dir=Path(root)/row['group']/row['problem_id']/row['algorithm'],
                 algo_name=row['algorithm'],n_seeds=row['total_seeds']) for row in rows]
    display = ComparisonProgress(jobs,workers_per_gpu,cpu_workers)
    for row in rows:
        display.restored(f"{row['problem_id']}: {row['algorithm']}",row['saved_seeds'])
    display.console.print(display.render())


def suite_jobs(root, device, seed_batch_size=8):
    info = json.loads((root/'problems.json').read_text())
    jobs = []
    for case in info['cases']:
        for name in info['algorithms']:
            config = get_algorithm(name).configuration('matched',info['steps_per_seed'],info['checkpoints'])
            jobs.append(dict(algo_name=name, problem_name=case['problem'], n_seeds=info['seeds'],
                master_seed=info['master_seed'], gamma=info.get('gamma',.99),
                workers=4, overrides=config, out_dir=root/case['id']/name,
                problem_params=case['problem_params'], device=device, seed_batch_size=seed_batch_size,
                workers_per_gpu=1, resume=True))
    return jobs


def continue_suite(root, device, seed_batch_size=8):
    for job in suite_jobs(root, device, seed_batch_size):
        rollouts.run(**job)


def continue_comparison(source, destination, device='auto', inspect_only=False, seed_batch_size=32, workers_per_gpu=10, cpu_workers=4):
    if cpu_workers < 1:
        raise ValueError('cpu_workers must be positive')
    if workers_per_gpu < 1:
        raise ValueError('workers_per_gpu must be positive')
    if seed_batch_size < 1:
        raise ValueError('seed_batch_size must be positive')
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError('Source and continuation must be separate directories')
    info = json.loads((source/'lqr/problems.json').read_text())
    expected = dict(seeds=256,steps_per_seed=1_000_000,master_seed=0,checkpoints=100)
    if any(info.get(k) != v for k,v in expected.items()):
        raise ValueError('Continuation requires the fixed compare-all controls: 256 seeds, 1M steps, 100 checkpoints, master seed 0')
    if info.get('profile') != 'matched-bounded-lqr':
        raise ValueError('Expected a matched bounded LQR source')
    if inspect_only:
        show_saved_progress(destination if destination.exists() else source, workers_per_gpu, cpu_workers)
        return
    destination.mkdir(parents=True,exist_ok=True)
    with (destination/'.continuation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | fcntl.LOCK_NB)
        marker = destination/'continuation.json'
        if marker.exists():
            if json.loads(marker.read_text())['source'] != str(source):
                raise ValueError('Continuation destination belongs to another source')
        else:
            if any(p.name != '.continuation.lock' for p in destination.iterdir()):
                raise ValueError('Choose a fresh continuation directory')
            staging = destination/'.snapshot'
            staging.mkdir()
            for group in ('lqr','nlqr'):
                if (source/group).exists():
                    shutil.copytree(source/group,staging/group,
                                    ignore=shutil.ignore_patterns('benchmark_report','.build','.*'))
            for group in staging.iterdir():
                group.rename(destination/group.name)
            staging.rmdir()
            marker.write_text(json.dumps(dict(source=str(source),controls=expected,
                note='Completed results copied unchanged. Partial seed batches restart; saved complete batches are reused. '
                     'Continuation may mix original and compiled Adam; see per-batch provenance.'),indent=2))
        if not (destination/'nlqr/problems.json').exists():
            # Prepare in a staging directory; interruption cannot leave a partial manifest in use.
            staging = destination/'.nlqr-prepare'
            if staging.exists():
                shutil.rmtree(staging)
            benchmarks.run_suite(staging,count=10,seeds=256,steps=1_000_000,workers=4,
                generator_seed=0,master_seed=0,gamma=.99,
                algorithms=['monte_carlo','ppo-nn','td3-nn','td-mpc2-nn'],profile='moderate',
                checkpoints=100,device=device,seed_batch_size=seed_batch_size,workers_per_gpu=1,
                training_profile='matched',include_lqr_reference=False,prepare_only=True)
            staging.rename(destination/'nlqr')
        run_prepared_comparison(destination, device, seed_batch_size, workers_per_gpu, cpu_workers)


def run_prepared_comparison(root, device, seed_batch_size, workers_per_gpu, cpu_workers):
    """Run missing batches through the shared queue, then rebuild reports."""
    groups = [suite_jobs(root/group,device,seed_batch_size) for group in ('lqr','nlqr')]
    # Alternating suites puts LQR and NLQR work into the shared queue together.
    jobs = [job for pair in zip_longest(*groups) for job in pair if job is not None]
    problem_count = len({job['out_dir'].parent for job in jobs})
    print(f'Comparison queue: {problem_count} problems eligible; {seed_batch_size} seeds per batch; '
          f'up to {workers_per_gpu} active batches per GPU and {cpu_workers} CPU batches',flush=True)
    scheduling.run_comparison_jobs(jobs,workers_per_gpu,cpu_workers)
    benchmarks.comparison_report([root/'lqr',root/'nlqr'],root/'report')


def comparison(root, *, resume=False, device='auto', seed_batch_size=32,
               workers_per_gpu=10, cpu_workers=4):
    """Start or resume the fixed comparison in one directory."""
    if min(seed_batch_size, workers_per_gpu, cpu_workers) < 1:
        raise ValueError('Batch size and worker limits must be positive')
    root = Path(root).resolve()
    if resume:
        if not root.is_dir() or not ((root/'comparison.json').is_file() or
                                     (root/'lqr/problems.json').is_file()):
            raise ValueError('Resume requires an existing comparison directory')
    else:
        root.mkdir(parents=True, exist_ok=False)
    if not resume:
        rollouts.atomic_write(root/'comparison.json', lambda stream: stream.write(
            json.dumps(dict(schema=1, seeds=256, steps_per_seed=1_000_000)).encode()))
    with (root/'.continuation.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        controls = dict(seeds=256, steps=1_000_000, checkpoints=100, master_seed=0)
        # Stage manifests so interruption during generation is recoverable.
        for group in ('lqr', 'nlqr'):
            target = root/group
            if target.exists():
                info = json.loads((target/'problems.json').read_text())
                expected = dict(seeds=256, steps_per_seed=1_000_000, checkpoints=100, master_seed=0)
                if any(info.get(k) != v for k, v in expected.items()):
                    raise ValueError('Resume requires the fixed comparison controls')
                if group == 'lqr' and info.get('profile') != 'matched-bounded-lqr':
                    raise ValueError('Expected a matched bounded LQR comparison')
                if group == 'nlqr' and info.get('training_profile') != 'matched':
                    raise ValueError('Expected matched NLQR training settings')
                continue
            staging = root/f'.{group}-prepare'
            if staging.exists():
                shutil.rmtree(staging)
            if group == 'lqr':
                benchmarks.run_matched(staging, **controls, prepare_only=True,
                    algorithms=['monte_carlo', 'ppo-lg', 'td3-lg', 'td-mpc2-lg',
                                'ppo-nn', 'td3-nn', 'td-mpc2-nn'])
            else:
                benchmarks.run_suite(staging, **controls, prepare_only=True,
                    algorithms=['monte_carlo', 'ppo-nn', 'td3-nn', 'td-mpc2-nn'],
                    count=10, generator_seed=0, profile='moderate', gamma=.99,
                    training_profile='matched', include_lqr_reference=False)
            staging.rename(target)
        run_prepared_comparison(root, device, seed_batch_size, workers_per_gpu, cpu_workers)
