"""Continue the fixed comparison from completed runs and complete seed batches."""

from itertools import zip_longest
from pathlib import Path
import os
if os.name == 'nt':
    from platform_support.windows import lock_exclusive
else:
    import fcntl

    def lock_exclusive(stream):
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
import json
import shutil

import numpy as np

from algos.families import get_algorithm, canonical_algorithms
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
                    complete=complete,saved_seeds=len(saved),total_seeds=seeds_for(info, name),
                    remaining_seeds=seeds_for(info, name)-len(saved)))
    return rows


def show_saved_progress(root, workers_per_gpu=2, cpu_workers=4):
    rows = inspect(root)
    jobs = [dict(out_dir=Path(root)/row['group']/row['problem_id']/row['algorithm'],
                 algo_name=row['algorithm'],n_seeds=row['total_seeds']) for row in rows]
    display = ComparisonProgress(jobs,workers_per_gpu,cpu_workers)
    display.snapshot = True
    for row in rows:
        display.restored(f"{row['problem_id']}: {row['algorithm']}",row['saved_seeds'])
    display.console.print(display.render())


def seeds_for(info, name):
    """Seeds per problem for one algorithm: the GPU-filling count chosen for it, else the minimum."""
    return info.get('seeds_by_algorithm', {}).get(name, info['seeds'])


def suite_jobs(root, device, seed_batch_size=8, algorithms=None):
    info = json.loads((root/'problems.json').read_text())
    names = info['algorithms'] if algorithms is None else list(algorithms)
    if set(names) - set(info['algorithms']):
        raise ValueError(f'Selected algorithms are absent from {root}: {sorted(set(names)-set(info["algorithms"]))}')
    jobs = []
    for case in info['cases']:
        for name in names:
            config = get_algorithm(name).configuration('matched',info['steps_per_seed'],info['checkpoints'])
            jobs.append(dict(algo_name=name, problem_name=case['problem'], n_seeds=seeds_for(info, name),
                master_seed=info['master_seed'], gamma=info.get('gamma',.99),
                workers=4, overrides=config, out_dir=root/case['id']/name,
                problem_params=case['problem_params'], device=device, seed_batch_size=seed_batch_size,
                workers_per_gpu=1, resume=True))
    return jobs


def continue_suite(root, device, seed_batch_size=8):
    for job in suite_jobs(root, device, seed_batch_size):
        rollouts.run(**job)


def _check_batch_size(seed_batch_size):
    if seed_batch_size != 'auto' and (not isinstance(seed_batch_size, int) or seed_batch_size < 1):
        raise ValueError("seed_batch_size must be a positive integer or 'auto'")


def continue_comparison(source, destination, device='auto', inspect_only=False, seed_batch_size='auto', workers_per_gpu=10, cpu_workers=4):
    if cpu_workers < 1:
        raise ValueError('cpu_workers must be positive')
    if workers_per_gpu < 1:
        raise ValueError('workers_per_gpu must be positive')
    _check_batch_size(seed_batch_size)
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
        lock_exclusive(lock)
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


def saved_ppo_config(root):
    """Recover one consistent legacy PPO experiment, including unstarted problems."""
    configs = []
    for path in root.glob('*/*/ppo-nn/**/meta.json'):
        config = json.loads(path.read_text())['config']
        config.pop('device', None)
        config.setdefault('implementation_version', None)
        config.setdefault('episode_length', None)
        configs.append(config)
    if not configs or any(config != configs[0] for config in configs):
        raise ValueError('Saved PPO settings are missing or inconsistent across problems')
    config = configs[0]
    # The older loop and current loop agree when both divisions are exact.
    rollout = config['horizon'] * config['n_envs']
    if config['total_steps'] % rollout or rollout % config['minibatch_size']:
        raise ValueError('Legacy PPO resume requires full rollouts and minibatches')
    if config['implementation_version'] not in (None, 'paper-v1', 'paper-v2'):
        raise ValueError('Unknown saved PPO implementation version')
    return config


def _grown(name, selected, suites, grow, max_seeds, workers_per_gpu, cpu_workers):
    """One algorithm's jobs; with grow, its seeds per problem raised once to the GPU-filling count
    (at most max_seeds), the same for every problem, recorded so resume keeps it."""
    if not grow:
        return selected
    manifests = [path/'problems.json' for path in suites]
    infos = [json.loads(path.read_text()) for path in manifests]
    chosen = next((info['seeds_by_algorithm'][name] for info in infos
                   if name in info.get('seeds_by_algorithm', {})), None)
    if chosen is None:
        chosen = scheduling.seeds_to_fill(selected, min(job['n_seeds'] for job in selected),
                                          max_seeds, workers_per_gpu, cpu_workers)
        for path, info in zip(manifests, infos):
            if name in info['algorithms']:
                info.setdefault('seeds_by_algorithm', {})[name] = chosen
                rollouts.atomic_write(path, lambda stream, info=info: stream.write(
                    json.dumps(info, indent=2).encode()))
    for job in selected:
        job['n_seeds'], job['one_batch'] = chosen, True
    return selected


def run_prepared_comparison(root, device, seed_batch_size, workers_per_gpu, cpu_workers,
                            algorithms=None, groups=None, saved_config=False, grow=False, max_seeds=None,
                            traces=False):
    """Run the selected problems one GPU algorithm at a time, preserving saved suite manifests;
    CPU-only algorithms (Monte Carlo) train alongside the first GPU algorithm.
    grow: before an algorithm starts, raise its seeds per problem from the manifest's minimum to as
    many as fill the GPU (at most max_seeds), the same for every problem, and record the count.
    traces: every algorithm also keeps its greedy path at each checkpoint on benchmarks.TRACE_PROBLEM."""
    selected_groups = tuple(groups) if groups is not None else ('lqr', 'nlqr')
    suites = [root/group for group in selected_groups]
    queues = [suite_jobs(path,device,seed_batch_size,algorithms) for path in suites]
    jobs = [job for row in zip_longest(*queues) for job in row if job is not None]
    if saved_config:
        config = saved_ppo_config(root)
        for job in jobs:
            if job['algo_name'] != 'ppo-nn':
                raise ValueError('--saved-config supports only --algos ppo-nn')
            if config['total_steps'] != job['overrides']['total_steps']:
                raise ValueError('Saved PPO budget does not match the comparison')
            job['overrides'] = dict(config)
    for job in jobs:  # After --saved-config, which would otherwise drop the flag.
        job['overrides'] = dict(job['overrides'],
                                trace_paths=traces and job['out_dir'].parent.name == benchmarks.TRACE_PROBLEM)
    problem_count = len({job['out_dir'].parent for job in jobs})
    batches = ('batch sizes chosen by throughput probe' if seed_batch_size == 'auto'
               else f'{seed_batch_size} seeds per batch')
    order = list(dict.fromkeys(job['algo_name'] for job in jobs))
    print(f'Comparison queue: {problem_count} problems eligible; {batches}; '
          f'up to {workers_per_gpu} active batches per GPU and {cpu_workers} CPU batches; '
          f'one GPU algorithm at a time, CPU-only ones alongside: {", ".join(order)}',flush=True)
    # One GPU algorithm owns the GPU until every seed of every problem is saved, so its batches
    # can grow to all of its seeds without sharing it; then the next one starts. CPU-only
    # algorithms never touch the GPU, so they train alongside the first GPU algorithm instead
    # of leaving it idle (with --cpu everything shares the CPU, so all go one at a time).
    cpu_only = [name for name in order if device != 'cpu' and 'cuda' not in get_algorithm(name).devices]
    gpu = [name for name in order if name not in cpu_only]
    stages = [cpu_only + gpu[:1]] + [[name] for name in gpu[1:]]
    stages = [stage for stage in stages if stage]
    for index, stage in enumerate(stages, 1):
        print(f'Stage {index}/{len(stages)}: {" + ".join(stage)}',flush=True)
        selected = []
        for name in stage:
            selected += _grown(name, [job for job in jobs if job['algo_name'] == name], suites,
                               grow, max_seeds, workers_per_gpu, cpu_workers)
        scheduling.run_comparison_jobs(selected,workers_per_gpu,cpu_workers)
    if algorithms is None and groups is None:
        benchmarks.comparison_report(suites,root/'report')
    else:
        label = '-'.join(selected_groups)+'__'+('-'.join(algorithms) if algorithms else 'all')
        benchmarks.comparison_report(suites,root/'report'/label,algorithms=algorithms)


def comparison(root, *, resume=False, device='auto', seed_batch_size='auto',
               workers_per_gpu=10, cpu_workers=4, algorithms=None, groups=None, saved_config=False,
               seeds=None, steps=None, max_seeds=None, traces=False):
    """Start or resume selected algorithms/problem groups in a comparison.
    seeds/steps: minimum seeds per problem and algorithm, steps per seed (default 256, 1M);
    max_seeds: ceiling when the GPU could fill more (None: none). Each algorithm trains as many
    seeds per problem as fill the GPU within those bounds; resume reuses the saved values.
    traces: also record every algorithm's greedy path at each checkpoint on one NLQR problem
    (benchmarks.TRACE_PROBLEM) for the report's traces section; saved, so resume keeps it."""
    _check_batch_size(seed_batch_size)
    if min(workers_per_gpu, cpu_workers) < 1:
        raise ValueError('Worker limits must be positive')
    if min(seeds or 1, steps or 1, max_seeds or 1) < 1:
        raise ValueError('seeds, steps and max_seeds must be positive')
    if steps is not None and steps % 2000:
        # The matched profile trains whole PPO rollouts (benchmarks.run_suite checks the same).
        raise ValueError('steps must be a positive multiple of 2000')
    if not resume and max_seeds is not None and max_seeds < (seeds or 256):
        raise ValueError('max_seeds must be at least seeds')  # before creating the directory
    if saved_config and (not resume or list(algorithms or []) != ['ppo-nn']):
        raise ValueError('--saved-config requires resume --algos ppo-nn')
    root = Path(root).resolve()
    algorithms = canonical_algorithms(algorithms) if algorithms is not None else None
    if groups is not None and (not groups or len(set(groups)) != len(groups) or set(groups)-{'lqr','nlqr'}):
        raise ValueError('Select distinct problem groups: lqr, nlqr')
    if resume:
        if not root.is_dir() or not ((root/'comparison.json').is_file() or
                                     (root/'lqr/problems.json').is_file()):
            raise ValueError('Resume requires an existing comparison directory')
    else:
        root.mkdir(parents=True, exist_ok=False)
    saved_selection = {}
    if resume and (root/'comparison.json').exists():
        saved_selection = json.loads((root/'comparison.json').read_text())
        if groups is None:
            groups = saved_selection.get('groups')
            if groups == ['lqr', 'nlqr'] and saved_selection.get('algorithms') is None:
                groups = None
        if algorithms is None:
            algorithms = saved_selection.get('algorithms')
    selected_groups = tuple(groups) if groups is not None else ('lqr', 'nlqr')
    # Older comparisons predate --seeds/--steps and always used 256 seeds of 1M steps.
    saved_seeds = saved_selection.get('seeds', 256)
    saved_steps = saved_selection.get('steps_per_seed', 1_000_000)
    if resume and (seeds not in (None, saved_seeds) or steps not in (None, saved_steps)):
        raise ValueError(f'This comparison was started with {saved_seeds} seeds of {saved_steps} steps')
    saved_max = saved_selection.get('max_seeds')
    if resume and max_seeds not in (None, saved_max):
        raise ValueError(f'This comparison was started with --max-seeds {saved_max}')
    seeds = saved_seeds if resume else (seeds or 256)
    steps = saved_steps if resume else (steps or 1_000_000)
    max_seeds = saved_max if resume else max_seeds
    saved_traces = saved_selection.get('traces', False)
    if resume and traces and not saved_traces:
        raise ValueError('This comparison was started without --traces; its saved batches have no paths')
    traces = saved_traces if resume else traces
    if max_seeds is not None and max_seeds < seeds:
        raise ValueError('max_seeds must be at least seeds')
    if not resume:
        rollouts.atomic_write(root/'comparison.json', lambda stream: stream.write(
            json.dumps(dict(schema=1, seeds=seeds, steps_per_seed=steps, max_seeds=max_seeds,
                            groups=list(selected_groups), algorithms=algorithms, traces=traces)).encode()))
    with (root/'.continuation.lock').open('w') as lock:
        lock_exclusive(lock)
        controls = dict(seeds=seeds, steps=steps, checkpoints=100, master_seed=0)
        # Stage manifests so interruption during generation is recoverable.
        for group in selected_groups:
            target = root/group
            if target.exists():
                info = json.loads((target/'problems.json').read_text())
                expected = dict(seeds=seeds, steps_per_seed=steps, checkpoints=100, master_seed=0)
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
                    algorithms=algorithms or ['monte_carlo', 'ppo-lg', 'td3-lg', 'td-mpc2-lg', 'sac-lg', 'ddpg-lg',
                                'ppo-nn', 'td3-nn', 'td-mpc2-nn', 'sac-nn', 'ddpg-nn'])
            else:
                benchmarks.run_suite(staging, **controls, prepare_only=True,
                    algorithms=algorithms or ['monte_carlo', 'ppo-nn', 'td3-nn', 'td-mpc2-nn', 'sac-nn', 'ddpg-nn'],
                    count=10, generator_seed=0, profile='moderate', gamma=.99,
                    training_profile='matched', include_lqr_reference=False)
            staging.rename(target)
        run_prepared_comparison(root, device, seed_batch_size, workers_per_gpu, cpu_workers,
                                algorithms=algorithms, groups=groups, saved_config=saved_config,
                                grow=True, max_seeds=max_seeds, traces=traces)
