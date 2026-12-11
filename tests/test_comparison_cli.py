"""Comparison lifecycle commands never require shell orchestration."""

import json

import pytest

from algos.families import get_algorithm

from main import build_parser
from utils import benchmarks, continuation, scheduling


def test_start_resume_and_rebuild(tmp_path, monkeypatch):
    root = tmp_path/'comparison'
    jobs_seen = []
    reports = []
    # Create real fixed-budget manifests; never launch the full experiment.
    monkeypatch.setattr(scheduling, 'run_comparison_jobs',
                        lambda jobs, gpu, cpu: jobs_seen.append((jobs, gpu, cpu)))
    monkeypatch.setattr(benchmarks, 'comparison_report',
                        lambda roots, out: reports.append((roots, out)))
    parser = build_parser()
    args = parser.parse_args(['compare-all', str(root), '--cpu'])
    args.func(args)
    # One runner call per algorithm, each with every problem of that algorithm.
    runs = len(jobs_seen)
    assert runs == 11 and all(len({j['algo_name'] for j in call[0]}) == 1 for call in jobs_seen)
    jobs = [j for call, _, _ in jobs_seen for j in call]
    assert len(jobs) == 71  # eleven LQR algorithms and six on each of ten NLQRs
    assert all((gpu, cpu) == (10, 4) for _, gpu, cpu in jobs_seen)
    assert all(j['n_seeds'] == 256 and j['overrides']['total_steps'] == 1_000_000 for j in jobs)
    assert all(j['seed_batch_size'] == 'auto' and j['resume'] for j in jobs)
    assert all('-lg' not in j['algo_name'] for j in jobs if j['problem_name'] == 'nlqr_energy')
    saved = {p: p.read_bytes() for p in root.glob('*/problems.json')}
    with pytest.raises(FileExistsError):
        args.func(args)
    args = parser.parse_args(['resume', str(root), '--cpu', '--seed-batch-size', '64'])
    args.func(args)
    assert len(jobs_seen) == 2*runs
    assert all(j['seed_batch_size'] == 64 for call, _, _ in jobs_seen[runs:] for j in call)
    assert all(p.read_bytes() == data for p, data in saved.items())
    args = parser.parse_args(['inspect', str(root)])
    args.func(args)
    assert len(jobs_seen) == 2*runs
    # main's report dispatcher binds this function at module import.
    monkeypatch.setattr('main.comparison_report', benchmarks.comparison_report)
    args = parser.parse_args(['report', str(root)])
    args.func(args)
    assert len(jobs_seen) == 2*runs and len(reports) == 3
    assert reports[-1] == ([root/'lqr', root/'nlqr'], root/'report')


def test_seeds_and_steps_are_saved_and_enforced(tmp_path, monkeypatch):
    root = tmp_path/'comparison'
    jobs_seen = []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs',
                        lambda jobs, gpu, cpu: jobs_seen.append(jobs))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args, **kwargs: None)
    parser = build_parser()
    args = parser.parse_args(['compare-all', str(root), '--cpu', '--groups', 'nlqr', '--algos', 'ppo-nn',
                              '--seeds', '1000', '--steps', '2000', '--seed-batch-size', '32'])
    args.func(args)
    jobs = jobs_seen[-1]
    assert len(jobs) == 10
    assert all(j['n_seeds'] == 1000 and j['overrides']['total_steps'] == 2000 for j in jobs)
    assert all(j['seed_batch_size'] == 32 for j in jobs)
    saved = json.loads((root/'comparison.json').read_text())
    assert (saved['seeds'], saved['steps_per_seed']) == (1000, 2000)
    args = parser.parse_args(['resume', str(root), '--cpu'])
    args.func(args)
    assert all(j['n_seeds'] == 1000 and j['seed_batch_size'] == 'auto' for j in jobs_seen[-1])
    with pytest.raises(ValueError, match='started with 1000 seeds'):
        args = parser.parse_args(['resume', str(root), '--cpu', '--seeds', '256'])
        args.func(args)


def test_steps_must_be_whole_rollouts(tmp_path):
    with pytest.raises(ValueError, match='multiple of 2000'):
        continuation.comparison(tmp_path/'short', steps=100)
    assert not (tmp_path/'short').exists()


def test_auto_batch_size_needs_shared_queue():
    from utils import rollouts
    with pytest.raises(ValueError, match='shared comparison queue'):
        rollouts.run('ppo-nn', 'lqr', 2, seed_batch_size='auto')


def test_resume_rejects_unrelated_directory(tmp_path):
    with pytest.raises(ValueError, match='existing comparison'):
        continuation.comparison(tmp_path, resume=True)


def test_interrupted_preparation_can_resume(tmp_path, monkeypatch):
    root = tmp_path/'comparison'
    original = benchmarks.run_suite
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt
    monkeypatch.setattr(benchmarks, 'run_suite', interrupt)
    with pytest.raises(KeyboardInterrupt):
        continuation.comparison(root)
    assert (root/'lqr/problems.json').exists()
    monkeypatch.setattr(benchmarks, 'run_suite', original)
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda *args: None)
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args: None)
    continuation.comparison(root, resume=True)
    assert len(json.loads((root/'nlqr/problems.json').read_text())['cases']) == 10


@pytest.mark.parametrize('algo', ['td3-nn', 'td-mpc2-nn', 'sac-nn'])
def test_single_algorithm_nonlinear_start_and_resume(tmp_path, monkeypatch, algo):
    root = tmp_path/algo
    calls, reports = [], []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda jobs, gpu, cpu: calls.append((jobs, gpu, cpu)))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda roots, out, **kw: reports.append((roots, kw)))
    parser = build_parser()
    args = parser.parse_args(['compare-all', str(root), '--groups', 'nlqr', '--algos', algo,
                             '--seed-batch-size', '32', '--workers-per-gpu', '10'])
    args.func(args)
    jobs, gpu, cpu = calls[-1]
    assert len(jobs) == 10 and gpu == 10
    assert {j['algo_name'] for j in jobs} == {algo}
    assert {j['problem_name'] for j in jobs} == {'nlqr_energy'}
    assert len({j['out_dir'].parent for j in jobs}) == 10
    assert all(j['n_seeds'] == 256 and j['seed_batch_size'] == 32 for j in jobs)
    assert not (root/'lqr').exists()
    saved = (root/'nlqr/problems.json').read_bytes()
    args = parser.parse_args(['resume', str(root)])
    args.func(args)
    assert [j['out_dir'] for j in calls[-1][0]] == [j['out_dir'] for j in jobs]
    assert (root/'nlqr/problems.json').read_bytes() == saved
    assert reports[-1] == ([root/'nlqr'], {'algorithms': [algo]})


def test_resume_ppo_only_preserves_full_manifests(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda jobs, *args: calls.append(jobs))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args, **kwargs: None)
    root = tmp_path/'full'
    continuation.comparison(root)
    saved = {p: p.read_bytes() for p in root.glob('*/problems.json')}
    parser = build_parser()
    args = parser.parse_args(['resume', str(root), '--algos', 'ppo-nn'])
    args.func(args)
    assert len(calls[-1]) == 11
    assert all(j['algo_name'] == 'ppo-nn' and j['resume'] for j in calls[-1])
    assert all(p.read_bytes() == contents for p, contents in saved.items())


def test_compare_all_runs_one_gpu_algorithm_at_a_time(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda jobs, *args: calls.append(jobs))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args, **kwargs: None)
    algos = ['sac-nn', 'ppo-nn', 'ddpg-nn']
    continuation.comparison(tmp_path/'run', groups=['nlqr'], algorithms=algos, seeds=1000)
    assert [{j['algo_name'] for j in jobs} for jobs in calls] == [{a} for a in algos]
    assert all(len(jobs) == 10 and all(j['n_seeds'] == 1000 for j in jobs) for jobs in calls)
    calls.clear()
    continuation.comparison(tmp_path/'all')
    stages = [{j['algo_name'] for j in jobs} for jobs in calls]
    gpu = [{n for n in stage if 'cuda' in get_algorithm(n).devices} for stage in stages]
    assert all(len(names) == 1 for names in gpu)  # GPU algorithms never share the GPU
    cpu_only = stages[0] - gpu[0]  # CPU-only algorithms train alongside the first GPU algorithm
    assert {'monte_carlo', 'sac-lg', 'ddpg-lg'} <= cpu_only and all(stage == names for stage, names in zip(stages[1:], gpu[1:]))
    names = [n for stage in stages for n in stage]
    assert len(names) == len(set(names)) and {'sac-nn', 'ddpg-nn', 'sac-lg', 'ddpg-lg'} <= set(names)


def test_each_algorithm_fills_the_gpu_with_equal_seeds_per_problem(tmp_path, monkeypatch):
    calls, sized = [], []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda jobs, *args: calls.append(jobs))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args, **kwargs: None)
    def fill(jobs, low, high=None, *args):
        sized.append((jobs[0]['algo_name'], low, high))
        return min(2*low, high) if jobs[0]['algo_name'] == 'ppo-nn' else low
    monkeypatch.setattr(scheduling, 'seeds_to_fill', fill)
    root = tmp_path/'run'
    continuation.comparison(root, groups=['nlqr'], algorithms=['ppo-nn', 'sac-nn'], seeds=1000, max_seeds=5000)
    assert sized == [('ppo-nn', 1000, 5000), ('sac-nn', 1000, 5000)]
    assert [{j['n_seeds'] for j in jobs} for jobs in calls] == [{2000}, {1000}]
    assert all(len(jobs) == 10 for jobs in calls)
    manifest = json.loads((root/'nlqr/problems.json').read_text())
    assert manifest['seeds'] == 1000 and manifest['seeds_by_algorithm'] == {'ppo-nn': 2000, 'sac-nn': 1000}
    assert json.loads((root/'comparison.json').read_text())['max_seeds'] == 5000
    totals = {row['algorithm']: row['total_seeds'] for row in continuation.inspect(root)}
    assert totals == {'ppo-nn': 2000, 'sac-nn': 1000}
    calls.clear()
    continuation.comparison(root, resume=True)
    assert len(sized) == 2  # recorded counts are reused, never re-probed mid-experiment
    assert [{j['n_seeds'] for j in jobs} for jobs in calls] == [{2000}, {1000}]
    with pytest.raises(ValueError, match='max-seeds'):
        continuation.comparison(root, resume=True, max_seeds=9000)
    with pytest.raises(ValueError, match='at least seeds'):
        continuation.comparison(tmp_path/'bad', seeds=1000, max_seeds=500)
    assert not (tmp_path/'bad').exists()  # a rejected start leaves no directory to block the retry


def test_saved_ppo_settings_apply_to_unstarted_problems(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(scheduling, 'run_comparison_jobs', lambda jobs, *args: calls.append(jobs))
    monkeypatch.setattr(benchmarks, 'comparison_report', lambda *args, **kwargs: None)
    root = tmp_path/'full'
    continuation.comparison(root)
    config = dict(calls[0][0]['overrides'])
    # Use an actual neural PPO configuration, as persisted by the older experiment.
    from dataclasses import asdict
    from algos.families import get_algorithm
    algo = get_algorithm('ppo-nn')
    config = asdict(algo.Config(**algo.configuration('matched', 1_000_000, 100)))
    config.update(horizon=250, n_envs=8, minibatch_size=500)
    config.pop('implementation_version')
    path = root/'nlqr/nlqr_00/ppo-nn/batches/00000/meta.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'config': config}))
    parser = build_parser()
    args = parser.parse_args(['resume', str(root), '--algos', 'ppo-nn', '--saved-config'])
    args.func(args)
    assert len(calls[-1]) == 11
    assert all(j['overrides']['horizon'] == 250 and j['overrides']['implementation_version'] is None for j in calls[-1])
    other = root/'nlqr/nlqr_01/ppo-nn/meta.json'
    other.parent.mkdir(parents=True)
    config['horizon'] = 500
    other.write_text(json.dumps({'config': config}))
    before = len(calls)
    with pytest.raises(ValueError, match='inconsistent'):
        args.func(args)
    assert len(calls) == before  # the rejected resume queues nothing
