"""Comparison lifecycle commands never require shell orchestration."""

import json

import pytest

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
    jobs, gpu, cpu = jobs_seen[-1]
    assert len(jobs) == 47  # seven LQR algorithms and four on each of ten NLQRs
    assert (gpu, cpu) == (10, 4)
    assert all(j['n_seeds'] == 256 and j['overrides']['total_steps'] == 1_000_000 for j in jobs)
    assert all(j['seed_batch_size'] == 32 and j['resume'] for j in jobs)
    assert all('-lg' not in j['algo_name'] for j in jobs if j['problem_name'] == 'nlqr_energy')
    saved = {p: p.read_bytes() for p in root.glob('*/problems.json')}
    with pytest.raises(FileExistsError):
        args.func(args)
    args = parser.parse_args(['resume', str(root), '--cpu', '--seed-batch-size', '64'])
    args.func(args)
    assert all(j['seed_batch_size'] == 64 for j in jobs_seen[-1][0])
    assert all(p.read_bytes() == data for p, data in saved.items())
    args = parser.parse_args(['inspect', str(root)])
    args.func(args)
    assert len(jobs_seen) == 2
    # main's report dispatcher binds this function at module import.
    monkeypatch.setattr('main.comparison_report', benchmarks.comparison_report)
    args = parser.parse_args(['report', str(root)])
    args.func(args)
    assert len(jobs_seen) == 2 and len(reports) == 3
    assert reports[-1] == ([root/'lqr', root/'nlqr'], root/'report')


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
