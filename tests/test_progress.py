from io import StringIO

from rich.console import Console
import numpy as np
import pytest

from algos import ppo, td_mpc2
from utils import envs, progress, rollouts


def display(total=4):
    return progress.RunProgress('test', total, Console(file=StringIO(), force_terminal=True, width=150))


def test_rows_removed_counts_idempotent_and_late_updates_ignored():
    p = display()
    with p:
        p.handle(('update', 0, (11, 12), 8, 16, 'iteration 1/2', 'training'))
        p.handle(('update', 1, (13,), 4, 16, 'updates 1', 'training'))
        assert len(p.active) == 3
        p.handle(('finish', 0, (11, 12)))
        p.complete_batch(0, (11, 12))
        p.handle(('update', 0, (11,), 16, 16, '', 'training'))
        assert set(p.active) == {(1, 13)}
        assert p.bars.tasks[0].completed == 2
        p.handle(('finish', 1, (13,)))
        p.handle(('update', 1, (14,), 0, 16, '', 'training'))
        assert set(p.active) == {(1, 14)}
        p.handle(('finish', 1, (14,)))
        assert len(p.bars.tasks) == 1
        assert p.bars.tasks[0].completed == 4


def test_throttling_keeps_start_end_and_phase_changes(monkeypatch):
    monkeypatch.setattr(progress.time, 'monotonic', lambda: 10.)
    events = []
    with progress.reporting(events.append, 0):
        progress.update([1], 0, 100)
        progress.update([1], 1, 100)
        progress.update([1], 2, 100)
        progress.update([1], 50, 100, phase='evaluating')
        progress.update([1], 100, 100)
        progress.finish([1])
    progress.update([1], 0, 100)  # scope must not leak to another run
    assert len(events) == 4
    assert [e[3] for e in events[:-1]] == [0, 50, 100]


def test_exception_cleans_active_rows_without_claiming_completion():
    p = display()
    with pytest.raises(ValueError), p:
        p.handle(('update', 0, (1,), 3, 10, '', 'training'))
        raise ValueError('training failed')
    assert not p.active
    assert p.bars.tasks[0].completed == 0
    assert 'incomplete' in p.bars.tasks[0].fields['detail']


def test_cpu_process_progress_transport(tmp_path, monkeypatch):
    p = display()
    events = []
    handle = p.handle
    def record(event):
        events.append(event)
        handle(event)
    p.handle = record
    monkeypatch.setattr(rollouts, 'RunProgress', lambda *args: p)
    rollouts.run('ppo-nn', n_seeds=4, gamma=.5, workers=2, seed_batch_size=1,
                 overrides=dict(total_steps=16, horizon=8, n_envs=2, epochs=1,
                                minibatch_size=4, n_checkpoints=1, eval_horizon=64),
                 out_dir=tmp_path/'run')
    assert {e[1] for e in events if e[0] == 'update'} == {0, 1, 2, 3}
    assert p.bars.tasks[0].completed == 4
    assert not p.active


def test_reporting_preserves_ppo_results():
    cfg = ppo.NNConfig(total_steps=16, horizon=8, n_envs=2, epochs=1,
                        minibatch_size=4, n_checkpoints=1, eval_horizon=64)
    problem = envs.make_problem('lqr', gamma=.5)
    before = ppo.train_nn(problem, [3, 7], cfg)
    events = []
    with progress.reporting(events.append, 0):
        after = ppo.train_nn(problem, [3, 7], cfg)
    for key in before:
        if isinstance(before[key], np.ndarray):
            np.testing.assert_array_equal(before[key], after[key])
    assert events[-1] == ('finish', 0, (3, 7))


def test_td_reports_all_active_seeds():
    cfg = td_mpc2.NNConfig(hidden_size=8, latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False, num_critics=2, num_bins=21,
        total_steps=4, horizon=2, warmup=4, update_every=2, episode_length=8,
        batch_size=2, candidates=4, elites=2, prior_candidates=1, iterations=1,
        n_checkpoints=1, eval_horizon=64, eval_streams=1)
    events = []
    with progress.reporting(events.append, 0):
        td_mpc2.train_nn(envs.make_problem('lqr', gamma=.5), [3, 7], cfg)
    assert all(e[2] == (3, 7) for e in events)
    assert events[-1] == ('finish', 0, (3, 7))


def test_cached_seeds_do_not_contribute_to_eta_rate():
    p = display(total=32)
    with p:
        p.restore_batch(-1, tuple(range(24)))
        task = p.bars.tasks[0]
        assert task.completed == 24
        assert str(progress.RemainingTime().render(task)) == '-:--:--'
        p.restore_batch(-1, tuple(range(24)))
        assert task.fields['cached'] == 24
        p.complete_batch(0, (24, 25))
        assert task.fields['work'] - task.fields['cached'] == 2


def test_comparison_table_distinguishes_saved_active_and_queued(tmp_path):
    stream = StringIO()
    jobs = [dict(out_dir=tmp_path/name/'td3-nn',algo_name='td3-nn',n_seeds=256)
            for name in ('nlqr_00','nlqr_01')]
    p = progress.ComparisonProgress(jobs,console=Console(file=stream,width=120))
    p.restored('nlqr_00: td3-nn',32)
    p.restored('nlqr_01: td3-nn',0)
    p.started('batch',('nlqr_00: td3-nn',32,'cuda:0'))
    p.console.print(p.render())
    text = stream.getvalue()
    assert '32/256' in text and '0/256' in text
    assert 'running 32' in text and 'queued' in text
    assert 'G32' not in text
    assert p.rows['nlqr_00: td3-nn']['saved'] == 32
    p.finished('batch')
    p.restored('nlqr_00: td3-nn',64)
    p.waiting('nlqr_01: td3-nn','waiting for RAM')
    stream.seek(0)
    stream.truncate()
    p.console.print(p.render())
    assert 'RAM wait' in stream.getvalue()
    assert p.rows['nlqr_00: td3-nn']['saved'] == 64
    p.interrupted = True
    stream.seek(0)
    stream.truncate()
    p.console.print(p.render())
    assert 'paused' in stream.getvalue()
