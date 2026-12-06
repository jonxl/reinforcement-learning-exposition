"""Behavioral contracts for reusable seed-axis execution components."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from algos import ppo, td_mpc2
from algos.families import get_algorithm
from algos.td_mpc2 import Replay
from utils import networks, envs, rollouts
from utils.optim import TorchAdam
from utils.rollouts import merge_batches


def td_config(device='cpu'):
    return td_mpc2.NNConfig(device=device, hidden_size=8, latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False, num_critics=2, num_bins=21,
        total_steps=8, horizon=2, warmup=4, update_every=2, episode_length=8, batch_size=2,
        candidates=4, elites=2, prior_candidates=1, iterations=1,
        n_checkpoints=1, eval_horizon=64, eval_streams=1)


@pytest.mark.parametrize('name', ['ppo-nn', 'ppo-lg', 'td-mpc2-nn'])
def test_permutation_and_partition_preserve_seed_results(name):
    backend = get_algorithm(name)
    if name == 'td-mpc2-nn':
        cfg = td_config()
    else:
        extra = dict(hidden_size=8, minibatch_size=4) if name == 'ppo-nn' else dict(n_minibatches=4)
        cfg = backend.Config(total_steps=32, horizon=8, n_envs=2, epochs=2,
                             n_checkpoints=2, eval_horizon=64, **extra)
    problem = envs.make_problem('lqr', gamma=.5)
    together = backend.train(problem, [3, 7, 11], cfg)
    permuted = backend.train(problem, [11, 3, 7], cfg)
    parts = [backend.train(problem, seeds, cfg) for seeds in ([3], [7, 11])]
    merged = merge_batches(parts, [1, 2])
    for key, value in together.items():
        if isinstance(value, np.ndarray) and key != 'steps':
            np.testing.assert_allclose(value, permuted[key][[1, 2, 0]], rtol=1e-10, atol=1e-12)
            np.testing.assert_allclose(value, merged[key], rtol=1e-10, atol=1e-12)


def test_masked_adam_resumes_without_changing_other_seeds():
    params = [torch.ones(2, 3, dtype=torch.float64, requires_grad=True)]
    opt = TorchAdam(params, .01)
    single = [torch.ones(1, 3, dtype=torch.float64, requires_grad=True)]
    reference = TorchAdam(single, .01)
    for mask in ([True, True], [True, False], [True, False], [True, True]):
        opt.step([torch.full((2, 3), .3, dtype=torch.float64)], torch.tensor(mask))
        if mask[1]:
            reference.step([torch.full((1, 3), .3, dtype=torch.float64)], torch.tensor([True]))
        torch.testing.assert_close(params[0][1], single[0][0], rtol=0, atol=0)


def test_td_failed_seed_does_not_change_healthy_seed():
    cfg = td_config()
    batched = td_mpc2.NNLearner(2, 1, .5, [3, 7], cfg)
    alone = td_mpc2.NNLearner(2, 1, .5, [7], cfg)
    rng = np.random.default_rng(4)
    x = torch.tensor(rng.normal(size=(2, 2, 3, 2)), dtype=torch.float64)
    u = torch.tensor(rng.normal(size=(2, 2, 2, 1)), dtype=torch.float64)
    cost = torch.ones(2, 2, 2, dtype=torch.float64)
    x[0] = float('nan')
    batched.update(x, u, cost)
    alone.update(x[1:], u[1:], cost[1:])
    assert batched.alive.tolist() == [False, True]
    for a, b in zip(batched.model.parameters(), alone.model.parameters()):
        torch.testing.assert_close(a[1], b[0], rtol=1e-12, atol=1e-12)


def test_result_merge_rejects_incompatible_checkpoints():
    a = dict(steps=np.array([0, 4]), gaps=np.zeros((1, 2)), config={})
    with pytest.raises(ValueError, match='checkpoint steps'):
        merge_batches([a, dict(a, steps=np.array([0, 8]))], [1, 1])
    with pytest.raises(ValueError, match='leading seed axis'):
        merge_batches([a], [2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA')
def test_td_cuda_batches_use_seed_axis_and_match_single_seed():
    cfg = td_config('cuda:0')
    problem = envs.make_problem('lqr', gamma=.5)
    together = td_mpc2.train_nn(problem, [3, 7], cfg)
    for i, seed in enumerate([3, 7]):
        alone = td_mpc2.train_nn(problem, [seed], cfg)
        np.testing.assert_allclose(together['model_parameters'][i], alone['model_parameters'][0], rtol=1e-7, atol=1e-8)
    model = td_mpc2.NNLearner(2, 1, .5, [3, 7], cfg).model
    assert all(p.shape[0] == 2 and p.is_cuda for p in model.parameters())


def test_replay_does_not_cross_reused_episode_labels():
    replay = Replay(10, 1, 1)
    # Matching endpoints alone do not establish a contiguous episode.
    for step, episode in enumerate([0, 1, 0]):
        replay.add([step], [0], step, [step+1], episode)
    with pytest.raises(ValueError, match='within-episode'):
        replay.sample(np.random.default_rng(1), 1, 3)


def test_completed_batches_are_saved_before_a_later_failure(tmp_path, monkeypatch):
    original = rollouts._run_chunk
    calls = 0
    def fail_second(*args):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError('simulated interruption')
        return original(*args)
    monkeypatch.setattr(rollouts, '_run_chunk', fail_second)
    with pytest.raises(RuntimeError, match='simulated interruption'):
        rollouts.run('ppo-lg', n_seeds=2, workers=1, seed_batch_size=1, out_dir=tmp_path,
                     overrides=dict(total_steps=16, horizon=8, n_envs=2, epochs=1, n_checkpoints=1))
    with np.load(tmp_path/'batches'/'00000'/'arrays.npz') as saved:
        assert saved['gaps'].shape[0] == 1
        assert len(saved['seeds']) == 1
    assert not (tmp_path/'arrays.npz').exists()


def test_merge_allows_gpu_placement_but_not_different_learning_configs():
    a = dict(steps=np.array([0, 4]), gaps=np.zeros((1, 2)), config=dict(device='cuda:0', lr=.01))
    b = dict(a, config=dict(device='cuda:1', lr=.01))
    assert merge_batches([a, b], [1, 1])['gaps'].shape == (2, 2)
    with pytest.raises(ValueError, match='shared metadata'):
        merge_batches([a, dict(b, config=dict(device='cuda:1', lr=.02))], [1, 1])
