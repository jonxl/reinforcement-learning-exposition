"""DDPG with a linear actor and one quadratic critic (ddpg-lg): exact critics, gradients, schedule, seeds, wiring."""

import numpy as np
import pytest
import torch

from algos import ddpg, td3
from algos.families import DDPG, DDPGLG, get_algorithm
from utils import envs, rollouts
from utils.graphs import color, label

SMALL = dict(total_steps=120, batch_size=8, episode_length=50, n_checkpoints=2)


def _exact_critic(problem, K):
    """w of the exact reward action value of u = -Kx (td3-lg's construction), shape (p,)."""
    A, Bm, Q, R, g = problem.A, problem.B, problem.Q, problem.R, problem.gamma
    P = envs.gain_cost_matrix(A, Bm, Q, R, K, g)
    H = np.block([[Q + g * A.T @ P @ A, g * A.T @ P @ Bm], [g * Bm.T @ P @ A, R + g * Bm.T @ P @ Bm]])
    k, l = np.triu_indices(H.shape[0])
    return np.concatenate([-H[k, l], [0.0]])


def test_defaults_follow_the_paper():
    cfg = ddpg.LGConfig()
    assert (cfg.actor_lr, cfg.critic_lr, cfg.weight_decay, cfg.tau) == (1e-4, 1e-3, 1e-2, 1e-3)
    assert (cfg.batch_size, cfg.replay_capacity, cfg.init_limit) == (64, 10**6, 3e-3)
    assert (cfg.ou_theta, cfg.ou_sigma, cfg.warmup, cfg.update_every) == (.15, .2, 0, 1)


def test_actor_is_linear_unbounded_and_squashed_when_bounded():
    K = torch.tensor([[[0.5]]], dtype=torch.float64)
    x = torch.linspace(-20, 20, 9, dtype=torch.float64).reshape(1, -1, 1)
    torch.testing.assert_close(ddpg.lg_actions(K, x, None), -0.5 * x)
    u = ddpg.lg_actions(K, x, 2.0)
    assert (u.abs() < 2.0).all()
    torch.testing.assert_close(u, 2.0 * torch.tanh(-0.5 * x / 2.0))
    small = torch.tensor([[[1e-4]]], dtype=torch.float64)
    torch.testing.assert_close(ddpg.lg_actions(K, small, 2.0), -0.5 * small, rtol=1e-7, atol=0)  # gain K at 0


@pytest.mark.parametrize('make', [lambda: envs.scalar_lqr(0.99), lambda: envs.scalar_lqi(0.99).augmented])
def test_exact_critic_is_a_fixed_point_and_the_actor_gradient_vanishes_at_the_optimum(make):
    problem = make()
    n, m = problem.n_state, problem.n_control
    K = torch.tensor(np.broadcast_to(problem.K_star, (2, m, n)).copy())
    w = torch.tensor(np.broadcast_to(_exact_critic(problem, problem.K_star), (2, td3.n_features(n, m))).copy())
    rng = np.random.default_rng(3)
    x, u = rng.normal(size=(2, 30, n)), rng.normal(size=(2, 30, m))
    r = -problem.stage_cost(x.reshape(-1, n), u.reshape(-1, m)).reshape(2, 30)
    xn = problem.dynamics(x.reshape(-1, n), u.reshape(-1, m)).reshape(2, 30, n)
    x, u, r, xn = (torch.tensor(a) for a in (x, u, r, xn))
    y = r + problem.gamma * ddpg.lg_q(w, xn, ddpg.lg_actions(K, xn, None))  # DDPG target, one critic
    torch.testing.assert_close(y, ddpg.lg_q(w, x, u), rtol=1e-9, atol=1e-9)
    K.requires_grad_()
    (grad,) = torch.autograd.grad(ddpg.lg_q(w, x, ddpg.lg_actions(K, x, None)).mean(1).sum(), [K])
    assert grad.abs().max() < 1e-9


def test_exact_critic_of_a_worse_gain_moves_the_actor_towards_the_optimum():
    problem = envs.scalar_lqr(0.99)
    K = torch.tensor([[[0.2]]], dtype=torch.float64, requires_grad=True)
    w = torch.tensor(_exact_critic(problem, np.array([[0.2]])))[None]
    x = torch.linspace(-2, 2, 41, dtype=torch.float64).reshape(1, -1, 1)
    (grad,) = torch.autograd.grad(ddpg.lg_q(w, x, ddpg.lg_actions(K, x, None)).mean(), [K])
    assert grad.item() > 0  # K* = 0.615 > 0.2: ascending Q raises K


def test_rejects_nlqr():
    with pytest.raises(ValueError, match='ddpg-nn'):
        ddpg.train_lg(envs.make_problem('nlqr_energy'), np.array([1]), ddpg.LGConfig(**SMALL))
    with pytest.raises(ValueError):
        get_algorithm('ddpg-lg').validate_problem('nlqr_energy')
    get_algorithm('ddpg-lg').validate_problem('lqr_bounded')


def test_initialization_is_the_papers_final_layer_range():
    r = ddpg.train_lg(envs.scalar_lqr(), np.array([1, 2, 3]), ddpg.LGConfig(**{**SMALL, 'total_steps': 1, 'n_checkpoints': 1}))
    assert np.abs(r['gains'][:, 0]).max() <= 3e-3 and np.abs(r['critic'][:, 0]).max() <= 3e-3


@pytest.mark.parametrize('name', ['lqr', 'lqr_bounded'])
def test_short_training_run_and_schedule(name):
    problem = envs.make_problem(name)
    r = ddpg.train_lg(problem, np.array([1, 2]), ddpg.LGConfig(**SMALL))
    assert r['steps'].tolist() == [0, 60, 120]
    assert r['gaps'].shape == (2, 3) and np.isfinite(r['gaps']).all()
    assert r['critic'].shape == (2, 3, td3.n_features(1, 1)) and r['critic_value_x0'].shape == (2, 3, 1)
    assert r['critic_updates'] == r['actor_updates'] == SMALL['total_steps'] - SMALL['batch_size'] + 1
    assert not r['diverged'].any()


def test_unbounded_score_is_the_exact_gain_cost():
    problem = envs.scalar_lqr()
    r = ddpg.train_lg(problem, np.array([4]), ddpg.LGConfig(**SMALL))
    K = r['gains'][0, -1].reshape(1, 1)
    assert r['gaps'][0, -1] == pytest.approx(problem.gap(K), rel=1e-12)


def test_runs_are_independent_of_the_seed_batch():
    problem = envs.make_problem('lqr_bounded')
    cfg = ddpg.LGConfig(**SMALL)
    both = ddpg.train_lg(problem, np.array([3, 7]), cfg)
    alone = ddpg.train_lg(problem, np.array([7]), cfg)
    for key, value in both.items():
        if isinstance(value, np.ndarray) and value.ndim >= 2:
            np.testing.assert_allclose(value[1:], alone[key], rtol=1e-9, atol=1e-12, equal_nan=True, err_msg=key)


def test_weight_decay_skips_the_constant(monkeypatch):
    grads = []
    original = ddpg.TorchAdam

    class Spy(original):
        def step(self, g, mask):
            grads.append(g[0].clone())
            return super().step(g, mask)

    monkeypatch.setattr(ddpg, 'TorchAdam', Spy)
    monkeypatch.setattr(torch.autograd, 'grad', lambda loss, params: tuple(torch.zeros_like(p) for p in params))
    ddpg.train_lg(envs.scalar_lqr(), np.array([3]), ddpg.LGConfig(**{**SMALL, 'total_steps': 8, 'n_checkpoints': 1}))
    critic_grad = grads[0][0]  # the critic steps first
    assert (critic_grad[:-1] != 0).all() and critic_grad[-1] == 0


def test_short_run_moves_the_gain_towards_the_optimum():
    problem = envs.scalar_lqr()
    r = ddpg.train_lg(problem, np.array([1]), ddpg.LGConfig(total_steps=6000, n_checkpoints=1))
    assert 0.05 < r['gains'][0, -1, 0] and r['gaps'][0, -1] < r['gaps'][0, 0]


def test_registry_labels_and_runner(tmp_path):
    algo = rollouts.get_algo('ddpg-lg')
    assert isinstance(algo, DDPGLG) and isinstance(algo, DDPG)
    assert (algo.family, algo.variant, algo.backend) == ('ddpg', 'lg', 'algos.ddpg')
    assert label('ddpg-lg') == 'DDPG-LG' and color('ddpg-lg') != color('ddpg-nn')
    out = rollouts.run('ddpg-lg', 'lqr_bounded', n_seeds=2, workers=1, out_dir=tmp_path / 'run', overrides=SMALL)
    arrays, meta = rollouts.load(out)
    assert (meta['algo'], meta['algorithm_family'], meta['algorithm_variant']) == ('ddpg-lg', 'ddpg', 'lg')
    assert arrays['gaps'].shape == (2, 3)


def test_matched_lq_runs_ddpg_lg_next_to_the_other_structured_variants(tmp_path):
    from utils.benchmarks import run_matched
    root = tmp_path / 'matched'
    run_matched(root, algorithms=('ppo-lg', 'td3-lg', 'sac-lg', 'ddpg-lg'), seeds=1, steps=2000,
                checkpoints=1, workers=1, master_seed=0)
    for name in ('ppo-lg', 'td3-lg', 'sac-lg', 'ddpg-lg'):
        arrays, meta = rollouts.load(root / 'lqr_bounded' / name)
        assert arrays['steps'].tolist() == [0, 2000]
        assert meta['J_star'] == pytest.approx(envs.BoundedScalarLQR().J_star)
    assert (root / 'benchmark_report/index.html').exists()
