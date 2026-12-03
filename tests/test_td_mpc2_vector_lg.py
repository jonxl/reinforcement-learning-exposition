from dataclasses import asdict, replace

import numpy as np
import pytest
import torch

from algos import td_mpc2 as td
from utils import envs


def config(**kwargs):
    return td.LGConfig(total_steps=8, n_checkpoints=2, horizon=2, candidates=4,
        elites=2, prior_candidates=1, iterations=1, batch=2, warmup=4,
        update_every=2, episode_length=6, replay_capacity=6, eval_horizon=40,
        eval_streams=1, **kwargs)


def test_scalar_structured_losses_match_original_analytic_gradients():
    rng = np.random.default_rng(19)
    cfg = config()
    learner = td.VectorLQLearner(envs.BoundedScalarLQR(), [3, 7], cfg)
    p = rng.normal(0, .2, (2, 16))
    x = rng.normal(size=(2, 3, 3))
    u = rng.normal(size=(2, 3, 2))
    cost, targets = rng.normal(size=(2, 2, 3, 2))
    expected, gradient, states = td.model_loss_grad(p, x, u, cost, targets, cfg)
    tensor = torch.tensor(p, requires_grad=True)
    actual, z = learner.model_loss(tensor, torch.tensor(x[..., None]), torch.tensor(u[..., None]),
                                   torch.tensor(cost), torch.tensor(targets))
    np.testing.assert_allclose(actual.detach(), expected, rtol=1e-13)
    np.testing.assert_allclose(torch.autograd.grad(actual.sum(), tensor)[0], gradient, atol=1e-13)
    np.testing.assert_allclose(z.detach()[..., 0], states, atol=1e-13)
    eps = rng.normal(size=states.shape)
    learner.scale = np.array([1., 3.])
    expected, gradient = td.actor_loss_grad(p, states, eps, learner.scale, cfg)
    actual = learner.actor_loss(tensor, z.detach(), torch.tensor(eps[..., None]))
    np.testing.assert_allclose(actual.detach(), expected, atol=1e-13)
    np.testing.assert_allclose(torch.autograd.grad(actual.sum(), tensor)[0][:, 14:], gradient[:, 14:], atol=1e-13)


@pytest.mark.parametrize('bounded', [False, True])
def test_vector_multistep_and_actor_gradients(bounded):
    class Problem:
        n_state, n_control, gamma = 2, 2, .7
    problem = Problem()
    if bounded:
        problem.action_bound = .3
    learner = td.VectorLQLearner(problem, [3], config())
    rng = np.random.default_rng(10)
    p = torch.tensor(rng.normal(0, .2, learner.p.shape), requires_grad=True)
    x = torch.tensor(rng.normal(size=(1, 2, 3, 2)))
    u = torch.tensor(rng.normal(size=(1, 2, 2, 2)))
    c = torch.tensor(rng.normal(size=(1, 2, 2)))
    targets = c*.2
    assert torch.autograd.gradcheck(lambda value: learner.model_loss(value,x,u,c,targets)[0], (p,))
    eps = torch.tensor(rng.normal(size=x.shape))
    assert torch.autograd.gradcheck(lambda value: learner.actor_loss(value,x,eps), (p,))


def test_scalar_planner_matches_original_numpy_planner():
    cfg = config()
    original = td.LQLearner([3, 7], cfg)
    learner = td.VectorLQLearner(envs.BoundedScalarLQR(), [3, 7], cfg)
    np.testing.assert_array_equal(learner.p, original.p)
    for _ in range(3):
        expected = original.plan(np.ones(2), training=True)
        actual = learner.plan(np.ones((2, 1)), training=True)
        np.testing.assert_allclose(actual[:, 0], expected, atol=1e-14)


def test_nlqr_training_updates_and_seed_isolation():
    problem = envs.make_problem('nlqr_energy', gamma=.5)
    together = td.train_lg(problem, [3,7], config())
    alone = td.train_lg(problem, [7], config())
    np.testing.assert_array_equal(together['steps'], [0,4,8])
    assert (together['updates'][:, -1] > 0).all()
    assert not np.array_equal(together['parameters'][:, 0], together['parameters'][:, -1])
    assert together['evaluation_protocol']['n_state'] == 2
    assert together['evaluation_protocol']['gamma'] == .5
    for key in ('parameters','gaps','training_stage_reward','updates'):
        np.testing.assert_allclose(together[key][1:],alone[key],atol=1e-12)
    np.testing.assert_array_equal(together['training_reward_count'], [[0,4,4],[0,4,4]])


def test_multiple_actions_use_supplied_environment():
    class Problem:
        n_state = n_control = 2
        gamma = .5
        x0 = np.array([1., -.5])
        J_star = 0.
        action_bound = .25
        def __init__(self):
            self.actions = []
        def dynamics(self,x,u):
            assert u.shape == x.shape
            assert np.abs(u).max() <= self.action_bound
            self.actions.append(u.copy())
            return .5*x+u
        def stage_cost(self,x,u):
            return (x*x+u*u).sum(-1)
    problem = Problem()
    result = td.train_lg(problem,[3],config())
    assert problem.actions
    assert result['updates'][0,-1] > 0
    assert np.isfinite(result['parameters']).all()


@pytest.mark.parametrize('nonfinite', [False, True])
def test_failed_seed_freezes_parameters_and_optimizer_without_affecting_peer(nonfinite):
    learner = td.VectorLQLearner(envs.make_problem('nlqr_energy',gamma=.5),[3,7],config())
    alone = td.VectorLQLearner(envs.make_problem('nlqr_energy',gamma=.5),[7],config())
    learner.alive[0] = nonfinite
    before = learner.p[0].copy()
    x = torch.ones((2,2,3,2), dtype=torch.float64)
    u = torch.zeros((2,2,2,1), dtype=torch.float64)
    c = torch.ones((2,2,2), dtype=torch.float64)
    if nonfinite:
        x[0] = float('nan')
    learner.update(x,u,c)
    alone.update(x[1:],u[1:],c[1:])
    np.testing.assert_array_equal(learner.p[0],before)
    assert not learner.alive[0]
    np.testing.assert_allclose(learner.p[1:],alone.p,atol=1e-14)
    for opt in learner.optimizers:
        assert not opt.m['p'][0].any()
        assert not opt.v['p'][0].any()


def test_vector_lg_saved_run_contract(tmp_path):
    from utils import rollouts
    root = rollouts.run('td-mpc2-lg','nlqr_energy',n_seeds=2,workers=1,gamma=.5,
                        overrides=asdict(config()),out_dir=tmp_path/'run',device='cpu')
    arrays, meta = rollouts.load(root)
    assert arrays['parameters'].shape[:2] == (2,3)
    assert meta['algorithm_variant'] == 'lg'
    assert meta['evaluation_protocol']['n_state'] == 2
    assert rollouts.to_curves(arrays,meta).gaps.shape == (2,3)


def test_general_runner_handles_bounded_scalar_with_shared_evaluator():
    cfg = replace(config(),total_steps=2,warmup=4,eval_horizon=5000,
                  n_checkpoints=1,candidates=2,elites=1)
    result = td.train_lg(envs.BoundedScalarLQR(),[7],cfg)
    assert result['parameters'].shape == (1,2,16)
    assert np.isfinite(result['gaps']).all()
    assert result['evaluation_protocol']['action_bound'] == 2.
