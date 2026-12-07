"""Behavioral regressions for paper-v2 neural collection and action semantics."""
import numpy as np
import torch
from algos import ppo, td3, td_mpc2 as td
from utils import envs


def test_ppo_rollout_boundary_preserves_state_and_episode_limit_resets(monkeypatch):
    transitions = []
    original = envs.Env.step
    def step(self, action):
        before = self.x.copy()
        result = original(self, action)
        transitions.append((before, result[0].copy()))
        return result
    monkeypatch.setattr(envs.Env, 'step', step)
    problem = envs.make_problem('lqr', gamma=.5)
    cfg = ppo.NNConfig(hidden_size=4, horizon=4, episode_length=6, minibatch_size=2,
                       epochs=1, total_steps=12, n_checkpoints=1, eval_horizon=16)
    ppo.train_nn(problem, [3], cfg)
    assert len(transitions) == 12
    np.testing.assert_array_equal(transitions[4][0], transitions[3][1])
    np.testing.assert_array_equal(transitions[8][0], transitions[7][1])
    np.testing.assert_array_equal(transitions[6][0], np.asarray(problem.x0).reshape(1, -1))


def test_gae_bootstraps_time_limit_without_leaking_next_episode():
    # Episode ends after transition 1. Its final V is 10, not the reset-state V=100.
    rewards = np.array([1., 2., 1000.])[:, None]
    values = np.array([3., 4., 100., 200.])[:, None]
    next_values = np.array([4., 10., 200.])[:, None]
    adv, ret = ppo.gae(rewards, values, .9, 1., np.array([1., 0., 1.])[:, None], next_values)
    np.testing.assert_allclose(ret[:, 0], [1+.9*(2+.9*10), 2+.9*10, 1000+.9*200])
    np.testing.assert_allclose(adv, ret-values[:-1])


def test_td3_target_noise_is_not_multiplied_by_action_bound(monkeypatch):
    target_actions, noise = [], []
    actor = td3.actor_forward
    critic = td3.critic_forward
    def actor_spy(params, x, bound):
        out = actor(params, x, bound)
        if not torch.is_grad_enabled() and x.shape[1] == 32:
            target_actions.append(out.detach().clone())
        return out
    def critic_spy(params, x, u):
        if not torch.is_grad_enabled() and x.shape[1] == 32:
            noise.append((u-target_actions[-1]).detach().numpy())
        return critic(params, x, u)
    monkeypatch.setattr(td3, 'actor_forward', actor_spy)
    monkeypatch.setattr(td3, 'critic_forward', critic_spy)
    cfg = td3.NNConfig(hidden_sizes=(4,4), action_scale=10., warmup=0, batch_size=32,
                       total_steps=4, n_checkpoints=1, eval_horizon=8)
    td3.train_nn(envs.make_problem('lqr', gamma=.5), [3], cfg)
    actual = np.concatenate(noise, axis=1)
    assert len(noise) == 4
    assert np.abs(actual).max() <= .5000000001
    assert .1 < actual.std() < .3


def test_tdmpc_unbounded_task_still_has_squashed_prior_and_bounded_planner():
    cfg = td.NNConfig(hidden_size=8, encoder_dim=8, latent_dim=8, simnorm_dim=4,
        candidates=4, elites=2, prior_candidates=1, iterations=1, batch_size=2, warmup=4)
    learner = td.NNLearner(2, 1, .5, 3, cfg)
    assert learner.bound == 1.
    z = torch.zeros((1, 2, 8), dtype=learner.dtype)
    actions, logp = learner.prior(z, eps=torch.full((1,2,1), 1000., dtype=learner.dtype))
    assert actions.abs().max() <= 1 and torch.isfinite(logp).all()
    for _ in range(3):
        assert np.abs(learner.plan([1., -1.], training=True)).max() <= 1
