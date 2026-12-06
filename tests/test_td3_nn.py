"""TD3 with a neural actor and twin neural critics: architecture, bounded actor, seeds, schedule, wiring."""

from dataclasses import fields, replace

import numpy as np
import pytest
import torch

from utils import rollouts
from algos import ppo, td3
from algos.families import TD3, TD3NN
from utils import envs
from utils.graphs import label

SMALL = dict(total_steps=120, warmup=40, batch_size=8, episode_length=50, n_checkpoints=2)


def _relu_reference(layers, inputs, u=None):
    """Plain per-network forward pass: ReLU between layers; u re-concatenated before middle layers if given."""
    h = inputs
    n_layers = len(layers) // 2
    for k in range(n_layers):
        if u is not None and 0 < k < n_layers - 1:
            h = torch.cat([h, u], dim=-1)
        h = h @ layers[2 * k][0] + layers[2 * k + 1][0]
        if k < n_layers - 1:
            h = torch.relu(h)
    return h


def test_architecture_follows_the_paper():
    cfg = td3.NNConfig()
    assert tuple(cfg.hidden_sizes) == (400, 300)  # Fujimoto et al. 2018, Appendix C
    assert cfg.actor_out_gain == ppo.NNConfig().actor_out_gain  # the paper is silent; kept from ppo-nn


def test_shared_settings_match_td3_lg():
    lg = td3.LGConfig()
    shared = {f.name for f in fields(td3.NNConfig)} & {f.name for f in fields(td3.LGConfig)}
    assert {'batch_size', 'lr', 'tau', 'warmup', 'policy_delay', 'update_every', 'policy_noise'} <= shared
    for name in shared:
        assert getattr(td3.NNConfig(), name) == getattr(lg, name), name


def test_network_shapes_are_the_papers():
    rngs = [np.random.default_rng(s) for s in (1, 2, 3)]
    cfg = td3.NNConfig()
    actor = td3.init_actor(rngs, 2, 1, cfg.hidden_sizes, cfg.actor_out_gain, 'cpu')
    critics = td3.init_critics(rngs, 2, 1, cfg.hidden_sizes, cfg.critic_out_gain, 'cpu')
    # actor (n, 400) -> (400, 300) -> (300, m); critic (n + m, 400) -> (400 + m, 300) -> (300, 1)
    assert [tuple(p.shape) for p in actor] == [(3, 2, 400), (3, 400), (3, 400, 300), (3, 300), (3, 300, 1), (3, 1)]
    assert [tuple(p.shape) for p in critics] == [(6, 3, 400), (6, 400), (6, 401, 300), (6, 300), (6, 300, 1), (6, 1)]
    x, u = torch.zeros(3, 5, 2, dtype=td3.DTYPE), torch.zeros(3, 5, 1, dtype=td3.DTYPE)
    assert td3.actor_forward(actor, x, 2.0).shape == (3, 5, 1)
    assert td3.critic_forward(critics, x, u).shape == (3, 2, 5)


def test_forward_passes_match_a_plain_relu_reference():
    rngs = [np.random.default_rng(s) for s in (4, 5)]
    actor = td3.init_actor(rngs, 2, 1, (8, 6), 1.0, 'cpu')
    critics = td3.init_critics(rngs, 2, 1, (8, 6), 1.0, 'cpu')
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2, 7, 2, generator=g, dtype=td3.DTYPE)
    u = torch.randn(2, 7, 1, generator=g, dtype=td3.DTYPE)
    q = td3.critic_forward(critics, x, u)
    for j in range(2):
        net = [p[j:j + 1] for p in actor]
        torch.testing.assert_close(td3.actor_raw(actor, x)[j], _relu_reference(net, x[j]))
        for i in range(2):
            net = [p[2 * j + i:2 * j + i + 1] for p in critics]
            torch.testing.assert_close(q[j, i], _relu_reference(net, torch.cat([x[j], u[j]], -1), u[j])[:, 0])
    assert not torch.allclose(q[:, 0], q[:, 1])  # twin critics are distinct networks
    # a seed's networks come from its own generator only
    g5 = np.random.default_rng(5)  # the same order as train: actor first, then critics, one generator
    alone_actor = td3.init_actor([g5], 2, 1, (8, 6), 1.0, 'cpu')
    alone_critics = td3.init_critics([g5], 2, 1, (8, 6), 1.0, 'cpu')
    for p, a in zip(actor, alone_actor):
        torch.testing.assert_close(p[1:], a)
    for p, a in zip(critics, alone_critics):
        torch.testing.assert_close(p[2:], a)


def test_critic_depends_on_the_action_at_the_second_layer():
    critics = td3.init_critics([np.random.default_rng(0)], 1, 1, (8, 6), 1.0, 'cpu')
    with torch.no_grad():
        critics[0][:, 1:, :] = 0.0  # remove u from the first layer: u now enters only at the second
    x = torch.ones(1, 3, 1, dtype=td3.DTYPE)
    u = torch.tensor([[[-1.0], [0.0], [1.0]]], dtype=td3.DTYPE)
    q = td3.critic_forward(critics, x, u)
    assert len(set(q[0, 0].tolist())) == 3


def test_bounded_actor_stays_inside_and_keeps_its_gradient():
    actor = td3.init_actor([np.random.default_rng(0)], 1, 1, (8,), 1.0, 'cpu')
    with torch.no_grad():
        actor[-1].fill_(5.0)  # output bias past the bound b = 2 at every state below
    x = torch.linspace(-1, 1, 21, dtype=td3.DTYPE).reshape(1, -1, 1)
    raw = td3.actor_raw(actor, x)
    assert (raw > 2.0).all()  # clip(raw, -2, 2) would give zero gradient at every one of these states
    u = td3.actor_forward(actor, x, 2.0)
    assert (u.abs() < 2.0).all()
    torch.testing.assert_close(u, 2.0 * torch.tanh(raw))
    grads = torch.autograd.grad(u.sum(), actor)
    assert all(torch.isfinite(g).all() for g in grads) and sum(g.abs().sum() for g in grads) > 0
    torch.testing.assert_close(td3.actor_forward(actor, x, None), raw)  # no bound: no squashing


def test_runs_are_independent_of_the_seed_batch():
    problem = envs.make_problem('lqr_bounded')
    cfg = td3.NNConfig(hidden_sizes=(8, 8), **SMALL)
    both = td3.train_nn(problem, np.array([3, 7]), cfg)
    alone = td3.train_nn(problem, np.array([7]), cfg)
    for key, value in both.items():
        if isinstance(value, np.ndarray) and value.ndim >= 2:
            np.testing.assert_allclose(value[1:], alone[key], rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=key)


@pytest.mark.parametrize('name', ['lqr_bounded', 'lqr', 'nlqr_energy'])
def test_short_training_run(name):
    problem = envs.make_problem(name)
    cfg = td3.NNConfig(hidden_sizes=(8, 8), **SMALL)
    r = td3.train_nn(problem, np.array([1, 2]), cfg)
    assert r['steps'].tolist() == [0, 60, 120]
    assert r['gaps'].shape == (2, 3) and np.isfinite(r['gaps']).all()
    assert r['critic_value_x0'].shape == (2, 3, 2)
    assert r['critic_updates'] == SMALL['total_steps'] - SMALL['warmup']
    assert r['actor_updates'] == r['critic_updates'] // cfg.policy_delay
    assert not r['diverged'].any()
    assert r['action_bound'] == getattr(problem, 'action_bound', None)


def test_target_networks_follow_polyak_averaging(monkeypatch):
    """Each update's target critics are tau * online + (1 - tau) * previous target, set after the critic step."""
    seen = []
    original = td3.critic_forward
    original_first = td3.first_critic_forward

    def spy(critics, x, u):
        seen.append([p.detach().clone() for p in critics])
        return original(critics, x, u)

    monkeypatch.setattr(td3, 'critic_forward', spy)
    def spy_first(critics,x,u):
        seen.append([p.detach().clone() for p in critics])
        return original_first(critics,x,u)
    monkeypatch.setattr(td3,'first_critic_forward',spy_first)
    tau = 0.3
    cfg = td3.NNConfig(hidden_sizes=(4, 4), tau=tau, policy_delay=1, **{**SMALL, 'total_steps': 45, 'n_checkpoints': 1})
    td3.train_nn(envs.make_problem('lqr_bounded'), np.array([3]), cfg)
    # calls: score(0); per update target (y), online (critic loss), online after its step (actor loss); score(45)
    updates = [seen[i:i + 3] for i in range(1, len(seen) - 1, 3)]
    assert len(updates) == 5
    for target, before, after in updates:
        assert any(not torch.equal(a, b) for a, b in zip(before, after))  # the critic step moved the critics
    for (target, _, after), (next_target, next_online, _) in zip(updates, updates[1:]):
        for t, a, nt, no in zip(target, after, next_target, next_online):
            torch.testing.assert_close(nt, tau * a + (1 - tau) * t)
            torch.testing.assert_close(no, a)  # the actor step does not touch the critics


def test_registry_devices_and_labels():
    algo = rollouts.get_algo('td3-nn')
    assert isinstance(algo, TD3NN) and isinstance(algo, TD3)
    assert (algo.family, algo.variant, algo.backend) == ('td3', 'nn', 'algos.td3')
    assert 'cuda' in algo.devices
    assert label('td3-nn') == 'TD3-NN'


def test_run_saves_metadata(tmp_path):
    out = rollouts.run('td3-nn', 'lqr_bounded', n_seeds=2, workers=1, out_dir=tmp_path / 'run',
                       overrides=dict(hidden_sizes=(8, 8), **SMALL))
    arrays, meta = rollouts.load(out)
    assert (meta['algo'], meta['algorithm_family'], meta['algorithm_variant']) == ('td3-nn', 'td3', 'nn')
    assert arrays['gaps'].shape == (2, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA hardware')
def test_cuda_matches_cpu():
    problem = envs.make_problem('lqr_bounded')
    cfg = td3.NNConfig(hidden_sizes=(8, 8), **SMALL)
    cpu = td3.train_nn(problem, np.array([3, 7]), cfg)
    gpu = td3.train_nn(problem, np.array([3, 7]), replace(cfg, device='cuda:0'))
    np.testing.assert_allclose(cpu['gaps'], gpu['gaps'], rtol=1e-7, atol=1e-8)
