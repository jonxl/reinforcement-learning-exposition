"""DDPG (Lillicrap et al. 2015) with a neural actor and critic: paper settings, networks, BN, OU, schedule, wiring."""

from dataclasses import replace

import numpy as np
import pytest
import torch

from algos import ddpg
from algos.families import DDPG, DDPGNN, canonical_name
from utils import envs, rollouts
from utils.graphs import color, label

SMALL = dict(total_steps=120, batch_size=8, episode_length=50, n_checkpoints=2)


def test_defaults_follow_the_paper():
    cfg = ddpg.NNConfig()
    assert tuple(cfg.hidden_sizes) == (400, 300)  # Section 7: 2 hidden layers, 400 and 300 units
    assert (cfg.actor_lr, cfg.critic_lr, cfg.weight_decay, cfg.tau) == (1e-4, 1e-3, 1e-2, 1e-3)
    assert (cfg.batch_size, cfg.replay_capacity, cfg.final_init) == (64, 10**6, 3e-3)
    assert (cfg.ou_theta, cfg.ou_sigma) == (.15, .2)
    assert cfg.batch_norm and cfg.warmup == 0 and cfg.update_every == 1


def test_network_shapes_and_batch_norm_placement():
    rngs = [np.random.default_rng(s) for s in (1, 2, 3)]
    actor, a_stats = ddpg.init_actor(rngs, 2, 1, (400, 300), 3e-3, True)
    critic, c_stats = ddpg.init_critic(rngs, 2, 1, (400, 300), 3e-3, True)
    shape = lambda d: {k: tuple(v.shape) for k, v in d.items()}
    # actor: BN(state), Linear(2,400), BN, Linear(400,300), BN, Linear(300,1)
    assert shape(actor) == {'W0': (3, 2, 400), 'b0': (3, 400), 'W1': (3, 400, 300), 'b1': (3, 300),
                            'W2': (3, 300, 1), 'b2': (3, 1), 'g0': (3, 2), 's0': (3, 2),
                            'g1': (3, 400), 's1': (3, 400), 'g2': (3, 300), 's2': (3, 300)}
    # critic: BN(state), Linear(2,400), BN, then the action joins: Linear(401,300), Linear(300,1); no BN after
    assert shape(critic) == {'W0': (3, 2, 400), 'b0': (3, 400), 'W1': (3, 401, 300), 'b1': (3, 300),
                             'W2': (3, 300, 1), 'b2': (3, 1), 'g0': (3, 2), 's0': (3, 2), 'g1': (3, 400), 's1': (3, 400)}
    assert set(a_stats) == {'mean0', 'var0', 'mean1', 'var1', 'mean2', 'var2'}
    assert set(c_stats) == {'mean0', 'var0', 'mean1', 'var1'}
    plain, _ = ddpg.init_actor(rngs, 2, 1, (400, 300), 3e-3, False)
    assert not any(k.startswith('g') for k in plain)


def test_initialization_ranges():
    rngs = [np.random.default_rng(0)]
    actor, _ = ddpg.init_actor(rngs, 3, 2, (400, 300), 3e-3, True)
    critic, _ = ddpg.init_critic(rngs, 3, 2, (400, 300), 3e-3, True)
    for net, fan_ins in ((actor, (3, 400)), (critic, (3, 402))):
        for layer, f in enumerate(fan_ins):  # U[-1/sqrt(f), 1/sqrt(f)], f the fan-in
            for k in (f'W{layer}', f'b{layer}'):
                v = net[k].detach().abs()
                assert v.max() <= 1 / np.sqrt(f) and v.max() > .9 / np.sqrt(f)
        for k in ('W2', 'b2'):  # final layer U[-3e-3, 3e-3]
            assert net[k].detach().abs().max() <= 3e-3
    assert (actor['g0'] == 1).all() and (actor['s0'] == 0).all()


def _torch_reference(params, n, m, hidden, critic, x, u=None, training=True, stats=None):
    """The same network from torch.nn layers, for one seed (index 0)."""
    sizes = ddpg._critic_shapes(n, m, hidden) if critic else ddpg._actor_shapes(n, m, hidden)
    bns = ddpg.critic_bn_sizes(n, hidden) if critic else ddpg.actor_bn_sizes(n, hidden)
    lin = [torch.nn.Linear(a, b).double() for a, b in sizes]
    bn = [torch.nn.BatchNorm1d(d).double() for d in bns]
    with torch.no_grad():
        for i, layer in enumerate(lin):
            layer.weight.copy_(params[f'W{i}'][0].T)
            layer.bias.copy_(params[f'b{i}'][0])
        for k, b in enumerate(bn):
            b.weight.copy_(params[f'g{k}'][0])
            b.bias.copy_(params[f's{k}'][0])
            if stats is not None:
                b.running_mean.copy_(stats[f'mean{k}'][0])
                b.running_var.copy_(stats[f'var{k}'][0])
    for module in lin + bn:
        module.train(training)
    h = bn[0](x)
    for i, layer in enumerate(lin):
        if critic and i == 1:
            h = torch.cat([h, u], -1)
        h = layer(h)
        if i < len(lin) - 1:
            if not critic or i == 0:
                h = bn[i + 1](h)
            h = torch.relu(h)
    return h, bn


@pytest.mark.parametrize('training', [True, False])
def test_forward_passes_match_torch_nn(training):
    rng = np.random.default_rng(1)
    n, m, hidden = 3, 2, (7, 5)
    actor, a_stats = ddpg.init_actor([rng], n, m, hidden, .5, True)
    critic, c_stats = ddpg.init_critic([rng], n, m, hidden, .5, True)
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():  # non-trivial BN parameters and running statistics
        for net in (actor, critic):
            for k, p in net.items():
                if k[0] in 'gs':
                    p.copy_(torch.rand(p.shape, generator=g, dtype=p.dtype) + .5)
        for stats in (a_stats, c_stats):
            for k, s in stats.items():
                s.copy_(torch.rand(s.shape, generator=g, dtype=s.dtype) + (.5 if k.startswith('var') else -.5))
    x = torch.randn(1, 9, n, generator=g, dtype=torch.float64) * 3 + 1
    u = torch.randn(1, 9, m, generator=g, dtype=torch.float64)
    ref, bn = _torch_reference(actor, n, m, hidden, False, x[0], training=training, stats=a_stats)
    stats_before = {k: v.clone() for k, v in a_stats.items()}
    out = ddpg.actor_forward(actor, a_stats, x, 2.0, training=training, update=training)
    torch.testing.assert_close(out[0], 2.0 * torch.tanh(ref))
    if training:  # running averages follow BatchNorm1d's (momentum 0.1, unbiased variance)
        for k, b in enumerate(bn):
            torch.testing.assert_close(a_stats[f'mean{k}'][0], b.running_mean)
            torch.testing.assert_close(a_stats[f'var{k}'][0], b.running_var)
            assert not torch.equal(a_stats[f'mean{k}'], stats_before[f'mean{k}'])
    ref, _ = _torch_reference(critic, n, m, hidden, True, x[0], u[0], training=training, stats=c_stats)
    torch.testing.assert_close(ddpg.critic_forward(critic, c_stats, x, u, training=training)[0], ref[:, 0])


def test_evaluation_mode_does_not_change_running_statistics():
    actor, stats = ddpg.init_actor([np.random.default_rng(0)], 2, 1, (4, 4), 3e-3, True)
    before = {k: v.clone() for k, v in stats.items()}
    x = torch.randn(1, 5, 2, dtype=torch.float64)
    ddpg.actor_forward(actor, stats, x, 1.0, training=False)
    ddpg.actor_forward(actor, stats, x, 1.0, training=True, update=False)
    assert all(torch.equal(stats[k], before[k]) for k in stats)


def test_batch_statistics_stay_within_a_seed():
    rngs = [np.random.default_rng(s) for s in (1, 2)]
    actor, stats = ddpg.init_actor(rngs, 2, 1, (6, 4), .5, True)
    x = torch.randn(2, 8, 2, dtype=torch.float64)
    both = ddpg.actor_forward(actor, stats, x, 1.0, training=True)
    changed = x.clone()
    changed[0] *= 100  # seed 0's minibatch only
    torch.testing.assert_close(ddpg.actor_forward(actor, stats, changed, 1.0, training=True)[1], both[1])


def test_critic_depends_on_the_action_only_from_the_second_layer():
    critic, stats = ddpg.init_critic([np.random.default_rng(0)], 1, 1, (8, 6), .5, True)
    x = torch.ones(1, 3, 1, dtype=torch.float64)
    u = torch.tensor([[[-1.0], [0.0], [1.0]]], dtype=torch.float64)
    q = ddpg.critic_forward(critic, stats, x, u, training=False)
    assert len(set(q[0].tolist())) == 3
    with torch.no_grad():
        critic['W1'][:, 8:, :] = 0.0  # cut the action's only way in
    q = ddpg.critic_forward(critic, stats, x, u, training=False)
    assert len(set(q[0].tolist())) == 1


def test_ornstein_uhlenbeck_process():
    noise = ddpg.ou_step(np.array([[1.0]]), np.zeros((1, 1)), .15, .2)
    assert noise.item() == pytest.approx(.85)  # mean reversion towards 0
    rng = np.random.default_rng(0)
    N, path = np.zeros((1, 1)), []
    for _ in range(200_000):
        N = ddpg.ou_step(N, rng.standard_normal((1, 1)), .15, .2)
        path.append(N.item())
    path = np.array(path[1000:])
    # stationary AR(1): variance sigma^2 / (1 - (1-theta)^2), lag-one correlation 1 - theta
    assert path.var() == pytest.approx(.04 / (1 - .85**2), rel=.05)
    assert np.corrcoef(path[:-1], path[1:])[0, 1] == pytest.approx(.85, abs=.01)


def test_exploration_noise_restarts_each_episode(monkeypatch):
    seen = []
    original = ddpg.ou_step

    def spy(noise, eps, theta, sigma):
        seen.append(noise.copy())
        return original(noise, eps, theta, sigma)

    monkeypatch.setattr(ddpg, 'ou_step', spy)
    cfg = ddpg.NNConfig(hidden_sizes=(4, 4), **{**SMALL, 'total_steps': 30, 'episode_length': 10, 'n_checkpoints': 1})
    ddpg.train_nn(envs.make_problem('lqr_bounded'), np.array([3]), cfg)
    starts = [seen[t] for t in (0, 10, 20)]
    assert all((s == 0).all() for s in starts)
    assert all((seen[t] != 0).all() for t in (1, 11, 21))


def test_ring_replay_discards_the_oldest():
    replay = ddpg.RingReplay(1, 1, 1, 3)
    for i in range(5):
        replay.add(np.array([[i]]), np.array([[i]]), np.array([float(i)]), np.array([[i + 1]]))
    assert replay.size == 3
    assert sorted(replay.r[0].tolist()) == [2.0, 3.0, 4.0]
    x, u, r, xn = replay.sample(np.array([[0.0, .5, .99]]))
    np.testing.assert_array_equal(xn[..., 0], x[..., 0] + 1)


def test_runs_are_independent_of_the_seed_batch():
    problem = envs.make_problem('lqr_bounded')
    cfg = ddpg.NNConfig(hidden_sizes=(8, 8), **SMALL)
    both = ddpg.train_nn(problem, np.array([3, 7]), cfg)
    alone = ddpg.train_nn(problem, np.array([7]), cfg)
    # Per-seed forward passes, gradients and BN statistics are bitwise batch-independent (see
    # test_batch_statistics_stay_within_a_seed); batched matmul with a different seed count can round
    # one acting step 1 ulp apart (~1e-18), which ~100 updates amplify to ~1e-9. Gaps stay exact.
    np.testing.assert_array_equal(both['gaps'][1:], alone['gaps'])
    for key, value in both.items():
        if isinstance(value, np.ndarray) and value.ndim >= 2:
            np.testing.assert_allclose(value[1:], alone[key], rtol=1e-7, atol=1e-10, equal_nan=True, err_msg=key)


@pytest.mark.parametrize('name', ['lqr_bounded', 'lqr', 'nlqr_energy'])
def test_short_training_run(name):
    problem = envs.make_problem(name)
    cfg = ddpg.NNConfig(hidden_sizes=(8, 8), **SMALL)
    r = ddpg.train_nn(problem, np.array([1, 2]), cfg)
    assert r['steps'].tolist() == [0, 60, 120]
    assert r['gaps'].shape == (2, 3) and np.isfinite(r['gaps']).all()
    assert r['critic_value_x0'].shape == (2, 3, 1)
    # one critic and one actor update per step once a minibatch is stored (step batch_size onwards)
    assert r['critic_updates'] == r['actor_updates'] == SMALL['total_steps'] - SMALL['batch_size'] + 1
    assert not r['diverged'].any()
    assert r['action_bound'] == getattr(problem, 'action_bound', cfg.action_scale)


def test_training_without_batch_norm():
    cfg = ddpg.NNConfig(hidden_sizes=(8, 8), batch_norm=False, weight_decay=0.0, **SMALL)
    r = ddpg.train_nn(envs.make_problem('lqr_bounded'), np.array([1, 2]), cfg)
    assert np.isfinite(r['gaps']).all() and r['critic_updates'] == SMALL['total_steps'] - SMALL['batch_size'] + 1


def test_warmup_and_update_every_are_respected():
    cfg = ddpg.NNConfig(hidden_sizes=(4, 4), warmup=40, update_every=2, **SMALL)
    r = ddpg.train_nn(envs.make_problem('lqr_bounded'), np.array([1]), cfg)
    assert r['critic_updates'] == len([t for t in range(41, 121) if t % 2 == 0])


def test_targets_follow_polyak_averaging_every_step(monkeypatch):
    """Each update's target critic is tau * online + (1 - tau) * previous target, after the critic step."""
    targets, after_step = [], []
    original = ddpg.critic_forward

    def spy(params, stats, x, u, *, training, eps=1e-5, momentum=.1, update=False):
        snapshot = {k: p.detach().clone() for k, p in params.items()}
        if stats is None:
            targets.append(snapshot)
        elif training and not update:  # the actor's pass through the freshly updated critic
            after_step.append(snapshot)
        return original(params, stats, x, u, training=training, eps=eps, momentum=momentum, update=update)

    monkeypatch.setattr(ddpg, 'critic_forward', spy)
    tau = .3
    cfg = ddpg.NNConfig(hidden_sizes=(4, 4), tau=tau, **{**SMALL, 'total_steps': 20, 'n_checkpoints': 1})
    r = ddpg.train_nn(envs.make_problem('lqr_bounded'), np.array([3]), cfg)
    assert len(targets) == len(after_step) == r['critic_updates'] == 13
    for (t, a), nt in zip(zip(targets, after_step), targets[1:]):
        for k in t:
            torch.testing.assert_close(nt[k], tau * a[k] + (1 - tau) * t[k])


def test_weight_decay_shrinks_only_critic_weights(monkeypatch):
    """With every TD gradient removed, the critic step is driven by the decay term alone."""
    grads = {}
    original = ddpg.TorchAdam

    class Spy(original):
        def step(self, g, mask):
            grads.setdefault(id(self), g)
            return super().step(g, mask)

    monkeypatch.setattr(ddpg, 'TorchAdam', Spy)
    monkeypatch.setattr(torch.autograd, 'grad', lambda loss, params: tuple(torch.zeros_like(p) for p in params))
    cfg = ddpg.NNConfig(hidden_sizes=(4, 4), **{**SMALL, 'total_steps': 8, 'n_checkpoints': 1})
    ddpg.train_nn(envs.make_problem('lqr_bounded'), np.array([3]), cfg)
    actor_g, critic_g = list(grads.values())[1], list(grads.values())[0]  # critic steps first
    keys = ['W0', 'b0', 'W1', 'b1', 'W2', 'b2', 'g0', 's0', 'g1', 's1']
    for k, g in zip(keys, critic_g):
        assert (g.abs().sum() > 0) == k.startswith('W'), k
    assert all((g == 0).all() for g in actor_g)


def test_registry_devices_labels_and_alias():
    algo = rollouts.get_algo('ddpg-nn')
    assert isinstance(algo, DDPGNN) and isinstance(algo, DDPG)
    assert (algo.family, algo.variant, algo.backend) == ('ddpg', 'nn', 'algos.ddpg')
    assert 'cuda' in algo.devices and canonical_name('ddpg') == 'ddpg-nn'
    assert label('ddpg-nn') == 'DDPG-NN'
    assert color('ddpg-nn') not in {color(n) for n in ('monte_carlo', 'td3-nn', 'td3-lg', 'sac-lg')}


def test_run_saves_metadata(tmp_path):
    out = rollouts.run('ddpg-nn', 'lqr_bounded', n_seeds=2, workers=1, out_dir=tmp_path / 'run',
                       overrides=dict(hidden_sizes=(8, 8), **SMALL))
    arrays, meta = rollouts.load(out)
    assert (meta['algo'], meta['algorithm_family'], meta['algorithm_variant']) == ('ddpg-nn', 'ddpg', 'nn')
    assert arrays['gaps'].shape == (2, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA hardware')
def test_cuda_matches_cpu():
    problem = envs.make_problem('lqr_bounded')
    cfg = ddpg.NNConfig(hidden_sizes=(8, 8), **SMALL)
    cpu = ddpg.train_nn(problem, np.array([3, 7]), cfg)
    gpu = ddpg.train_nn(problem, np.array([3, 7]), replace(cfg, device='cuda:0'))
    np.testing.assert_allclose(cpu['gaps'], gpu['gaps'], rtol=1e-6, atol=1e-7)
