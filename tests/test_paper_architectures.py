"""Paper architecture contracts and independent numerical checks for the neural variants."""
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch import nn

from algos import ppo, td3, td_mpc2 as td
from algos.families import get_algorithm
from utils import envs


def small(**kwargs):
    return replace(td.NNConfig(hidden_size=8, encoder_dim=6, latent_dim=8,
        num_critics=3, num_bins=11, batch_size=2, horizon=2, warmup=4,
        candidates=4, elites=2, prior_candidates=1, iterations=1,
        total_steps=6, n_checkpoints=1, eval_horizon=32, eval_streams=1), **kwargs)


def test_default_world_model_matches_appendix_h():
    cfg = td.NNConfig()
    model = td.WorldModel(2, 1, cfg, np.random.default_rng(0), dtype=torch.float32)
    assert model.encoder.sizes == (2, 256, 512)
    assert model.dynamics.sizes == (513, 512, 512, 512)
    assert model.cost.sizes == (513, 512, 512, 101)
    assert model.actor.sizes == (512, 512, 512, 2)
    assert model.critics.spec.sizes == (513, 512, 512, 101)
    assert model.critics.layers[0].shape[:2] == (1, 5)
    assert model.critics.spec.dropout == .01
    assert model.encoder.simnorm_dim == 8
    assert 4_000_000 < sum(p.numel() for p in model.parameters() if p.requires_grad) < 6_000_000
    assert not any(p.requires_grad for p in model.target_critics.parameters())
    model.train()
    assert model.critics.training and not model.target_critics.training
    assert (cfg.seed_steps, cfg.batch_size, cfg.update_every) == (2500, 256, 1)
    assert (cfg.candidates,cfg.elites,cfg.prior_candidates,cfg.iterations) == (512,64,24,6)


@pytest.mark.parametrize('normalized', [False, True])
def test_normed_mlp_values_and_gradients_match_plain_torch(normalized):
    cfg = small(critic_dropout=0.)
    actual = td.NormedMLP((3, 6, 8), [np.random.default_rng(4)], cfg, normalized=normalized)
    reference = nn.Sequential(nn.Linear(3, 6), nn.LayerNorm(6), nn.Mish(), nn.Linear(6, 8))
    if normalized:
        reference.append(nn.LayerNorm(8))
        reference.append(td.SimNorm(8))
    reference.double()
    with torch.no_grad():
        for source, target in zip(actual.parameters(), reference.parameters(), strict=True):
            target.copy_(source[0])
    x = torch.tensor(np.random.default_rng(1).normal(size=(1,5,3)), requires_grad=True)
    y = actual(x)
    expected = reference(x[0])
    torch.testing.assert_close(y[0], expected)
    weights = torch.arange(8, dtype=x.dtype)
    grads = torch.autograd.grad((y*weights).sum(), tuple(actual.parameters())+(x,))
    refs = torch.autograd.grad((expected*weights).sum(), tuple(reference.parameters())+(x,))
    for got, want in zip(grads[:-1], refs[:-1], strict=True):
        torch.testing.assert_close(got[0], want)
    torch.testing.assert_close(grads[-1],refs[-1])


def test_bound_changes_only_physical_action_coordinates():
    cfg = small()
    one = td.NNLearner(2,1,.5,7,cfg,bound=1.)
    two = td.NNLearner(2,1,.5,7,cfg,bound=2.)
    rng = np.random.default_rng(2)
    x = torch.tensor(rng.normal(size=(2,3,2)))
    u = torch.tensor(rng.uniform(-1,1,size=(2,2,1)))
    costs = torch.ones(2,2,dtype=x.dtype)
    one.update(x,u,costs)
    two.update(x,2*u,costs)
    for a,b in zip(one.model.parameters(),two.model.parameters(),strict=True):
        torch.testing.assert_close(a,b,rtol=0,atol=0)
    np.testing.assert_allclose(two.plan([.1,.2]),2*one.plan([.1,.2]),rtol=0,atol=0)
    assert one.encoder_opt.lr == 1e-4 and one.model_opt.lr == 3e-4
    assert one.actor_opt.eps == 1e-5


def test_seed_pretraining_and_online_updates():
    out = td.train_nn(envs.make_problem('lqr',gamma=.5),[3],small())
    # Four seed-data updates, then one update per new transition.
    assert out['updates'][0,-1] == 6


def test_neural_profiles_keep_paper_defaults():
    for profile in ('suite','matched'):
        overrides = get_algorithm('ppo-nn').configuration(profile,1_000_000,100)
        cfg = ppo.NNConfig(**overrides)
        assert (cfg.horizon,cfg.n_envs,cfg.epochs,cfg.minibatch_size) == (2048,1,10,64)
        assert (cfg.hidden_size,cfg.hidden_layers) == (64,2)
    assert td3.NNConfig().hidden_sizes == (400,300)


def test_ppo_final_partial_rollout_obeys_exact_interaction_budget():
    cfg = ppo.NNConfig(hidden_size=8,horizon=8,minibatch_size=4,epochs=1,
                      total_steps=11,n_checkpoints=2,eval_horizon=32)
    out = ppo.train_nn(envs.make_problem('lqr',gamma=.5),[3],cfg)
    assert out['steps'].tolist() == [0,8,11]
    assert out['training_reward_count'][0].tolist() == [0,8,3]


@pytest.mark.parametrize('saved_version', [None, 'paper-v1'])
def test_resume_rejects_results_without_corrected_implementation_version(tmp_path, saved_version):
    import json
    from utils import rollouts
    config = dict(hidden_size=8,horizon=4,minibatch_size=2,epochs=1,
                  total_steps=4,n_checkpoints=1,eval_horizon=32)
    folder = rollouts.run('ppo-nn', n_seeds=1, workers=1, gamma=.5,
                          overrides=config, out_dir=tmp_path/'run')
    path = folder/'meta.json'
    metadata = json.loads(path.read_text())
    if saved_version is None:
        metadata['config'].pop('implementation_version')
    else:
        metadata['config']['implementation_version'] = saved_version
    path.write_text(json.dumps(metadata))
    original = (folder/'arrays.npz').read_bytes()
    with pytest.raises(ValueError, match='training configuration'):
        rollouts.run('ppo-nn', n_seeds=1, workers=1, gamma=.5,
                     overrides=config, out_dir=folder, resume=True)
    assert (folder/'arrays.npz').read_bytes() == original
