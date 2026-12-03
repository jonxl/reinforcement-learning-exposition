import inspect
import json
import numpy as np
import pytest
from utils import rollouts
from algos.families import PPO, PPONN, PPOLG, TDMPC2, TDMPC2LG, TDMPC2NN, canonical_algorithms
from utils import envs
from utils.graphs import label, color


def test_polymorphic_families_and_aliases():
    assert inspect.isabstract(PPO) and inspect.isabstract(TDMPC2)
    assert isinstance(rollouts.get_algo('ppo-nn'), PPONN)
    assert isinstance(rollouts.get_algo('ppo-lg'), PPOLG)
    assert isinstance(rollouts.get_algo('td-mpc2-lg'), TDMPC2LG)
    for old, new in [('ppo','ppo-nn'), ('ppo_linear','ppo-lg'), ('ppo-lq','ppo-lg'), ('tdmpc2_lq','td-mpc2-lg')]:
        assert type(rollouts.get_algo(old)) is type(rollouts.get_algo(new))
        assert label(old) == label(new)
        assert color(old) == color(new)
    with pytest.raises(ValueError, match='distinct'):
        canonical_algorithms(['ppo', 'ppo-nn'])


def test_neural_variant_available():
    algo = rollouts.get_algo('td-mpc2-nn')
    assert isinstance(algo, TDMPC2NN)
    assert algo.Config().num_critics >= 2
    algo.validate_problem('nlqr_energy')


@pytest.mark.parametrize('name', ['ppo-nn','ppo-lg'])
def test_ppo_variant_preserves_backend_numerics(name):
    from importlib import import_module
    algo=rollouts.get_algo(name)
    overrides=dict(total_steps=16, horizon=8, n_envs=2, epochs=1, n_checkpoints=1, eval_horizon=30)
    overrides['minibatch_size' if name=='ppo-nn' else 'n_minibatches']=4
    cfg=rollouts.make_config(algo, overrides)
    problem=envs.make_problem('lqr')
    seeds=np.array([4,7])
    a=algo.train(problem,seeds,cfg)
    b=getattr(import_module(algo.backend), algo.train_name)(problem,seeds,cfg)
    for key in a:
        if isinstance(a[key],np.ndarray):
            np.testing.assert_array_equal(a[key],b[key])


def test_alias_run_saves_canonical_metadata(tmp_path):
    out=rollouts.run('ppo_linear',n_seeds=1,workers=1,out_dir=tmp_path/'run',
        overrides=dict(total_steps=16,horizon=8,n_envs=2,epochs=1,n_minibatches=2,n_checkpoints=1))
    meta=json.loads((out/'meta.json').read_text())
    assert (meta['algo'],meta['algorithm_family'],meta['algorithm_variant'])==('ppo-lg','ppo','lg')


def test_td3_lg_variant_registered():
    from algos.families import TD3, TD3LG
    algo = rollouts.get_algo('td3-lg')
    assert isinstance(algo, TD3LG) and isinstance(algo, TD3)
    assert (algo.family, algo.variant, algo.backend) == ('td3', 'lg', 'algos.td3')
    assert label('td3-lg') == 'TD3-LG'


def test_td3_lg_run_saves_metadata(tmp_path):
    out = rollouts.run('td3-lg', 'lqr_bounded', n_seeds=2, workers=1, out_dir=tmp_path/'run',
                       overrides=dict(total_steps=200, warmup=50, n_checkpoints=2))
    arrays, meta = rollouts.load(out)
    assert (meta['algo'], meta['algorithm_family'], meta['algorithm_variant']) == ('td3-lg', 'td3', 'lg')
    assert arrays['gaps'].shape == (2, 3)
    assert np.all(np.isfinite(arrays['gaps']))


@pytest.mark.parametrize('family', ['ppo', 'td3', 'td-mpc2'])
def test_variants_share_family_module_and_matched_configuration(family):
    lg, nn = (rollouts.get_algo(f'{family}-{variant}') for variant in ('lg', 'nn'))
    assert lg.backend == nn.backend
    for algo in (lg, nn):
        cfg = algo.Config(**algo.configuration('matched', 10000, 5))
        assert cfg.total_steps == 10000 and cfg.n_checkpoints == 5
        assert algo.train_name == f'train_{algo.variant}'
