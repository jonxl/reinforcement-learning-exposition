import numpy as np
import pytest
import torch

from algos import td3


@pytest.mark.parametrize('device',['cpu',pytest.param('cuda:0',marks=pytest.mark.skipif(
    not torch.cuda.is_available(),reason='requires GPU'))])
def test_first_critic_preserves_values_and_actor_gradients(device):
    critics = td3.init_critics([np.random.default_rng(i) for i in range(3)],2,2,(8,6),1.,device)
    x = torch.arange(24,dtype=torch.float64,device=device).reshape(3,4,2)/20
    u = (x*.1).clone().requires_grad_()
    both = td3.critic_forward(critics,x,u)[:,0]
    first = td3.first_critic_forward(critics,x,u)
    torch.testing.assert_close(first,both,rtol=1e-12,atol=1e-14)
    expected = torch.autograd.grad(both.sum(),u)[0]
    actual = torch.autograd.grad(first.sum(),u)[0]
    torch.testing.assert_close(actual,expected,rtol=1e-12,atol=1e-14)


def test_q1_training_matches_twin_reference(monkeypatch):
    from utils import envs
    cfg = td3.NNConfig(hidden_sizes=(8,6),total_steps=16,warmup=4,
                       batch_size=4,n_checkpoints=1,eval_horizon=32)
    problem = envs.make_problem('lqr',gamma=.5)
    actual = td3.train_nn(problem,[3,7],cfg)
    monkeypatch.setattr(td3,'first_critic_forward',lambda critics,x,u:td3.critic_forward(critics,x,u)[:,0])
    reference = td3.train_nn(problem,[3,7],cfg)
    for key in actual:
        if isinstance(actual[key],np.ndarray):
            np.testing.assert_allclose(actual[key],reference[key],rtol=1e-10,atol=1e-12,equal_nan=True)


def test_precision_is_explicit_and_recorded():
    from utils import envs
    assert td3.NNConfig().precision == 'float64'
    cfg = td3.NNConfig(precision='float32',hidden_sizes=(8,6),total_steps=8,
                       warmup=4,batch_size=2,n_checkpoints=1,eval_horizon=32)
    result = td3.train_nn(envs.make_problem('lqr',gamma=.5),[3,7],cfg)
    assert result['precision'] == 'float32'
    assert np.isfinite(result['gaps']).all()


def test_legacy_resume_keeps_float64(tmp_path):
    import json
    from utils import rollouts
    config = dict(hidden_sizes=(4,4),total_steps=4,warmup=2,batch_size=2,
                  n_checkpoints=1,eval_horizon=32)
    folder = rollouts.run('td3-nn',n_seeds=1,workers=1,gamma=.5,
                          overrides=config,out_dir=tmp_path/'run')
    path = folder/'meta.json'
    metadata = json.loads(path.read_text())
    metadata['config'].pop('precision')
    path.write_text(json.dumps(metadata))
    rollouts.run('td3-nn',n_seeds=1,workers=1,gamma=.5,
                 overrides=config,out_dir=folder,resume=True)
    with pytest.raises(ValueError,match='configuration'):
        rollouts.run('td3-nn',n_seeds=1,workers=1,gamma=.5,
                     overrides=dict(config,precision='float32'),out_dir=folder,resume=True)
