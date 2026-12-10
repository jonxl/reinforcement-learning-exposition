from dataclasses import replace
import json
import shutil

import numpy as np
import pytest
import torch

from algos import sac
from algos.families import get_algorithm, SACNN
from utils import envs, networks, resources, rollouts, continuation, scheduling, benchmarks


def config(**kwargs):
    return replace(sac.NNConfig(hidden_sizes=(8,8),total_steps=12,warmup=2,
        batch_size=4,episode_length=4,n_checkpoints=2,eval_horizon=64),**kwargs)


def test_neural_density_physical_scaling_and_gradient():
    cfg=config()
    w=torch.tensor([[[.2,-.1]]],dtype=torch.float64,requires_grad=True)
    b=torch.tensor([[.1,-.7]],dtype=torch.float64,requires_grad=True)
    x=torch.tensor([[[.8]]],dtype=torch.float64)
    eps=torch.tensor([[[.4]]],dtype=torch.float64)
    u,lp=sac.neural_sample([w,b],x,eps,2.,cfg)
    mu,ls=(x@w+b[:,None]).chunk(2,-1)
    raw=mu+ls.exp()*eps
    expected=(torch.distributions.Normal(mu,ls.exp()).log_prob(raw)
              -torch.log(2*(1-raw.tanh().square()))).sum(-1)
    torch.testing.assert_close(lp,expected)
    assert u.abs().max()<2
    assert torch.autograd.gradcheck(lambda ww,bb: sum(t.sum() for t in
        sac.neural_sample([ww,bb],x,eps,2.,cfg)),(w,b))


def test_twin_critics_are_independent_and_differentiate_actions():
    rng=np.random.default_rng(4)
    q=networks.init_mlp([rng,rng],(3,8,1))
    x=torch.ones(1,3,2,dtype=torch.float64)
    u=torch.ones(1,3,1,dtype=torch.float64,requires_grad=True)
    actual=sac.neural_q(q,x,u)
    assert actual.shape==(1,2,3)
    assert not torch.equal(actual[:,0],actual[:,1])
    grad=torch.autograd.grad(actual.sum(),u)[0]
    assert torch.isfinite(grad).all() and grad.abs().max()>0


def test_seed_partition_and_permutation_preserve_learning():
    cfg=config();p=envs.make_problem('nlqr_energy',gamma=.5)
    together=sac.train_nn(p,[3,7],cfg)
    permuted=sac.train_nn(p,[7,3],cfg)
    merged=rollouts.merge_batches([sac.train_nn(p,[s],cfg) for s in [3,7]],[1,1])
    for k,v in together.items():
        if isinstance(v,np.ndarray) and k!='steps':
            np.testing.assert_allclose(v,permuted[k][[1,0]],rtol=1e-10,atol=1e-12,equal_nan=True)
            np.testing.assert_allclose(v,merged[k],rtol=1e-10,atol=1e-12,equal_nan=True)
    assert together['critic_updates']==10==together['actor_updates']
    assert together['training_reward_count'].sum(1).tolist()==[12,12]
    assert not together['diverged'].any()
    assert not np.allclose(together['alpha'][:,-1],cfg.alpha)
    assert not np.allclose(together['actor_mean_x0'][:,0],together['actor_mean_x0'][:,-1])
    assert not np.allclose(together['soft_q_x0'][:,0],together['soft_q_x0'][:,-1])


def test_fixed_temperature_and_no_learning_during_warmup():
    p=envs.scalar_lqr(gamma=.5)
    a=sac.train_nn(p,[3],config(automatic_entropy=False))
    np.testing.assert_allclose(a['alpha'],.2)
    b=sac.train_nn(p,[3],config(warmup=12))
    assert b['actor_updates']==b['critic_updates']==0
    np.testing.assert_array_equal(b['actor_mean_x0'][:,0],b['actor_mean_x0'][:,-1])


def test_failed_seed_remains_in_results(monkeypatch):
    p=envs.scalar_lqr(gamma=.5)
    dynamics=p.dynamics
    def explode(x,u):
        v=dynamics(x,u);v[0]=np.nan;return v
    monkeypatch.setattr(type(p),'dynamics',lambda self,x,u:explode(x,u))
    r=sac.train_nn(p,[3,7],config())
    assert r['diverged'][0,-1] and not r['diverged'][1,-1]
    assert r['gaps'][0,-1]==1
    assert np.isneginf(r['training_stage_reward'][0,-1])
    assert r['training_reward_count'].sum(1).tolist()==[12,12]


def test_nlqr_runner_results_and_resume(tmp_path):
    root=tmp_path/'sac'
    cfg=config()
    overrides={k:v for k,v in vars(cfg).items() if k!='device'}
    rollouts.run('sac-nn','nlqr_energy',n_seeds=3,workers=1,seed_batch_size=2,
                 gamma=.5,overrides=overrides,out_dir=root)
    expected,meta=rollouts.load(root)
    assert meta['algorithm_family']=='sac' and meta['algorithm_variant']=='nn'
    assert expected['evaluation_cost'].shape==(3,3)
    assert expected['gaps'].shape==(3,3)
    assert expected['scheduled_interactions'][:,-1].tolist()==[12]*3
    (root/'arrays.npz').unlink();(root/'meta.json').unlink()
    shutil.rmtree(root/'batches/00001')
    rollouts.run('sac-nn','nlqr_energy',n_seeds=3,workers=1,seed_batch_size=1,
                 gamma=.5,overrides=overrides,out_dir=root,resume=True)
    actual,_=rollouts.load(root)
    for key in ('seeds','gaps','alpha','soft_q_x0','evaluation_cost'):
        np.testing.assert_allclose(actual[key],expected[key],rtol=1e-10,atol=1e-12)


@pytest.mark.parametrize('override',[dict(alpha=0),dict(hidden_sizes=()),dict(tau=0),dict(log_std_max=float('inf'))])
def test_invalid_configuration(override):
    with pytest.raises(ValueError):sac.train_nn(envs.scalar_lqr(),[1],config(**override))


def test_registry_and_memory_admission():
    algo=get_algorithm('sac-nn');algo.validate_problem('nlqr_energy')
    assert algo.configuration('matched',2000,10)['total_steps']==2000
    cfg=sac.NNConfig();p=envs.make_problem('nlqr_energy')
    a=resources.estimate_batch('sac-nn',p,cfg,1,'cuda:0')
    b=resources.estimate_batch('sac-nn',p,cfg,4,'cuda:0')
    assert b.ram>a.ram and b.gpu>a.gpu>0
    wide=resources.estimate_batch('sac-nn',p,replace(cfg,precision='float64'),4,'cuda:0')
    assert resources.estimate_batch('sac-nn',p,replace(cfg,precision='float32'),4,'cuda:0').gpu<wide.gpu


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')
def test_cuda_training_and_partition():
    cfg=config(device='cuda:0',precision='float32');p=envs.make_problem('nlqr_energy',gamma=.5)
    a=sac.train_nn(p,[3,7],cfg)
    b=sac.train_nn(p,[7],cfg)
    assert a['precision']=='float32' and not a['diverged'].any()
    for key in ('gaps','alpha','actor_mean_x0','sigma_x0','soft_q_x0'):
        np.testing.assert_allclose(a[key][1],b[key][0],rtol=2e-5,atol=2e-6)


def test_target_critics_are_detached_polyak_copies_and_time_limits_bootstrap(monkeypatch):
    calls=[]
    original_q=sac.neural_q
    def observe_q(params,x,u):
        calls.append(([p.detach().clone() for p in params],
                      [p.requires_grad for p in params],u.requires_grad))
        return original_q(params,x,u)
    # Capture critic parameters at the actor-objective call, after critic Adam.
    monkeypatch.setattr(sac,'neural_q',observe_q)
    cfg=config(total_steps=2,warmup=0,episode_length=1,n_checkpoints=1,tau=.3)
    sac.train_nn(envs.scalar_lqr(gamma=.5),[3],cfg)
    # score(0), then target/critic/actor for each update, then score(2).
    initial=calls[0][0];after_first=calls[3][0];second_target=calls[4][0]
    assert not any(calls[1][1]) and not calls[1][2]
    assert all(calls[2][1]) and calls[3][2]
    for a,b,t in zip(initial,after_first,second_target):
        torch.testing.assert_close(t,a.lerp(b,.3))
    # Both transitions end at a time limit; the nonzero target networks above
    # are still evaluated, rather than replacing their bootstrap with zero.
    assert any(not torch.equal(a,b) for a,b in zip(initial,after_first))


def test_compare_all_queues_sac_for_identical_nlqr_controls(tmp_path,monkeypatch):
    queued=[];reports=[]
    monkeypatch.setattr(scheduling,'run_comparison_jobs',lambda jobs,*args:queued.extend(jobs))
    monkeypatch.setattr(benchmarks,'comparison_report',lambda *args,**kwargs:reports.append(args))
    root=tmp_path/'comparison'
    continuation.comparison(root,device='cpu',algorithms=['sac-nn'],groups=['nlqr'])
    assert len(queued)==10 and reports
    for job in queued:
        assert job['algo_name']=='sac-nn'
        assert job['overrides']['total_steps']==1_000_000
        assert job['overrides']['n_checkpoints']==100
    manifest=json.loads((root/'nlqr/problems.json').read_text())
    assert manifest['seeds']==256 and manifest['master_seed']==0
    assert manifest['training_profile']=='matched'
    queued.clear()
    continuation.comparison(root,resume=True,device='cpu')
    assert len(queued)==10


def test_shared_nlqr_suite_writes_sac_learning_curves_and_reports(tmp_path,monkeypatch):
    monkeypatch.setattr(SACNN,'presets',{'suite':dict(hidden_sizes=(8,8),warmup=4,
        batch_size=4,episode_length=16,eval_horizon=64),'matched':{}})
    root=tmp_path/'suite'
    benchmarks.run_suite(root,count=1,seeds=1,steps=512,checkpoints=2,gamma=.5,
                         algorithms=['sac-nn'],include_lqr_reference=False,device='cpu')
    arrays,meta=rollouts.load(root/'nlqr_00/sac-nn')
    assert arrays['steps'].tolist()==[0,256,512]
    assert meta['critic_updates']==508 and meta['actor_updates']==508
    assert (root/'benchmark_report/index.html').is_file()
    assert (root/'benchmark_report/benchmark.tex').is_file()
    rows=json.loads((root/'summary.json').read_text())
    assert rows[0]['algorithm']=='sac-nn'


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA')
def test_default_width_and_precision_cuda_update():
    cfg=sac.NNConfig(device='cuda:0',total_steps=3,warmup=1,n_checkpoints=1,eval_horizon=64)
    r=sac.train_nn(envs.make_problem('nlqr_energy',gamma=.5),[3],cfg)
    assert r['precision']=='float32' and r['critic_updates']==2
    assert not r['diverged'].any()
    assert np.isfinite(r['soft_q_x0']).all()
