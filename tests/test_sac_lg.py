from dataclasses import replace
import os
import numpy as np
import pytest
import torch
from algos import sac
from algos.families import get_algorithm
from utils import envs, rollouts


def test_soft_target_sign_and_temperature():
    r=torch.tensor([[-2.]])
    q=torch.tensor([[[-3.],[-4.]]])
    logp=torch.tensor([[-.5]])
    actual=sac.soft_target(r,q,logp,torch.tensor([.2]),.9)
    torch.testing.assert_close(actual,torch.tensor([[-5.51]]))


def test_squashed_density_and_reparameterized_gradient():
    cfg=sac.LGConfig()
    k=torch.tensor([[[.3]]],dtype=torch.float64,requires_grad=True)
    ls=torch.tensor([[-.7]],dtype=torch.float64,requires_grad=True)
    x=torch.tensor([[[2.]]],dtype=torch.float64)
    eps=torch.tensor([[[.4]]],dtype=torch.float64)
    u,lp=sac.sample([k,ls],x,eps,2.,cfg)
    raw=-k*x+ls.exp()*eps
    expected=torch.distributions.Normal(-k*x,ls.exp()).log_prob(raw).sum(-1)-torch.log1p(-(raw/2).tanh().square()).sum(-1)
    torch.testing.assert_close(lp,expected)
    assert u.abs().max()<2
    def objective(kk,ll):
        a,p=sac.sample([kk,ll],x,eps,2.,cfg)
        return (.2*p+a.square().sum(-1)).sum()
    assert torch.autograd.gradcheck(objective,(k,ls))


def test_quadratic_features_match_independent_matrix():
    x=torch.tensor([[[2.,-1.]]],dtype=torch.float64)
    u=torch.tensor([[[.5]]],dtype=torch.float64)
    w=torch.tensor([[[1.,2.,3.,4.,5.,6.,7.]]],dtype=torch.float64)
    matrix=torch.tensor([[1.,2.,3.],[2.,4.,5.],[3.,5.,6.]],dtype=torch.float64)
    z=torch.cat((x,u),-1)[0,0]
    torch.testing.assert_close(sac.q_values(w,x,u)[0,0,0],z@matrix@z+7)


def test_seed_isolation_budget_and_entropy_updates():
    cfg=sac.LGConfig(total_steps=24,warmup=4,batch_size=4,episode_length=8,
                     n_checkpoints=3,eval_horizon=64)
    problem=envs.scalar_lqr(gamma=.5)
    a=sac.train_lg(problem,[3,7],cfg)
    b=sac.train_lg(problem,[7],cfg)
    for key in ('gaps','actor_gain','sigma','critic','alpha','training_stage_reward'):
        np.testing.assert_allclose(a[key][1],b[key][0],rtol=1e-12,atol=1e-14,equal_nan=True)
    assert a['steps'][-1]==24 and a['critic_updates']==20
    assert a['training_reward_count'].sum(1).tolist()==[24,24]
    assert not np.all(a['alpha'][:,-1]==cfg.alpha)
    assert not a['diverged'].any()
    fixed=sac.train_lg(problem,[7],replace(cfg,automatic_entropy=False))
    np.testing.assert_allclose(fixed['alpha'],cfg.alpha)


def test_bounded_initial_score_and_runner_roundtrip(tmp_path):
    p=envs.BoundedScalarLQR()
    result=sac.train_lg(p,[9],sac.LGConfig(total_steps=4,warmup=4,n_checkpoints=2))
    assert result['gaps'][0,0]==pytest.approx(1-p.J_star/100,abs=1e-6)
    assert result['steps'].tolist()==[0,2,4]
    root=rollouts.run('sac-lg','lqr_bounded',n_seeds=1,workers=1,out_dir=tmp_path/'sac',
        overrides=dict(total_steps=4,warmup=4,n_checkpoints=2))
    arrays,meta=rollouts.load(root)
    assert arrays['gaps'].shape==(1,3)
    assert (meta['algo'],meta['algorithm_family'],meta['algorithm_variant'])==('sac-lg','sac','lg')
    assert meta['torch_adam_backend']==('eager_windows' if os.name=='nt' else 'compiled')
    assert get_algorithm('sac-lg').configuration('matched',1000000,20)['total_steps']==1000000
    with pytest.raises(ValueError):get_algorithm('sac-lg').validate_problem('nlqr_energy')


@pytest.mark.parametrize('override',[dict(alpha=0),dict(init_std=0),dict(update_every=0)])
def test_invalid_config(override):
    with pytest.raises(ValueError):
        sac.train_lg(envs.scalar_lqr(),[1],sac.LGConfig(**override))


def test_zero_temperature_bellman_target_matches_exact_lqr_q():
    p=envs.scalar_lqr();v=p.J_star;g=p.gamma;k=p.K_star.item()
    w=torch.tensor([[[-1-g*v,-g*v,-1-g*v,0.]]],dtype=torch.float64).repeat(1,2,1)
    x=torch.tensor([[[1.],[.4]]],dtype=torch.float64);u=torch.tensor([[[-.3],[.2]]],dtype=torch.float64)
    xn=x+u
    target=sac.soft_target(-(x*x+u*u).sum(-1),sac.q_values(w,xn,-k*xn),
                           torch.zeros((1,2)),torch.zeros(1),g)
    torch.testing.assert_close(target,sac.q_values(w,x,u)[:,0])


def test_failed_seed_is_kept_and_penalized():
    cfg=sac.LGConfig(total_steps=3,warmup=0,init_gain=-1e13,batch_size=2,
                     n_checkpoints=1,eval_horizon=16)
    r=sac.train_lg(envs.scalar_lqr(),[1],cfg)
    assert r['diverged'][0,-1] and r['gaps'][0,-1]==1
    assert r['training_reward_count'][0,-1]==3
    assert np.isneginf(r['training_stage_reward'][0,-1])


def test_shared_matched_report_accepts_sac_ppo_and_td3(tmp_path):
    from utils.benchmarks import run_matched
    root=tmp_path/'matched'
    run_matched(root,algorithms=('ppo-lg','td3-lg','sac-lg'),seeds=1,
                steps=2000,checkpoints=1,workers=1,master_seed=0)
    import json
    manifest=json.loads((root/'problems.json').read_text())
    assert manifest['steps_per_seed']==2000
    for name in ('ppo-lg','td3-lg','sac-lg'):
        arrays,meta=rollouts.load(root/'lqr_bounded'/name)
        assert arrays['steps'].tolist()==[0,2000]
        assert meta['J_star']==pytest.approx(envs.BoundedScalarLQR().J_star)
    assert (root/'benchmark_report/index.html').exists()


def test_unbounded_telemetry_uses_exact_cost_once():
    from utils import telemetry
    p=envs.scalar_lqr(gamma=.5)
    with telemetry.collect(np.array([7]),p,'cpu') as audit:
        sac.train_lg(p,[7],sac.LGConfig(total_steps=1,warmup=1,n_checkpoints=1,eval_horizon=16))
    assert audit.rows[0]['evaluation_cost'][0]==pytest.approx(2.,abs=1e-14)
