"""SAC-v2: structured LQR and neural continuous-control representations.

Haarnoja et al., arXiv:1812.05905. This is an explicit function-class adaptation,
not a replacement for neural SAC. Replay, time-limit bootstrapping, soft targets, reparameterized
actor gradients and temperature learning are retained. The evaluator, never the
learner, knows the optimum. Deterministic deployment excludes the entropy bonus.
Bounded policies squash a Gaussian; their soft Q is not globally quadratic.
"""
from dataclasses import asdict, dataclass
import math
import numpy as np
import torch
from torch.nn import functional as F

from algos.td3 import Replay, n_features
from utils import envs, networks, telemetry
from utils.optim import TorchAdam
from utils.seeds import RewardWindow


@dataclass
class LGConfig:
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
    batch_size: int = 64
    lr: float = 3e-4
    tau: float = .01
    warmup: int = 2500
    episode_length: int = 250  # Original PPO-LG rollout/reset length.
    update_every: int = 1
    init_gain: float = 0.
    init_std: float = .5
    critic_init_std: float = .01
    alpha: float = .2
    automatic_entropy: bool = True
    target_entropy: float | None = None  # default -number of action coordinates
    log_std_min: float = -10.
    log_std_max: float = 2.
    action_scale: float = 2.  # random collection only on unbounded LQR
    total_steps: int = 1_000_000
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON
    implementation_version: str = 'structured-sac-v1'


def sample(actor, x, noise, bound, cfg):
    """Reparameterized physical action and its corrected log density (M,B)."""
    mean = -torch.bmm(x, actor[0].transpose(1, 2))
    log_std = actor[1].clamp(cfg.log_std_min, cfg.log_std_max)[:, None]
    raw = mean + log_std.exp()*noise
    logp = (-.5*noise.square()-log_std-.5*math.log(2*math.pi)).sum(-1)
    if bound is None:
        return raw, logp
    z = raw/bound
    log_jacobian = 2*(math.log(2)-z-F.softplus(-2*z))
    return bound*z.tanh(), logp-log_jacobian.sum(-1)


def q_values(weights, x, u):
    """Twin quadratic reward Q functions; coefficients match TD3-LG features."""
    z = torch.cat((x,u),-1)
    i,j = torch.triu_indices(z.shape[-1],z.shape[-1],device=z.device)
    phi = torch.cat((z[...,i]*z[...,j]*torch.where(i==j,1.,2.),
                     torch.ones_like(z[...,:1])), -1)
    return torch.einsum('mbp,mkp->mkb',phi,weights)


def soft_target(reward, next_q, logp, alpha, gamma):
    return reward + gamma*(next_q.min(1).values-alpha[:,None]*logp)


def train_lg(problem, seeds, cfg):
    if not isinstance(problem,(envs.LQRProblem,envs.BoundedScalarLQR)):
        raise ValueError('SAC-LG supports LQR only; use sac-nn for NLQR')
    if (min(cfg.batch_size,cfg.episode_length,cfg.update_every,cfg.total_steps,
            cfg.n_checkpoints,cfg.eval_horizon)<1 or cfg.warmup<0 or
            not all(np.isfinite(v) and v>0 for v in (cfg.lr,cfg.init_std,cfg.alpha,cfg.action_scale)) or
            not 0<cfg.tau<=1 or not cfg.log_std_min<cfg.log_std_max or
            not cfg.log_std_min<=math.log(cfg.init_std)<=cfg.log_std_max or
            cfg.critic_init_std<0 or not np.isfinite(cfg.critic_init_std) or
            not np.isfinite(cfg.init_gain) or
            (cfg.target_entropy is not None and not np.isfinite(cfg.target_entropy))):
        raise ValueError('Invalid SAC configuration')
    M,n,m = len(seeds),problem.n_state,problem.n_control
    bound = getattr(problem,'action_bound',None)
    scale = cfg.action_scale if bound is None else bound
    streams = [[np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)] for seed in seeds]
    dtype = torch.float64
    tensor = lambda a: torch.as_tensor(a,dtype=dtype)
    actor = [torch.full((M,m,n),float(cfg.init_gain),dtype=dtype,requires_grad=True),
             torch.full((M,m),math.log(cfg.init_std),dtype=dtype,requires_grad=True)]
    critics = [tensor(np.stack([r[0].normal(0,cfg.critic_init_std,(2,n_features(n,m))) for r in streams])).requires_grad_()]
    target = critics[0].detach().clone()
    log_alpha = [torch.full((M,1),math.log(cfg.alpha),dtype=dtype,requires_grad=True)]
    actor_opt, critic_opt, alpha_opt = (TorchAdam(p,cfg.lr) for p in (actor,critics,log_alpha))
    target_entropy = -m if cfg.target_entropy is None else cfg.target_entropy
    replay = Replay(M,n,m,cfg.total_steps,cfg.episode_length)
    alive = np.ones(M,bool)
    x0 = np.tile(problem.x0,(M,1)); x=x0.copy()
    rewards = RewardWindow(M)
    updates=0
    keys = ('steps','gaps','gains','unstable','diverged','final_abs_state',
            'training_stage_reward','training_reward_count','actor_gain','sigma','critic','alpha')
    out = {k:[] for k in keys}
    checkpoints = set(np.linspace(0,cfg.total_steps,cfg.n_checkpoints+1,dtype=int))

    def noise(stream, shape):
        return tensor(np.stack([r[stream].standard_normal(shape) for r in streams]))

    def policy(obs):
        # Deterministic transformed Gaussian location, not E[squashed action].
        with torch.no_grad():
            mu = -torch.bmm(tensor(obs)[:,None],actor[0].transpose(1,2))[:,0]
            return (mu if bound is None else bound*(mu/bound).tanh()).numpy()

    def fail(mask, step, reason):
        dead=mask & alive
        if not dead.any():return
        telemetry.failure(step,dead,reason); alive[dead]=False
        with torch.no_grad():
            for group,opt in ((actor,actor_opt),(critics,critic_opt),(log_alpha,alpha_opt)):
                for i,p in enumerate(group):
                    p[dead]=0; opt.m[i][dead]=0; opt.v[i][dead]=0
            actor[1][dead]=math.log(cfg.init_std)
            log_alpha[0][dead]=math.log(cfg.alpha); target[dead]=0

    @telemetry.checkpoint()
    def score(step):
        reward,count=rewards.flush()
        if isinstance(problem,envs.LQRProblem):
            gain=actor[0].detach().numpy()
            gap,unstable=envs.score_gains(problem,gain,cfg.eval_horizon)
            with np.errstate(over='ignore',invalid='ignore'):
                final=np.array([np.linalg.matrix_power(problem.A-problem.B@k,cfg.eval_horizon)@problem.x0 for k in gain])
            s=dict(gaps=gap,unstable=unstable,gains=gain.reshape(M,-1),final_abs_state=np.abs(final).max(1))
        else:
            s=envs.score_policy(problem,policy,M,cfg.eval_horizon)
        values=dict(steps=step,gaps=np.where(alive,s['gaps'],1.),gains=s['gains'],
            unstable=s['unstable']|~alive,diverged=~alive.copy(),final_abs_state=s['final_abs_state'],
            training_stage_reward=reward,training_reward_count=count,
            actor_gain=actor[0].detach().numpy().copy(),
            sigma=actor[1].detach().clamp(cfg.log_std_min,cfg.log_std_max).exp().numpy().copy(),
            critic=critics[0].detach().numpy().copy(),alpha=log_alpha[0].detach().exp().numpy()[:,0].copy())
        for key,value in values.items():out[key].append(value)

    score(0)
    for step in range(1,cfg.total_steps+1):
        telemetry.interactions(1,alive)
        with torch.no_grad():
            u = (np.stack([r[1].uniform(-scale,scale,m) for r in streams]) if step<=cfg.warmup
                 else sample(actor,tensor(x)[:,None],noise(1,(1,m)),bound,cfg)[0][:,0].numpy())
        with np.errstate(over='ignore',invalid='ignore'):
            cost=problem.stage_cost(x,u); xp=problem.dynamics(x,u)
        bad=~np.isfinite(cost)|~np.isfinite(xp).all(1)|(np.abs(xp).max(1)>envs.BLOWUP)
        fail(bad,step,'nonfinite_or_blowup_transition')
        u=u.copy();cost=cost.copy();xp=xp.copy()
        u[~alive]=0;cost[~alive]=0;xp[~alive]=0
        replay.add(x,u,-cost,xp)
        rewards.add((-cost)[None],failed=~alive)
        x=x0.copy() if step%cfg.episode_length==0 else xp
        if step>cfg.warmup and (step-cfg.warmup)%cfg.update_every==0:
            pick=np.stack([r[2].random(cfg.batch_size) for r in streams])
            xb,ub,rb,xn=map(tensor,replay.sample(pick))
            with torch.no_grad():
                un,lp=sample(actor,xn,noise(2,(cfg.batch_size,m)),bound,cfg)
                y=soft_target(rb,q_values(target,xn,un),lp,log_alpha[0].exp()[:,0],problem.gamma)
            loss=(q_values(critics[0],xb,ub)-y[:,None]).square().mean(2).sum()
            gc=list(torch.autograd.grad(loss,critics))
            finite=networks.finite_by_seed(gc).numpy()
            fail(~finite,step,'nonfinite_critic_gradient')
            mask=torch.as_tensor(alive)
            critic_opt.step(gc,mask)
            action,lp=sample(actor,xb,noise(2,(cfg.batch_size,m)),bound,cfg)
            actor_loss=(log_alpha[0].detach().exp()*lp-q_values(critics[0],xb,action).min(1).values).mean(1).sum()
            ga=list(torch.autograd.grad(actor_loss,actor))
            fail(~networks.finite_by_seed(ga).numpy(),step,'nonfinite_actor_gradient')
            actor_opt.step(ga,torch.as_tensor(alive))
            if cfg.automatic_entropy:
                alpha_loss=-(log_alpha[0]*(lp.detach()+target_entropy)).mean(1).sum()
                alpha_opt.step(list(torch.autograd.grad(alpha_loss,log_alpha)),torch.as_tensor(alive))
            with torch.no_grad():
                target.lerp_(critics[0],cfg.tau)
                finite=networks.finite_by_seed(actor+critics+log_alpha+[target]).numpy()
                finite &= np.isfinite(log_alpha[0].exp().numpy()).all(1)
            fail(~finite,step,'nonfinite_parameters')
            updates+=1
        if step in checkpoints:score(step)
    result={k:np.asarray(v) if k=='steps' else np.stack(v,axis=1) for k,v in out.items()}
    result.update(config=asdict(cfg),precision='float64',action_bound=bound,
        critic_updates=updates,actor_updates=updates,
        evaluation_policy='deterministic transformed Gaussian location; physical cost only',
        reward_metric=dict(name='training_stage_reward',definition='mean observed reward per transition since previous checkpoint',
            includes_exploration=True,step_zero='NaN: no training transitions yet',
            nonfinite_window='-inf; failed seeds are not dropped',higher_is_better=True))
    return result


@dataclass
class NNConfig:
    """SAC-v2 networks; shared experiment budgets are supplied by the runner.

    Two 256-unit ReLU layers, batch 256, Adam 3e-4, tau .005 and target
    entropy -action_dim follow common SAC settings. Warmup/reset length,
    initialization and initial temperature are explicit project choices.
    """
    trace_paths: bool = False  # runner-set (--traces): keep the greedy evaluation path from x0 at each checkpoint
    device: str = 'cpu'
    precision: str = 'auto'  # as td3-nn: float32 on CUDA, float64 on CPU
    hidden_sizes: tuple[int, ...] = (256, 256)
    batch_size: int = 256
    lr: float = 3e-4
    tau: float = .005
    warmup: int = 2500
    episode_length: int = 500
    update_every: int = 1
    init_std: float = .5
    actor_out_gain: float = .01
    critic_out_gain: float = 1.
    alpha: float = .2
    automatic_entropy: bool = True
    target_entropy: float | None = None
    log_std_min: float = -20.
    log_std_max: float = 2.
    action_scale: float = 1.
    total_steps: int = 1_000_000
    n_checkpoints: int = 20
    eval_horizon: int = envs.EVAL_HORIZON
    implementation_version: str = 'neural-sac-v1'


def relu_mlp(params, x):
    for i in range(0, len(params), 2):
        x = torch.baddbmm(params[i+1][:, None], x, params[i])
        if i+2 < len(params):
            x = F.relu(x)
    return x


def neural_sample(actor, x, noise, bound, cfg):
    """Normalized Gaussian -> physical b*tanh(z), including the log(b) Jacobian."""
    mean, log_std = relu_mlp(actor, x).chunk(2, dim=-1)
    log_std = log_std.clamp(cfg.log_std_min, cfg.log_std_max)
    z = mean + log_std.exp()*noise
    logp = (-.5*noise.square()-log_std-.5*math.log(2*math.pi)
            -2*(math.log(2)-z-F.softplus(-2*z))-math.log(bound)).sum(-1)
    return bound*z.tanh(), logp


def neural_q(critics, x, u):
    """Two independent Q networks per seed; actions enter only at the input."""
    h = torch.cat((x,u),-1).repeat_interleave(2,0)
    return relu_mlp(critics,h)[...,0].reshape(x.shape[0],2,x.shape[1])


def train_nn(problem, seeds, cfg):
    """Independent neural SAC learners with the common physical-cost evaluator.

    Time limits reset collection but never terminate the Bellman target. No
    optimal policy/value coefficients enter replay, networks or updates.
    """
    if (not cfg.hidden_sizes or min(cfg.hidden_sizes)<1 or
            min(cfg.batch_size,cfg.episode_length,cfg.update_every,cfg.total_steps,
                cfg.n_checkpoints,cfg.eval_horizon)<1 or cfg.warmup<0 or
            not all(np.isfinite(v) and v>0 for v in
                    (cfg.lr,cfg.init_std,cfg.alpha,cfg.action_scale,cfg.actor_out_gain,cfg.critic_out_gain)) or
            not 0<cfg.tau<=1 or not np.isfinite(cfg.log_std_min) or
            not np.isfinite(cfg.log_std_max) or not cfg.log_std_min<cfg.log_std_max or
            not cfg.log_std_min<=math.log(cfg.init_std)<=cfg.log_std_max or
            (cfg.target_entropy is not None and not np.isfinite(cfg.target_entropy))):
        raise ValueError('Invalid neural SAC configuration')
    M,n,m = len(seeds),problem.n_state,problem.n_control
    dev = cfg.device
    dtype = networks.resolve_dtype(dev,cfg.precision)
    bound = getattr(problem,'action_bound',None)
    bound = cfg.action_scale if bound is None else bound
    if not np.isfinite(bound) or bound<=0:
        raise ValueError('SAC-NN requires a positive scalar action bound')
    streams = [[np.random.default_rng(s) for s in np.random.SeedSequence(int(seed)).spawn(3)] for seed in seeds]
    rngs = [r[0] for r in streams]
    actor = networks.init_mlp(rngs,(n,*cfg.hidden_sizes,2*m),cfg.actor_out_gain,dev,dtype)
    with torch.no_grad():
        actor[-1][:,m:] = math.log(cfg.init_std)
    critics = networks.init_mlp([r for r in rngs for _ in range(2)],
                               (n+m,*cfg.hidden_sizes,1),cfg.critic_out_gain,dev,dtype)
    target = [p.detach().clone() for p in critics]
    tensor = lambda a: torch.as_tensor(a,dtype=dtype,device=dev)
    numpy = lambda a: a.detach().cpu().numpy()
    log_alpha = [torch.full((M,1),math.log(cfg.alpha),device=dev,dtype=dtype,requires_grad=True)]
    actor_opt,critic_opt,alpha_opt = (TorchAdam(p,cfg.lr) for p in (actor,critics,log_alpha))
    target_entropy = -m if cfg.target_entropy is None else cfg.target_entropy
    replay = Replay(M,n,m,cfg.total_steps,cfg.episode_length)
    alive = np.ones(M,bool)
    x0 = envs.initial_states(problem,M); x = x0.copy()
    rewards = RewardWindow(M)
    updates = 0
    keys = ('steps','gaps','gains','unstable','diverged','final_abs_state',
            'training_stage_reward','training_reward_count','alpha','actor_mean_x0','sigma_x0','soft_q_x0')
    out = {k:[] for k in keys}
    checkpoints = set(np.linspace(0,cfg.total_steps,cfg.n_checkpoints+1,dtype=int))

    def noise(stream, shape):
        return tensor(np.stack([r[stream].standard_normal(shape) for r in streams]))

    def policy(obs):
        with torch.no_grad():
            mu = relu_mlp(actor,tensor(obs)[:,None])[...,:m]
            return numpy(bound*mu.tanh())[:,0]

    def fail(mask, step, reason):
        dead = mask & alive
        if not dead.any():
            return
        telemetry.failure(step,dead,reason); alive[dead] = False
        d = torch.as_tensor(dead,device=dev); d2 = d.repeat_interleave(2)
        with torch.no_grad():
            for group,opt,mask in ((actor,actor_opt,d),(critics,critic_opt,d2),(log_alpha,alpha_opt,d)):
                for i,p in enumerate(group):
                    p[mask]=0; opt.m[i][mask]=0; opt.v[i][mask]=0
            actor[-1][d,m:] = math.log(cfg.init_std)
            log_alpha[0][d] = math.log(cfg.alpha)
            for p in target:
                p[d2] = 0

    def finite(group, twin=False):
        mask = networks.finite_by_seed(group)
        if twin:
            mask = mask.reshape(M,2).all(1)
        return numpy(mask)

    @telemetry.checkpoint()
    def score(step):
        reward,count = rewards.flush()
        s = envs.score_policy(problem,policy,M,cfg.eval_horizon)
        with torch.no_grad():
            mu,ls = relu_mlp(actor,tensor(x0)[:,None]).chunk(2,-1)
            q = neural_q(critics,tensor(x0)[:,None],tensor(policy(x0))[:,None])
        values = dict(steps=step,gaps=np.where(alive,s['gaps'],1.),gains=s['gains'],
            unstable=s['unstable']|~alive,diverged=~alive.copy(),final_abs_state=s['final_abs_state'],
            training_stage_reward=reward,training_reward_count=count,
            alpha=numpy(log_alpha[0].exp())[:,0],actor_mean_x0=numpy(mu)[:,0],
            sigma_x0=numpy(ls.clamp(cfg.log_std_min,cfg.log_std_max).exp())[:,0],soft_q_x0=numpy(q)[:,:,0])
        for key,value in values.items():
            out[key].append(value.copy() if isinstance(value,np.ndarray) else value)

    score(0)
    for step in range(1,cfg.total_steps+1):
        telemetry.interactions(1,alive)
        with torch.no_grad():
            u = (np.stack([r[1].uniform(-bound,bound,m) for r in streams]) if step<=cfg.warmup
                 else numpy(neural_sample(actor,tensor(x)[:,None],noise(1,(1,m)),bound,cfg)[0])[:,0])
        with np.errstate(over='ignore',invalid='ignore'):
            cost = problem.stage_cost(x,u); xp = problem.dynamics(x,u)
        fail(~np.isfinite(cost)|~np.isfinite(xp).all(1)|(np.abs(xp).max(1)>envs.BLOWUP),
             step,'nonfinite_or_blowup_transition')
        u=u.copy(); cost=cost.copy(); xp=xp.copy()
        u[~alive]=0; cost[~alive]=0; xp[~alive]=0
        replay.add(x,u,-cost,xp)
        rewards.add((-cost)[None],failed=~alive)
        x = x0.copy() if step%cfg.episode_length==0 else xp
        if step>cfg.warmup and (step-cfg.warmup)%cfg.update_every==0:
            pick = np.stack([r[2].random(cfg.batch_size) for r in streams])
            xb,ub,rb,xn = map(tensor,replay.sample(pick))
            with torch.no_grad():
                un,lp = neural_sample(actor,xn,noise(2,(cfg.batch_size,m)),bound,cfg)
                y = soft_target(rb,neural_q(target,xn,un),lp,log_alpha[0].exp()[:,0],problem.gamma)
            loss = (neural_q(critics,xb,ub)-y[:,None]).square().mean(2).sum()
            gc = list(torch.autograd.grad(loss,critics))
            fail(~finite(gc,True),step,'nonfinite_critic_gradient')
            critic_opt.step(gc,torch.as_tensor(alive,device=dev).repeat_interleave(2))
            action,lp = neural_sample(actor,xb,noise(2,(cfg.batch_size,m)),bound,cfg)
            loss = (log_alpha[0].detach().exp()*lp-neural_q(critics,xb,action).min(1).values).mean(1).sum()
            ga = list(torch.autograd.grad(loss,actor))
            fail(~finite(ga),step,'nonfinite_actor_gradient')
            actor_opt.step(ga,torch.as_tensor(alive,device=dev))
            if cfg.automatic_entropy:
                loss = -(log_alpha[0]*(lp.detach()+target_entropy)).mean(1).sum()
                alpha_opt.step(list(torch.autograd.grad(loss,log_alpha)),torch.as_tensor(alive,device=dev))
            with torch.no_grad():
                for t,p in zip(target,critics):
                    t.lerp_(p,cfg.tau)
                ok = finite(actor+log_alpha)&finite(critics+target,True)
                ok &= np.isfinite(numpy(log_alpha[0].exp())).all(1)
            fail(~ok,step,'nonfinite_parameters')
            updates += 1
        if step in checkpoints:
            score(step)
    result = {k:np.asarray(v) if k=='steps' else np.stack(v,axis=1) for k,v in out.items()}
    result.update(config=asdict(cfg),precision=str(dtype).removeprefix('torch.'),action_bound=bound,
        critic_updates=updates,actor_updates=updates,
        evaluation_policy='deterministic transformed Gaussian location; physical cost only',
        reward_metric=dict(name='training_stage_reward',definition='mean observed reward per transition since previous checkpoint',
            includes_exploration=True,step_zero='NaN: no training transitions yet',
            nonfinite_window='-inf; failed seeds are not dropped',higher_is_better=True))
    return result
