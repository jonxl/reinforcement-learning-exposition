"""Benchmark suites and their reports.

* ``run_suite``: the generated exact NLQR suite (plus the scalar LQR reference) for any algorithms.
* ``run_matched`` / ``import_published``: the matched bounded scalar LQR comparison.
* ``suite_report`` / ``problem_report``: LaTeX and HTML reports, with compiled suite PDFs.
"""

from pathlib import Path
import csv
import html
import json
import os
import shutil
import subprocess
import textwrap
import warnings

from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator, PercentFormatter
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from algos.families import VARIANTS, ALIASES, canonical_name, canonical_algorithms, get_algorithm
from utils import graphs, envs, rollouts
from utils.envs import EnergyNLQRProblem, BoundedScalarLQR, generate_parameters, validate
from utils.learning_curves import hoeffding_eps
from utils.telemetry import SUCCESS_THRESHOLDS

# ================================================================================================
# Reports
# Uniform reports for fixed problems, algorithms, and independent training seeds.
#
# Rebuild from saved runs; no training, problem generation, or algorithm-specific plots.
# ================================================================================================


ALGORITHM_ROLES = {name: cls.role for name, cls in VARIANTS.items()}
ALGORITHM_ROLES.update({alias: ALGORITHM_ROLES[name] for alias, name in ALIASES.items()})
for name in ('ppo_linear_legacy', 'ppo-lg-published'):
    ALGORITHM_ROLES[name] = 'Published bounded linear PPO with quadratic critic.'


def tex_escape(value):
    replacements = {'\\': r'\textbackslash{}', '_': r'\_', '%': r'\%', '&': r'\&',
                    '#': r'\#', '$': r'\$', '{': r'\{', '}': r'\}'}
    return ''.join(replacements.get(c, c) for c in str(value))


def _axis(ax, values, xlabel, limits=None):
    graphs.adaptive_y(ax, values, scale='linear')
    if limits is not None:
        ax.set_ylim(limits)
    lo, hi = ax.get_ylim()
    ax.set_ylim(max(0, lo), min(1.02, hi))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_locator(MaxNLocator(6))
    ax.set(xlabel=xlabel, ylabel='Optimality gap (%)')
    ax.grid(axis='y', alpha=.2)
    if ax.get_ylim()[0] == 0:
        ax.axhline(0, color='black', ls=':', lw=1)
    ax.text(.02, .02, 'Optimum: 0%' + (' (below view)' if lo > 0 else ''),
            transform=ax.transAxes, fontsize=8)


def problem_description(meta, save):
    """Reconstruct a saved exact problem; never invent parameters for legacy data."""
    if meta['problem'] in ('lqr','lqr_bounded'):
        p = envs.make_problem(meta['problem'],meta['gamma'],**meta.get('problem_params',{}))
        if not np.isclose(p.J_star,meta['J_star'],rtol=1e-10,atol=1e-12):
            return None
        linear = p.base if isinstance(p,BoundedScalarLQR) else p
        matrix = lambda a: r'\begin{pmatrix}'+r'\\'.join(
            '&'.join(format(float(v),'.10g') for v in row) for row in np.atleast_2d(a))+r'\end{pmatrix}'
        equations = [r'x_{t+1}=Ax_t+Bu_t,\quad \ell(x,u)=x^\top Qx+u^\top Ru',
            'A='+matrix(linear.A)+r',\quad B='+matrix(linear.B),
            'Q='+matrix(linear.Q)+r',\quad R='+matrix(linear.R),
            r'\gamma='+str(p.gamma)+r',\quad x_0='+matrix(p.x0[:,None]),
            r'P='+matrix(p.P)+r',\quad K='+matrix(p.K_star),
            r'u_{\mathrm{ref}}(x)=-Kx,\quad J^*(x_0)=x_0^\top Px_0='+format(p.J_star,'.10g')]
        explanation = 'The Riccati solution gives the optimal linear controller and quadratic value.'
        if isinstance(p,BoundedScalarLQR):
            equations += [r'|u|\leq '+str(p.action_bound)]
            explanation = ('Applied actions are clipped to the stated bound. The Riccati controller is feasible '
                'along the trajectory from this initial state, so J*(x0) is exact. '
                'This does not assert that the constrained value is globally quadratic or that -Kx is globally feasible.')
        data = {name:np.asarray(getattr(linear,name)).tolist() for name in ('A','B','Q','R')}
        data.update(P=p.P.tolist(),K=p.K_star.tolist(),gamma=p.gamma,x0=p.x0.tolist(),J_star=p.J_star,
                    action_bound=getattr(p,'action_bound',None))
        return dict(parameters=data,x0=p.x0.tolist(),equations_latex=equations,
            equations_text='x_next = A x + B u; cost = x^T Q x + u^T R u; u_ref = -K x\n'+json.dumps(data,indent=2),
            explanation=explanation,diagnostics={})
    if meta['problem'] != 'nlqr_energy':
        return None
    problem = EnergyNLQRProblem(gamma=meta['gamma'], **meta.get('problem_params', {}))
    if not np.isclose(problem.J_star, meta['J_star'], rtol=1e-10, atol=1e-12):
        return None  # Incomplete historical metadata cannot support an exact reconstruction.
    p = problem
    params = {key: getattr(p,key) for key in
              ('p1','p2','beta','r','p','k','theta_base','alpha','kappa')}
    fmt = lambda v: format(float(v), '.10g')
    equations = [
        r'P=\operatorname{diag}('+fmt(p.p1)+','+fmt(p.p2)+r'),\quad \gamma='+fmt(p.gamma)+r',\quad \beta='+fmt(p.beta)+r',\quad r='+fmt(p.r),
        r'g(x)='+fmt(p.p)+r'\cos('+fmt(p.k)+r'x_1),\quad \theta(x)='+fmt(p.theta_base)+'+'+fmt(p.alpha)+r'\tanh('+fmt(p.kappa)+r'x_1x_2)',
        r'D(x)=r+\gamma p_2g(x)^2,\quad M(x)=\operatorname{diag}\!\left(\gamma p_1,\frac{\gamma p_2r}{D(x)}\right)',
        r'R(\theta)=\begin{pmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{pmatrix},\quad f(x)=M(x)^{-1/2}R(\theta(x))\sqrt{1-\beta}\,P^{1/2}x',
        r'x_{t+1}=f(x_t)+\begin{pmatrix}0\\g(x_t)\end{pmatrix}u_t,\quad \ell(x,u)=\beta x^\top Px+ru^2,\quad u\in\mathbb{R}',
        r'J(\pi;x)=\sum_{t=0}^{\infty}\gamma^t\ell(x_t,\pi(x_t)),\quad x_0=('+','.join(fmt(v) for v in p.x0)+r')^\top',
        r'V^*(x)='+fmt(p.p1)+r'x_1^2+'+fmt(p.p2)+r'x_2^2,\quad u^*(x)=-\frac{\gamma p_2g(x)f_2(x)}{D(x)},\quad J^*='+fmt(p.J_star),
        r'\ell(x,u)+\gamma V^*(f(x)+(0,g(x)u)^\top)-V^*(x)=D(x)(u-u^*(x))^2\geq0',
    ]
    grid = np.linspace(-2,2,81)
    xx,yy = np.meshgrid(grid,grid)
    states = np.column_stack((xx.ravel(),yy.ravel()))
    policy = p.optimal_policy(states)[:,0].reshape(xx.shape)
    linear = (-states@p.K_star.T)[:,0].reshape(xx.shape)
    difference = policy-linear
    path = [p.x0.copy()]
    actions = []
    for _ in range(40):
        state = path[-1][None]
        action = p.optimal_policy(state)
        actions.append(float(action[0,0]))
        path.append(p.dynamics(state,action)[0])
    path = np.asarray(path)
    fig, axes = plt.subplots(2,2,figsize=(10,8))
    for ax,values,title in ((axes[0,0],policy,'Exact nonlinear optimal feedback u*(x)'),
                            (axes[0,1],difference,'u*(x) minus local linear feedback')):
        bound = max(float(np.abs(values).max()),1e-12)
        mesh = ax.pcolormesh(xx,yy,values,cmap='coolwarm',vmin=-bound,vmax=bound,shading='auto')
        fig.colorbar(mesh,ax=ax,label='Action')
        ax.set(xlabel='x1',ylabel='x2',title=title)
    ax = axes[1,0]
    ax.contour(xx,yy,p.value(states).reshape(xx.shape),levels=12,colors='#898781',linewidths=.7)
    ax.plot(path[:,0],path[:,1],'.-',color='black',label='Exact optimal trajectory')
    ax.scatter(*p.x0,color='black',marker='s',label='Initial state')
    ax.set(xlabel='x1',ylabel='x2',title='Known value contours and optimal trajectory')
    ax.legend(fontsize=8)
    ax = axes[1,1]
    for values,style,name in ((path[:,0],'-','x1'),(path[:,1],'--','x2'),(actions,':','u*')):
        ax.plot(values,style,color='black',label=name)
    ax.set(xlabel='Time step',title='Exact optimal closed-loop response')
    ax.legend(fontsize=8)
    save(fig,'exact_problem','Nonlinear dynamics and exact solution; reference diagnostics, not learned policies')
    checks = validate(p)
    rho = float(max(abs(np.linalg.eigvals(p.linear.A))))
    diagnostics = dict(grid_box=[-2,2],grid_points_per_axis=81,
        policy_minus_linear_max_abs=float(np.abs(difference).max()),
        policy_minus_linear_rms=float(np.sqrt(np.mean(difference**2))),
        local_open_loop_spectral_radius=rho,
        open_loop_value_contraction_bound=float((1-p.beta)/p.gamma*(1+p.gamma*p.p2*p.p**2/p.r)),
        validation=checks)
    explanation = ('These dynamics are constructed from the Bellman identity, not fitted to training outcomes. '
        'The state-dependent rotation and cosine input gain produce nonlinear dynamics and feedback, '
        'while the exact value remains quadratic. Since D(x) >= r > 0, the optimal action is unique at every state. '
        'The identity and vanishing discounted value tail certify the infinite-horizon solution; '
        'the reported residuals are numerical checks, not the proof. Different dynamics can share the same value function. '
        'The local linear controller is only a comparison, not the global nonlinear solution. '
        'Policy differences are measured on the stated grid, not a global nonlinearity guarantee.')
    plain = (f'P = diag({fmt(p.p1)}, {fmt(p.p2)}); gamma = {fmt(p.gamma)}; beta = {fmt(p.beta)}; r = {fmt(p.r)}\n'
        f'g(x) = {fmt(p.p)} cos({fmt(p.k)} x1)\n'
        f'theta(x) = {fmt(p.theta_base)} + {fmt(p.alpha)} tanh({fmt(p.kappa)} x1 x2)\n'
        'D(x) = r + gamma p2 g(x)^2; M(x) = diag(gamma p1, gamma p2 r / D(x))\n'
        'R(theta) = [[cos(theta), -sin(theta)], [sin(theta), cos(theta)]]\n'
        'f(x) = M(x)^(-1/2) R(theta(x)) sqrt(1-beta) P^(1/2) x\n'
        'x_next = f(x) + [0, g(x) u]; cost = beta x^T P x + r u^2; u is unbounded\n'
        f'x0 = {p.x0.tolist()}; J = sum_t gamma^t cost(x_t, u_t)\n'
        f'V*(x) = {fmt(p.p1)} x1^2 + {fmt(p.p2)} x2^2; J* = {fmt(p.J_star)}\n'
        'u*(x) = -gamma p2 g(x) f2(x) / D(x)\n'
        'cost(x,u) + gamma V*(x_next) - V*(x) = D(x) (u-u*(x))^2 >= 0')
    return dict(parameters=params,x0=p.x0.tolist(),equations_latex=equations,
                equations_text=plain,explanation=explanation,diagnostics=diagnostics)


def benchmark_diagnostics(runs, save, budget):
    """Additional comparisons from saved measurements; missing data stays explicit."""
    missing = {c.name:[] for c,_,_ in runs}
    summary = {}
    fig,ax = plt.subplots(figsize=(7,4))
    for c,arrays,meta in runs:
        index = np.searchsorted(c.steps,budget,side='right')-1
        values = c.gaps[:,index]
        x = np.sort(values)
        ax.step(np.r_[0,x,1],np.r_[0,np.arange(1,len(x)+1)/len(x),1],where='post',
                color=graphs.color(c.name),label=graphs.label(c.name))
        summary[c.name] = dict(comparison_step=int(c.steps[index]),comparison_mean_gap=float(values.mean()),
            success_rates={str(t):float(np.mean(values <= t)) for t in SUCCESS_THRESHOLDS})
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Optimality gap',ylabel='Fraction of seeds at or below gap')
    ax.legend(fontsize=8)
    save(fig,'final_gap_ecdf',f'Final-gap distribution at common budget {int(budget):,}; failures retained')

    fig,axes = plt.subplots(len(SUCCESS_THRESHOLDS),1,figsize=(7,8),squeeze=False)
    for ax,threshold in zip(axes.flat,SUCCESS_THRESHOLDS):
        for c,_,_ in runs:
            ax.plot(c.steps,np.mean(c.gaps<=threshold,axis=0),color=graphs.color(c.name),label=graphs.label(c.name))
        ax.set(ylim=(0,1),xlabel='Training environment steps',ylabel='Fraction of seeds',
               title=f'Gap <= {100*threshold:g}% at this checkpoint (not ever achieved)')
        ax.legend(fontsize=8)
    save(fig,'success_rates','Success rates at predeclared 1%, 5%, and 10% gap thresholds')

    for key,stem,caption in (
        ('training_failed','training_failures','Detected training failures (cumulative); evaluation divergence is reported separately'),
        ('measured_evaluation_diverged','evaluation_divergence','Evaluation divergence among observed evaluations; independent of training status')):
        fig,ax = plt.subplots(figsize=(7,4))
        plotted = False
        for c,a,m in runs:
            values = a.get(key)
            if values is None and key == 'training_failed' and c.name != 'monte_carlo':
                values = a.get('diverged')
            if values is None:
                missing[c.name].append(stem)
                continue
            if key == 'measured_evaluation_diverged':
                observed = a.get('evaluation_observed',np.ones_like(values,dtype=bool))
                counts = observed.sum(0)
                rates = np.divide((values&observed).sum(0),counts,out=np.full(len(c.steps),np.nan),where=counts>0)
                legend = f'{graphs.label(c.name)} (final coverage {counts[-1]}/{c.n_seeds})'
            else:
                rates,legend = values.mean(0),graphs.label(c.name)
            ax.plot(c.steps,rates,color=graphs.color(c.name),label=legend)
            plotted = True
        if plotted:
            ax.set(xlabel='Training environment steps',ylabel='Fraction of seeds',ylim=(-.02,1.02))
            ax.legend(fontsize=8)
            save(fig,stem,caption)
        else:
            plt.close(fig)

    fig,ax = plt.subplots(figsize=(7,4))
    plotted = False
    for c,a,m in runs:
        if 'batch_elapsed_seconds' not in a:
            missing[c.name].append('checkpoint_timing')
            continue
        ax.plot(a['batch_elapsed_seconds'].mean(0),c.mean(),color=graphs.color(c.name),label=graphs.label(c.name))
        plotted = True
    if plotted:
        ax.set(xlabel='Mean seed-batch elapsed seconds (includes evaluation; excludes queueing)',ylabel='Mean optimality gap')
        ax.legend(fontsize=8)
        save(fig,'gap_vs_time','Learning versus measured batch time; not whole-experiment completion time')
    else:
        plt.close(fig)
    timed = [(c,m) for c,_,m in runs if 'wall_seconds' in m]
    if timed:
        fig,ax = plt.subplots(figsize=(7,4))
        ax.barh([graphs.label(c.name) for c,m in timed],[m['wall_seconds'] for c,m in timed],
                color=[graphs.color(c.name) for c,m in timed])
        ax.set(xlabel='Total run wall seconds (all batches, initialization, evaluation and scheduling)')
        save(fig,'run_wall_time','Actual total runtime; interpret with saved hardware and concurrency settings')

    if any(c.unstable is not None for c,_,_ in runs):
        fig,ax = plt.subplots(figsize=(7,4))
        graphs.plot_unstable_fraction([c for c,_,_ in runs],ax)
        save(fig,'instability','Saved policy-instability flags; legacy flags may include training failures')

    costs = [(c,a) for c,a,_ in runs if 'evaluation_cost' in a]
    if costs:
        fig,ax = plt.subplots(figsize=(7,4))
        for c,a in costs:
            raw = a['evaluation_cost']
            complete = np.isfinite(raw).all(0)
            mean = np.full(len(c.steps),np.nan)
            mean[complete] = raw[:,complete].mean(0)
            ax.plot(c.steps,mean,color=graphs.color(c.name),label=graphs.label(c.name))
        ax.axhline(runs[0][2]['J_star'],color='black',ls='--',label='Exact optimum')
        ax.set(xlabel='Training environment steps',ylabel='Mean raw evaluation cost')
        ax.legend(fontsize=8)
        save(fig,'evaluation_cost','Raw mean cost; gaps indicate incomplete or nonfinite evaluations (no seeds discarded)')
    for c,a,_ in runs:
        if 'evaluation_cost' not in a:
            missing[c.name].append('raw_evaluation_cost')

    if any('training_stage_reward' in a for _,a,_ in runs):
        fig,ax = plt.subplots(figsize=(7,4))
        graphs.plot_training_rewards(runs,ax)
        save(fig,'training_reward','Observed training reward per transition; diagnostic, not the common evaluation score')

    for c,a,m in runs:
        if c.gains is not None and m.get('K_star') is not None:
            fig,ax = plt.subplots(figsize=(7,4))
            graphs.plot_gains(c,m['K_star'],ax,optimal=m.get('curvature') is not None)
            save(fig,f'{c.name}_gains',f'{graphs.label(c.name)}: learned/effective gains and their reference')
            if m.get('curvature') is not None:
                fig,ax = plt.subplots(figsize=(7,4))
                graphs.plot_bias_variance(c,m['K_star'],m['curvature'],ax)
                save(fig,f'{c.name}_bias_variance',f'{graphs.label(c.name)}: local bias-variance approximation, where supported')
        if 'final_abs_state' in a:
            fig,ax = plt.subplots(figsize=(7,4))
            graphs.plot_seed_metric(c.steps,a['final_abs_state'],c.name,'Terminal state','Absolute final state',ax)
            save(fig,f'{c.name}_terminal_state',f'{graphs.label(c.name)}: final-state median and interquartile range')
        if 'trajectory_states' not in a:
            missing[c.name].append('learned_trajectories')
            continue
        available = np.flatnonzero(a['trajectory_checkpoint']>=0)
        if not len(available):
            missing[c.name].append('learned_trajectories')
            continue
        ordered = available[np.argsort(a['seeds'][available])]
        chosen = list(dict.fromkeys([int(ordered[0]),int(ordered[np.argmin(c.gaps[ordered,-1])]),
                                    int(ordered[np.argmax(c.gaps[ordered,-1])])]))
        summary[c.name]['trajectory_seeds'] = [int(a['seeds'][j]) for j in chosen]
        for page,start in enumerate(range(0,len(chosen),2),1):
            selected = chosen[start:start+2]
            fig,axes = plt.subplots(len(selected),2,figsize=(8,3*len(selected)),squeeze=False)
            for row,j in enumerate(selected):
                for ax,data,prefix in ((axes[row,0],a['trajectory_states'][j],'x'),
                                       (axes[row,1],a['trajectory_actions'][j],'u')):
                    for k in range(data.shape[-1]):
                        ax.plot(data[:,k],color=graphs.color(c.name),ls=['-','--',':','-.'][k%4],label=f'{prefix}{k+1}')
                    ax.set(xlabel='Evaluation time step',title=f'Seed {a["seeds"][j]}; checkpoint {a["trajectory_checkpoint"][j]:,}')
                    ax.legend(fontsize=8)
            save(fig,f'{c.name}_trajectories_{page:02d}',
                 f'{graphs.label(c.name)}: smallest-ID / lowest-gap / highest-gap seeds; latest recorded policy, first planner stream')
    return dict(common_budget=int(budget),success_thresholds=list(SUCCESS_THRESHOLDS),
                algorithms=summary,unavailable={name:items for name,items in missing.items() if items})


def problem_report(runs, out, problem_id=None):
    """Use existing (LearningCurves, arrays, metadata) records for one fixed problem."""
    if not runs:
        raise ValueError('At least one algorithm is required')
    identities = {(m['problem'], m['gamma'], json.dumps(m.get('problem_params', {}), sort_keys=True),
                   m['J_star']) for _, _, m in runs}
    if len(identities) != 1:
        raise ValueError('A problem report must contain one fixed problem and optimal cost')
    names = [c.name for c, _, _ in runs]
    if len(set(names)) != len(names):
        raise ValueError('Duplicate algorithms in one problem report')
    for c, arrays, _ in runs:
        if not c.n_seeds or not np.isfinite(c.gaps).all():
            raise ValueError('Expected nonempty finite scored gaps; retain failures as gap one')
        if len(arrays['seeds']) != c.n_seeds or len(set(arrays['seeds'])) != c.n_seeds:
            raise ValueError('Expected one distinct seed identifier per trajectory')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    meta = runs[0][2]
    identity = problem_id or meta['problem']
    figures = []
    def save(fig, stem, caption):
        fig.suptitle(textwrap.fill(f'{identity} | {caption}',
                                  width=max(60,int(fig.get_figwidth()*11))), fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .94))
        for ext in ('png', 'pdf'):
            fig.savefig(out/f'{stem}.{ext}', bbox_inches='tight', dpi=150)
        plt.close(fig)
        figures.append(dict(stem=stem, caption=caption))

    # Fit all seed observations once; use these limits for all training views.
    all_gaps = np.concatenate([c.gaps.ravel() for c, _, _ in runs])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    _axis(ax, all_gaps, 'Training environment steps')
    limits = ax.get_ylim()
    selected = {}
    for c, arrays, _ in runs:
        index = int(np.argmin(arrays['seeds']))  # deterministic, independent of performance
        seed = int(arrays['seeds'][index])
        selected[c.name] = seed
        ax.plot(c.steps, c.gaps[index], marker='.', color=graphs.color(c.name),
                label=f'{graphs.label(c.name)} | seed {seed}')
    ax.legend(fontsize=8)
    save(fig, 'single_seed', 'One predetermined seed per algorithm')

    for index, (c, _, _) in enumerate(runs):
        if index % 2 == 0:
            panels = min(2,len(runs)-index)
            fig, axes = plt.subplots(panels,1,figsize=(7,3*panels),squeeze=False)
        ax = axes.flat[index % 2]
        for gap in c.gaps:
            ax.plot(c.steps, gap, color=graphs.color(c.name), alpha=.2, lw=.8)
        ax.plot(c.steps, c.mean(), color=graphs.color(c.name), lw=2.5, label='Mean learning curve')
        _axis(ax, all_gaps, 'Training environment steps', limits)
        ax.set_title(f'{graphs.label(c.name)} | {c.n_seeds} seeds; thin: individual runs; thick: mean')
        if index % 2 == 1 or index == len(runs)-1:
            stem = 'seeds_and_mean' if len(runs) <= 2 else f'seeds_and_mean_{index//2+1:02d}'
            save(fig, stem, 'All training seeds and their mean learning curves')

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c, _, _ in runs:
        ax.fill_between(c.steps, np.clip(c.mean()-c.standard_error(),0,1),
                        np.clip(c.mean()+c.standard_error(),0,1), color=graphs.color(c.name),alpha=.15)
        ax.plot(c.steps, c.mean(), marker='.', color=graphs.color(c.name),
                label=f'{graphs.label(c.name)} | final {100*c.mean()[-1]:.2f}%')
    _axis(ax, all_gaps, 'Training environment steps', limits)
    ax.legend(fontsize=8)
    save(fig, 'mean_learning_curve', 'Mean learning curves with +/- one standard error (not a confidence interval)')

    # One common training budget; latest available checkpoint at or before it.
    budget = min(c.steps[-1] for c, _, _ in runs)
    if budget < max(c.steps[0] for c, _, _ in runs):
        raise ValueError('Algorithms have no overlapping training budgets')
    statistics = {}
    for index, (c, arrays, m) in enumerate(runs):
        if index % 2 == 0:
            panels = min(2,len(runs)-index)
            fig, axes = plt.subplots(panels,1,figsize=(7,3*panels),squeeze=False)
        ax = axes.flat[index % 2]
        checkpoint = int(np.searchsorted(c.steps, budget, side='right')-1)
        order = np.argsort(arrays['seeds'])
        values = c.gaps[order, checkpoint]
        counts = np.arange(1, c.n_seeds+1)
        running = np.cumsum(values)/counts
        # Permutations reuse the same finite sample; they are not additional seeds.
        rng = np.random.default_rng(0)
        paths = np.array([np.cumsum(rng.permutation(values))/counts for _ in range(20)])
        for path in paths:
            ax.plot(counts, path, color=graphs.color(c.name), alpha=.15, lw=.8)
        ax.plot(counts, running, marker='.', color=graphs.color(c.name), lw=2)
        eps = np.array([hoeffding_eps(int(n), .05) for n in counts])
        lower, upper = np.clip(running-eps,0,1), np.clip(running+eps,0,1)
        ax.fill_between(counts,lower,upper,color=graphs.color(c.name),alpha=.12,
                        label='95% pointwise Hoeffding interval')
        ax.plot(counts,lower,color=graphs.color(c.name),ls=':',lw=.9)
        ax.plot(counts,upper,color=graphs.color(c.name),ls=':',lw=.9)
        ax.axhline(values.mean(), color=graphs.color(c.name), ls='--', label='Full-sample mean (not known expectation)')
        _axis(ax, np.r_[paths.ravel(),lower,upper], 'Number of training seeds included')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(f'{graphs.label(c.name)} | fixed checkpoint: {int(c.steps[checkpoint]):,} steps')
        ax.legend(fontsize=8)
        statistics[c.name] = dict(n_seeds=c.n_seeds, single_seed=selected[c.name],
            final_step=int(c.steps[-1]), final_mean_gap=float(c.mean()[-1]),
            final_std_gap=float(c.std()[-1]), final_se_gap=float(c.standard_error()[-1]),
            final_gap_one_fraction=float(np.mean(c.gaps[:, -1] >= 1)),
            averaging_checkpoint=int(c.steps[checkpoint]), running_mean=running.tolist(),
            training_config=m.get('config', {}), seeds=[int(s) for s in arrays['seeds']])
        if index % 2 == 1 or index == len(runs)-1:
            stem = 'seed_averaging' if len(runs) <= 2 else f'seed_averaging_{index//2+1:02d}'
            save(fig, stem, 'Averaging at a fixed training checkpoint')
    diagnostics = benchmark_diagnostics(runs,save,budget)
    report = dict(schema_version=1, problem_id=identity, problem=meta['problem'],
        problem_params=meta.get('problem_params', {}), gamma=meta['gamma'], J_star=meta['J_star'],
        training_y_limits=list(limits), algorithms=statistics, figures=figures,
        interpretation='Seed averaging illustrates finite-sample behavior, not proof of convergence. '
        'Permutations reuse the same seeds and all end at the same empirical mean. '
        'Problems are never pooled. Gap one includes failed evaluations. '
        'Hoeffding intervals assume independent training seeds and gaps in [0,1]: '
        'epsilon(n,delta)=sqrt(log(2/delta)/(2n)), delta=0.05. '
        'Coverage is pointwise for a fixed sample size and checkpoint, not simultaneous across curves or seed counts.')
    report['diagnostics'] = diagnostics
    report['algorithm_colors'] = {name: graphs.color(name) for name in names}
    report['run_metadata'] = {c.name: m for c, _, m in runs}
    report['algorithm_roles'] = {c.name: ALGORITHM_ROLES.get(c.name, 'Additional configured algorithm.')
                               for c, _, _ in runs}
    (out/'report.json').write_text(json.dumps(report, indent=2))
    intro = f"Fixed problem: {identity}; gamma={meta['gamma']}; exact optimal cost J*={meta['J_star']:.6g}."
    if meta.get('benchmark_profile'):
        intro += f" Saved benchmark profile: {meta['benchmark_profile']}."
        if meta['benchmark_profile'] == 'moderate':
            intro += ' These generated NLQR instances have an analytic open-loop contraction guarantee.'
        elif meta['benchmark_profile'] == 'aggressive':
            intro += ' These generated NLQR instances use stronger coupling and locally unstable open-loop dynamics.'
    continued = [graphs.label(c.name) for c,_,m in runs if m.get('reused_seed_batches')]
    if continued:
        intro += (' Continued seed batches: '+', '.join(continued)+
                  '. Saved batches retain their original implementation; new batches use current code. '
                  'Per-batch provenance and per-seed Adam backends are retained. '
                  'Total runtime across interrupted invocations is unavailable.')
    if meta.get('problem_specification'):
        spec = meta['problem_specification']
        intro += (f" Applied actions are clipped to +/-{spec['action_bound']}; "
                  f"x0={spec['x0']}. Scores include an omitted-cost bound <= {spec['tail_tolerance']}. "
                  'The optimal reference is valid from this initial state.')
    body = f'<h1>{html.escape(identity)}</h1><p>{html.escape(intro)}</p>'
    body += '<p>'+html.escape(report['interpretation'])+'</p>'
    latex = [r'\section{'+tex_escape(identity)+'}', tex_escape(intro),
             tex_escape(report['interpretation'])]
    if diagnostics['unavailable']:
        note = 'Unavailable saved diagnostics: '+ '; '.join(graphs.label(name)+': '+', '.join(items)
            for name,items in diagnostics['unavailable'].items())+'.'
        body += '<p>'+html.escape(note)+'</p>'
        latex += [r'\par '+tex_escape(note)]
    if meta['problem'] == 'nlqr_energy':
        notes = Path(__file__).resolve().parents[1]/'notes/nonlinear-problems/nonlinear-problems.pdf'
        relative = Path(os.path.relpath(notes,out)).as_posix()
        note = ('Construction and moderate seed-0 examples: nonlinear problem notes. '
                'Exact parameters for this run remain in the saved metadata.')
        body += '<p><a href="'+html.escape(relative,quote=True)+'">Nonlinear problem notes</a>. '+html.escape(note)+'</p>'
        latex += [r'\href{'+notes.as_uri()+r'}{Nonlinear problem notes}. '+tex_escape(note)]
    body += '<table><tr><th>Algorithm</th><th>Seeds</th><th>Final mean gap</th><th>SD</th><th>Gap-one fraction</th></tr>'
    latex += [r'\par\medskip\begin{center}\small\begin{tabular}{lrrrr} Algorithm & Seeds & Mean gap & SD & Gap-one fraction \\ \hline']
    for name, stat in statistics.items():
        vals = [graphs.label(name), str(stat['n_seeds'])]+[f"{100*stat[k]:.2f}%" for k in
                    ('final_mean_gap', 'final_std_gap', 'final_gap_one_fraction')]
        body += '<tr><td><span style="color:'+graphs.color(name)+'">&#9632;</span> '+html.escape(vals[0])+'</td>'
        body += ''.join('<td>'+html.escape(v)+'</td>' for v in vals[1:])+'</tr>'
        latex += [r'\textcolor[HTML]{'+graphs.color(name)[1:]+r'}{\rule{1ex}{1ex}} '+
                  ' & '.join(tex_escape(v) for v in vals)+r' \\']
    body += '</table>'
    latex += [r'\end{tabular}\end{center}']
    for f in figures:
        body += f'<h2>{html.escape(f["caption"])}</h2><img src="{f["stem"]}.png" style="max-width:100%">'
        latex += [r'\begin{figure}[p]\centering',
                  r'\includegraphics[width=\textwidth,height=.82\textheight,keepaspectratio]{'+
                  (out/f'{f["stem"]}.pdf').resolve().as_posix()+'}',
                  r'\caption{'+tex_escape(identity+': '+f['caption'])+'}', r'\end{figure}']
    latex += [r'\clearpage']
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><title>'+html.escape(identity)+'</title>'+body)
    (out/'report.tex').write_text('\n'.join(latex))
    return report


def suite_overview(reports, out):
    """Keep problem rows distinct; summarize algorithms with equal problem weights."""
    groups = {}
    for report in reports:
        if 'diagnostics' not in report:
            continue
        identity = report['problem_id']
        group = identity.rsplit('/',1)[-1] if '/' in identity else 'all'
        groups.setdefault(group,[]).append(report)
    figures, summaries = [], {}
    for group,rows in groups.items():
        names = list(dict.fromkeys(name for r in rows for name in r['diagnostics']['algorithms']))
        values = np.full((len(rows),len(names)),np.nan)
        for i,r in enumerate(rows):
            for j,name in enumerate(names):
                stat = r['diagnostics']['algorithms'].get(name)
                if stat:
                    values[i,j] = stat['comparison_mean_gap']
        complete = np.isfinite(values).all(0)
        macro = np.where(complete,np.mean(values,axis=0),np.nan)
        # Missing algorithms stay missing; no comparisons over different problem subsets.
        display = np.vstack([values,macro])
        fig,ax = plt.subplots(figsize=(max(7,len(names)*1.4),max(4,len(rows)*.45+2)))
        mesh = ax.imshow(np.ma.masked_invalid(display),vmin=0,vmax=1,cmap='viridis',aspect='auto')
        ax.set_xticks(np.arange(len(names)),[graphs.label(name) for name in names],rotation=30,ha='right')
        for tick,name in zip(ax.get_xticklabels(),names):
            tick.set_color(graphs.color(name))
        ax.set_yticks(np.arange(len(rows)+1),[r['problem_id'].split('/')[0] for r in rows]+['Equal-problem mean'])
        for i in range(display.shape[0]):
            for j in range(display.shape[1]):
                value = display[i,j]
                ax.text(j,i,'N/A' if not np.isfinite(value) else f'{100*value:.1f}%',
                        ha='center',va='center',color='white' if not np.isfinite(value) or value<.5 else 'black',fontsize=8)
        fig.colorbar(mesh,ax=ax,label='Mean optimality gap (lower is better)')
        caption = f'{group.upper()}: performance by problem; final row weights each problem equally'
        ax.set_title(caption,fontsize=10)
        fig.tight_layout()
        stem = f'problem_comparison_{group}'
        for ext in ('pdf','png'):
            fig.savefig(out/f'{stem}.{ext}',bbox_inches='tight',dpi=150)
        plt.close(fig)
        figures.append(dict(stem=stem,caption=caption))
        summaries[group] = dict(algorithms=names,problem_ids=[r['problem_id'] for r in rows],
            problem_budgets=[r['diagnostics']['common_budget'] for r in rows],
            mean_gaps=[[float(v) if np.isfinite(v) else None for v in row] for row in values],
            equal_problem_mean=[float(v) if np.isfinite(v) else None for v in macro],
            aggregation='Equal weight per problem; aggregate absent unless algorithm has all problems')
    (out/'overview.json').write_text(json.dumps(summaries,indent=2))
    latex = []
    if figures:
        latex += [r'\section{Across-problem comparison}',
                  'Each row uses its common recorded training budget. Problems receive equal weight; seeds are not pooled.']
        for f in figures:
            latex += [r'\begin{figure}[p]\centering',
                      r'\includegraphics[width=\textwidth,height=.82\textheight,keepaspectratio]{'+
                      (out/(f['stem']+'.pdf')).resolve().as_posix()+'}',
                      r'\caption{'+tex_escape(f['caption'])+'}',r'\end{figure}']
        latex += [r'\clearpage']
    (out/'overview.tex').write_text('\n'.join(latex))
    return figures


def suite_report(root, out=None, grouped=False, algorithms=None):
    """Render every fixed instance in a saved suite, with its declared algorithms."""
    root = Path(root)
    out = Path(out) if out else root/'benchmark_report'
    manifest = json.loads((root/'problems.json').read_text())
    if algorithms is not None:
        selected = list(canonical_algorithms(algorithms))
        if set(selected) - set(manifest['algorithms']):
            raise ValueError('Report algorithms must exist in the saved suite')
        manifest['algorithms'] = selected
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for case in manifest['cases']:
        runs = []
        for name in manifest['algorithms']:
            arrays, meta = rollouts.load(root/case['id']/name)
            meta = dict(meta,benchmark_profile=manifest.get('profile'))
            runs.append((rollouts.to_curves(arrays, meta), arrays, meta))
        groups = [('all', runs)]
        if grouped:
            groups = [(variant, [run for name, run in zip(manifest['algorithms'], runs)
                                  if get_algorithm(name).variant == variant or name == 'monte_carlo'])
                      for variant in ('lg', 'nn')
                      if any(get_algorithm(name).variant == variant for name in manifest['algorithms'])] + groups
        for group, selected in groups:
            identity = f"{case['id']}/{group}" if grouped else case['id']
            reports.append(problem_report(selected, out/identity, identity))
    overview = suite_overview(reports,out)
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Fixed-problem benchmark</h1>'
        + ''.join('<h2>'+html.escape(f['caption'])+'</h2><img style="max-width:100%" src="'+f['stem']+'.png">' for f in overview)+
        '<p>Each problem has its own exact reference. Training seeds are averaged within each problem.</p><ul>'+
        ''.join(f'<li><a href="{html.escape(r["problem_id"])}/index.html">{html.escape(r["problem_id"])}'
                f' ({html.escape(r["problem"])})</a></li>' for r in reports)+'</ul>')
    (out/'benchmark.tex').write_text('\n'.join([
        r'\documentclass{article}\usepackage[margin=1in]{geometry}\usepackage{graphicx}\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}',
        r'\usepackage[colorlinks=true]{hyperref}\usepackage{bookmark}\begin{document}',
        r'\tableofcontents\clearpage']+
        ([r'\input{'+(out/'overview.tex').resolve().as_posix()+'}'] if overview else [])+
        [r'\input{'+(out/r['problem_id']/'report.tex').resolve().as_posix()+'}' for r in reports]+
        [r'\end{document}']))
    (out/'manifest.json').write_text(json.dumps(dict(source=str(root.resolve()),
        generator_seed=manifest.get('generator_seed'), profile=manifest.get('profile'),
        fixed_problems=manifest['cases'],
        problem_ids=[r['problem_id'] for r in reports], algorithms=manifest['algorithms'],
        grouped=grouped,overview_figures=overview), indent=2))
    pdf = compile_report(out)
    if pdf is not None:
        print(f'PDF report: {pdf}', flush=True)
    return out


TRACE_PROBLEM = 'nlqr_00'  # the NLQR problem with --traces paths and the many-seeds report part
TRACE_SEEDS = 8  # seeds drawn for the traces and the sampled-seed lines


def seed_report(root, out, algorithms=None, delta=.05):
    """Many seeds on TRACE_PROBLEM: traces (if recorded with --traces), each algorithm's Hoeffding band,
    and the mean against the number of seeds. Writes out/report.tex; returns its path, or None."""
    root, out = Path(root), Path(out)
    manifest = json.loads((root/'problems.json').read_text())
    names = list(canonical_algorithms(algorithms)) if algorithms is not None else manifest['algorithms']
    runs = []
    for name in names:
        if (root/TRACE_PROBLEM/name/'meta.json').exists():
            arrays, meta = rollouts.load(root/TRACE_PROBLEM/name)
            runs.append((rollouts.to_curves(arrays, meta), arrays.get('paths'), meta))
    if not runs:
        return None
    out.mkdir(parents=True, exist_ok=True)
    graphs.apply_style()
    pct = f'{100*(1-delta):g}'
    sampled = lambda c: np.sort(np.random.default_rng(0).choice(c.n_seeds, min(TRACE_SEEDS, c.n_seeds), replace=False))

    def figure(fig, stem, caption):
        for ext in ('png', 'pdf'):
            fig.savefig(out/f'{stem}.{ext}', bbox_inches='tight', dpi=150)
        plt.close(fig)
        return [r'\begin{figure}[p]\centering',
                r'\includegraphics[width=\textwidth,height=.82\textheight,keepaspectratio]{'+
                (out/f'{stem}.pdf').resolve().as_posix()+'}',
                r'\caption{'+tex_escape(f'{TRACE_PROBLEM}: {caption}')+'}', r'\end{figure}']

    latex = [r'\part{Many seeds on '+tex_escape(TRACE_PROBLEM)+'}']
    traced = [(c, paths, meta) for c, paths, meta in runs if paths is not None]
    if traced:
        latex += [r'\section{Traces}',
                  'Each column is one random seed. Top: the greedy policy\'s closed-loop path from $x_0$ at every '
                  'checkpoint, coloured by training step, over the exact value contours; black: the exact optimal '
                  'path. Below: the same seed\'s gap at those checkpoints, in the same colours.']
        for c, paths, meta in traced:
            fig = graphs.plot_traces(rollouts.problem_of(meta), c, paths, sampled(c))
            latex += figure(fig, f'traces_{c.name}', f'{graphs.label(c.name)}: greedy paths of '
                            f'{min(TRACE_SEEDS, c.n_seeds)} random seeds of {c.n_seeds}')
        latex += [r'\clearpage']
    curves = [c for c, _, _ in runs]
    latex += [r'\section{Hoeffding bands}',
              rf'With $N$ independent seeds and gaps in $[0,1]$, the true expected gap lies within '
              rf'$\varepsilon=\sqrt{{\ln(2n/\delta)/(2N)}}$ of the mean at all $n$ checkpoints at once, '
              rf'with probability at least $1-\delta$ (here {pct}\%). The band is about the mean, not about single seeds.']
    for c in curves:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        graphs.plot_hoeffding_seeds(c, sampled(c), ax, delta)
        latex += figure(fig, f'hoeffding_{c.name}', f'{graphs.label(c.name)}: mean gap over {c.n_seeds} seeds, '
                        f'{pct}% Hoeffding band and {min(TRACE_SEEDS, c.n_seeds)} sampled seeds')
    if len(curves) > 1:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        graphs.plot_learning_curves(curves, ax, delta)
        latex += figure(fig, 'hoeffding_all', f'every algorithm\'s mean gap with its {pct}% Hoeffding band')
    latex += [r'\clearpage', r'\section{Mean against the number of seeds}',
              r'First the band from the first $N$ seeds as $N$ grows: it narrows as $1/\sqrt{N}$ around a mean that settles. '
              r'Then the final-checkpoint means of disjoint groups of $N$ seeds: each group is an independent estimate, '
              r'their scatter shrinks with $N$, and they stay inside the all-seed mean $\pm\,\varepsilon(N)$.']
    for c in curves:
        latex += figure(graphs.plot_hoeffding_snapshots(c, delta), f'snapshots_{c.name}',
                        f'{graphs.label(c.name)}: mean and {pct}% Hoeffding band from the first N seeds')
        fig, ax = plt.subplots(figsize=(9, 4.8))
        graphs.plot_group_means([c], ax, delta=delta)
        latex += figure(fig, f'group_means_{c.name}', f'{graphs.label(c.name)}: final-checkpoint means of '
                        'disjoint groups of N seeds')
    counts = graphs.snapshot_counts(max(c.n_seeds for c in curves))
    checkpoints = max(len(c.steps) for c in curves)
    latex += [rf'\begin{{table}}[h]\centering\caption{{{tex_escape(TRACE_PROBLEM)}: {pct}\% intervals for the '
              r'expected final gap from the first $N$ seeds, $[\bar g_N-\varepsilon,\ \bar g_N+\varepsilon]$ clipped to $[0,1]$; '
              rf'$\varepsilon$ for the final checkpoint alone and for all {checkpoints} checkpoints at once}}',
              r'\begin{tabular}{r r r '+'l '*len(curves)+'}',
              r'$N$ & $\varepsilon$ final & $\varepsilon$ all & '+' & '.join(tex_escape(graphs.label(c.name)) for c in curves)+r' \\ \hline']
    for n in counts:
        eps = hoeffding_eps(n, delta)
        cells = []
        for c in curves:
            mean = float(c.gaps[:n, -1].mean()) if n <= c.n_seeds else None
            cells.append('' if mean is None else f'[{max(0., mean-eps):.4f}, {min(1., mean+eps):.4f}]')
        latex += [f'{n:,} & $\\pm${eps:.4f} & $\\pm${hoeffding_eps(n, delta, checkpoints):.4f} & '+' & '.join(cells)+r' \\']
    latex += [r'\end{tabular}\end{table}']
    if len(curves) > 1:
        fig, ax = plt.subplots(figsize=(9, 4.8))
        graphs.plot_group_means(curves, ax, delta=delta)
        latex += figure(fig, 'group_means_all', 'every algorithm\'s disjoint-group means on one axis')
    latex += [r'\clearpage']
    (out/'report.tex').write_text('\n'.join(latex))
    return out/'report.tex'


def comparison_report(roots, out, algorithms=None):
    """Rebuild LG, NN and combined views, then bind them into one final report."""
    out = Path(out)
    roots = [Path(root) for root in roots]
    if len({root.name for root in roots}) != len(roots):
        raise ValueError('Comparison source directories must have distinct names')
    sections, links, sources = [], [], []
    for root in roots:
        destination = suite_report(root, out/root.name, grouped=True,
                                   **({'algorithms': algorithms} if algorithms is not None else {}))
        info = json.loads((destination/'manifest.json').read_text())
        sections.append(r'\part{'+tex_escape(root.name)+'}')
        if info.get('overview_figures'):
            sections.append(r'\input{'+(destination/'overview.tex').resolve().as_posix()+'}')
        sections.extend(r'\input{'+(destination/identity/'report.tex').resolve().as_posix()+'}'
                        for identity in info['problem_ids'])
        links.append(f'<li><a href="{html.escape(root.name)}/index.html">{html.escape(root.name)}</a></li>')
        sources.append(info)
        if root.name == 'nlqr':
            seeds = seed_report(root, out/'seeds', algorithms)
            if seeds is not None:
                sections.append(r'\input{'+seeds.resolve().as_posix()+'}')
                links.append('<li><a href="seeds">many seeds on '+html.escape(TRACE_PROBLEM)+'</a></li>')
    (out/'benchmark.tex').write_text('\n'.join([
        r'\documentclass{article}\usepackage[margin=1in]{geometry}\usepackage{graphicx}\usepackage{amsmath}\usepackage{amssymb}\usepackage{xcolor}',
        r'\usepackage[colorlinks=true]{hyperref}\usepackage{bookmark}\begin{document}',
        r'\tableofcontents\clearpage', *sections, r'\end{document}']))
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Algorithm comparisons</h1><ul>'
                                + ''.join(links) + '</ul>')
    (out/'manifest.json').write_text(json.dumps(sources, indent=2))
    compile_report(out)
    return out


def compile_report(out):
    """Build the generated LaTeX draft, retaining sources and a log on failure."""
    out = Path(out).resolve()
    if shutil.which('latexmk') is None or shutil.which('pdflatex') is None:
        warnings.warn(f'LaTeX source saved to {out / "benchmark.tex"}; install latexmk and '
                      'pdflatex to also generate benchmark.pdf.', RuntimeWarning, stacklevel=2)
        return None
    build = out / '.build' / 'report'
    build.mkdir(parents=True, exist_ok=True)
    log = build / 'build.log'
    with log.open('w') as stream:
        result = subprocess.run(
            ['latexmk', '-pdf', '-interaction=nonstopmode', '-halt-on-error',
             '-outdir=.build/report', 'benchmark.tex'],
            cwd=out, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f'LaTeX compilation failed; see {log}. '
                           'Saved results and benchmark.tex are retained; rebuild with main.py report.')
    target = out / 'benchmark.pdf'
    temporary = out / '.benchmark.publish.pdf'
    shutil.copyfile(build / 'benchmark.pdf', temporary)
    temporary.replace(target)
    return target


# ================================================================================================
# Generated NLQR suite
# One-command pilot comparing existing PPO policies on exact control benchmarks.
# ================================================================================================


def run_suite(out, count=10, seeds=2, steps=4096, workers=1, generator_seed=0,
              master_seed=0, gamma=.99, algorithms=rollouts.DEFAULT_BENCHMARK_ALGOS, profile="moderate", checkpoints=4, device="cpu", seed_batch_size=None, workers_per_gpu=1,
              training_profile="suite", include_lqr_reference=True, prepare_only=False):
    algorithms = canonical_algorithms(algorithms)
    if training_profile not in ("suite", "matched"):
        raise ValueError("Unknown training profile")
    quantum = 2000 if training_profile == "matched" else 512
    if min(count, seeds, steps, workers, checkpoints) < 1 or steps % quantum:
        raise ValueError(f"Positive counts required; steps must be a positive multiple of {quantum}")
    if not 0 < gamma < 1:
        raise ValueError("gamma must lie strictly between zero and one")
    if not algorithms or len(set(algorithms)) != len(algorithms) or set(algorithms) - set(rollouts.ALGOS):
        raise ValueError("algorithms must be distinct registered names")
    root = Path(out)
    for algo in algorithms:
        get_algorithm(algo).validate_problem('nlqr_energy')
        get_algorithm(algo).configuration(training_profile, steps, checkpoints)
    root.mkdir(parents=True, exist_ok=False)
    parameters = generate_parameters(count, generator_seed, gamma, profile)
    cases = ([("lqr", "lqr", {})] if include_lqr_reference else []) + [(f"nlqr_{i:02d}", "nlqr_energy", p) for i, p in enumerate(parameters)]
    manifest = dict(generator_seed=generator_seed, master_seed=master_seed, gamma=gamma,
                    count=count, seeds=seeds, steps_per_seed=steps, workers=workers, algorithms=list(algorithms),
                    profile=profile, training_profile=training_profile, checkpoints=checkpoints,
                    analysis_protocol=dict(success_thresholds=list(SUCCESS_THRESHOLDS),failure_penalty_gap=1.,problem_weights="equal"),
                    purpose="Pilot learning curves; no convergence or confidence claim", Sigma=[[0, 0], [0, 0]],
                    cases=[])
    for name, kind, params in cases:
        problem = envs.make_problem(kind, gamma, **params)
        entry = dict(id=name, problem=kind, problem_params=params, P=problem.P.tolist(),
                     J_star=problem.J_star, K_linearization=problem.K_star.tolist())
        if isinstance(problem, EnergyNLQRProblem):
            entry['validation'] = validate(problem, generator_seed)
            entry['open_loop_spectral_radius'] = float(max(abs(np.linalg.eigvals(problem.linear.A))))
            entry['open_loop_P_contraction_bound'] = ((1 - problem.beta) / gamma *
                (1 + gamma * problem.p2 * problem.p**2 / problem.r))
        ev = envs.Env(problem, 1).evaluate(problem.optimal_policy)
        entry['optimal_rollout_cost'] = float(ev['J'][0])
        entry['optimal_rollout_error'] = abs(float(ev['J'][0]) - problem.J_star)
        if not np.isclose(ev['J'][0], problem.J_star, atol=1e-9, rtol=1e-9):
            raise ValueError(f"optimal rollout failed for {name}")
        manifest['cases'].append(entry)
    rollouts.atomic_write(root / 'problems.json', lambda stream: stream.write(json.dumps(manifest, indent=2).encode()))
    if prepare_only:
        return root
    rows = []
    for name, kind, params in cases:
        for algo in algorithms:
            config = get_algorithm(algo).configuration(training_profile, steps, checkpoints)
            print(f"{name}: {algo}, {seeds} seeds x {steps} steps", flush=True)
            directory = rollouts.run(algo, kind, seeds, master_seed, gamma, workers,
                                     config, out_dir=root / name / algo, problem_params=params, device=device, seed_batch_size=seed_batch_size, workers_per_gpu=workers_per_gpu)
            arrays, meta = rollouts.load(directory)
            gaps = rollouts.to_curves(arrays, meta).gaps
            row = dict(problem=name, algorithm=algo, initial_mean_gap=float(gaps[:, 0].mean()),
                       final_mean_gap=float(gaps[:, -1].mean()), final_min_gap=float(gaps[:, -1].min()),
                       final_max_gap=float(gaps[:, -1].max()),
                       final_unstable_fraction=(float(arrays['unstable'][:, -1].mean())
                                                if 'unstable' in arrays else None),
                       training_diverged_fraction=(None if algo == 'monte_carlo' else float(arrays['diverged'][:, -1].mean())),
                       wall_seconds=meta['wall_seconds'], run=str(directory))
            rows.append(row)
            (root / 'summary.json').write_text(json.dumps(rows, indent=2))
    with (root / 'summary.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    plot_suite(root)
    plot_suite_rewards(root)
    suite_report(root)
    if profile == "aggressive":
        plot_aggressive_learning_curves(root)
    print(f"Saved {len(cases)} exact baselines and {len(rows)} training runs to {root}")
    return root



def seed_text(manifest):
    """Seeds per problem as trained: one count, or the range when algorithms filled the GPU differently."""
    counts = sorted(manifest.get('seeds_by_algorithm', {}).values()) or [manifest['seeds']]
    return str(counts[0]) if counts[0] == counts[-1] else f'{counts[0]}-{counts[-1]}'

def plot_suite(root, yscale="auto"):
    """Plot the LQR reference separately from the generated nonlinear problems."""
    root = Path(root)
    manifest = json.loads((root / 'problems.json').read_text())
    matplotlib.use('Agg')

    algorithms = manifest.get('algorithms', ['ppo_linear', 'ppo'])
    nonlinear = [c for c in manifest['cases'] if c['problem'] == 'nlqr_energy']
    linear = [c for c in manifest['cases'] if c['problem'] == 'lqr']
    curves = {}
    for case in manifest['cases']:
        for algo in algorithms:
            arrays, meta = rollouts.load(root / case['id'] / algo)
            curves[case['id'], algo] = (arrays['steps'], rollouts.to_curves(arrays, meta).gaps.mean(axis=0))

    def draw(cases, destination, title, nonlinear_group):
        cols = 2 if len(cases) > 1 else 1
        rows = int(np.ceil(len(cases) / cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3.5 * rows + 1.1), squeeze=False)
        for ax, case in zip(axes.flat, cases):
            for algo in algorithms:
                steps, gap = curves[case['id'], algo]
                ax.plot(steps, gap, marker='o', markersize=3, label=graphs.label(algo),
                        color=graphs.color(algo))
            if nonlinear_group:
                index = nonlinear.index(case) + 1
                p = case['problem_params']
                panel = (f"NLQR {index:02d}  |  saved ID: {case['id']}  |  J* = {case['J_star']:.4f}"
                         f"\nP = diag({p['p1']:.3f}, {p['p2']:.3f}), beta = {p['beta']:.3f}, "
                         f"h = {p['p']:.3f}, alpha = {p['alpha']:.3f}")
            else:
                panel = 'Scalar LQR reference: x(t+1) = x(t) + u(t), cost = x² + u²\nx(0) = 1; J* = ' + f"{case['J_star']:.6f}"
            values = np.concatenate([curves[case['id'], algo][1] for algo in algorithms])
            scale = graphs.adaptive_y(ax, values, scale=yscale)
            ax.set(title=panel, xlabel='Training steps per seed', ylabel=f'Mean cost gap (%, {scale})')
            lo, hi = ax.get_ylim()
            if lo <= 0 <= hi and scale != 'log':
                ax.axhline(0, color='black', linewidth=1, linestyle=':', label='Known optimal policy: gap = 0')
            else:
                ax.text(.98, .96, '0% optimum below view', transform=ax.transAxes,
                        ha='right', va='top', fontsize=8, color='#52514e',
                        bbox=dict(facecolor='white', edgecolor='none', alpha=.8, pad=2))
            ax.yaxis.set_major_formatter(PercentFormatter(xmax=1))
            ax.grid(axis='y', alpha=.2)
            ax.title.set_fontsize(10)
        for ax in list(axes.flat)[len(cases):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3, fontsize=10)
        subtitle = (f"{seed_text(manifest)} training seeds per problem; gamma = {manifest['gamma']}; no process noise"
                    + ('; x(0) = (1, -1)' if nonlinear_group else ''))
        fig.suptitle(title + '\n' + subtitle + '\nIndependent y limits fitted to each panel; compare numerical ticks', fontsize=12)
        fig.tight_layout(rect=(0, .05, 1, .93))
        fig.savefig(destination, dpi=180)
        plt.close(fig)

    if linear:
        draw(linear, root / 'lqr_reference.png', 'REFERENCE ONLY — scalar linear dynamics', False)
    if nonlinear:
        draw(nonlinear, root / 'learning_curves.png', 'GENERATED NLQR SUITE — each panel is a different nonlinear problem', True)
        for start in range(0, len(nonlinear), 5):
            stop = min(start + 5, len(nonlinear))
            draw(nonlinear[start:stop], root / f'nlqr_{start+1:02d}_{stop:02d}.png',
                 f'GENERATED NLQR {start+1:02d}–{stop:02d} — different dynamics; same training protocol', True)
    return root / 'learning_curves.png'


def plot_suite_rewards(root):
    """Separate LQR and five-case NLQR pages, using actual recorded training rewards."""
    root = Path(root)
    manifest = json.loads((root / 'problems.json').read_text())
    algorithms = manifest.get('algorithms', ['ppo_linear', 'ppo'])
    nl = [c for c in manifest['cases'] if c['problem'] == 'nlqr_energy']
    groups = [('lqr', [c for c in manifest['cases'] if c['problem'] == 'lqr'])]
    groups += [(f'nlqr_{i+1:02d}_{min(i+5, len(nl)):02d}', nl[i:i+5]) for i in range(0, len(nl), 5)]
    destinations = []
    for name, cases in groups:
        if not cases:
            continue
        fig, axes = plt.subplots(int(np.ceil(len(cases)/2)), 2 if len(cases)>1 else 1,
                                 figsize=(12, 3.5 * int(np.ceil(len(cases)/2)) + 1), squeeze=False)
        any_rewards = False
        for ax, case in zip(axes.flat, cases):
            runs = []
            for algo in algorithms:
                arrays, meta = rollouts.load(root / case['id'] / algo)
                if 'training_stage_reward' in arrays:
                    any_rewards = True
                    runs.append((None, arrays, meta))
            if runs:
                graphs.plot_training_rewards(runs, ax)
            else:
                ax.text(.5, .5, 'Training rewards were not recorded', ha='center', transform=ax.transAxes)
            title = 'Scalar LQR reference' if case['problem']=='lqr' else f"NLQR {nl.index(case)+1:02d} (saved ID: {case['id']})"
            ax.set_title(title + f" | J* = {case['J_star']:.4f}")

        for ax in list(axes.flat)[len(cases):]:
            ax.set_visible(False)
        fig.suptitle('Observed training stage reward — higher (less negative) is better\n'
                     f"{seed_text(manifest)} seeds; mean since previous checkpoint; includes exploration; 128-step resets\nIndependent y limits; scale shown on each axis", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .92))
        if any_rewards:
            dest = root / f'training_rewards_{name}.png'
            fig.savefig(dest, dpi=180)
            destinations.append(dest)
        plt.close(fig)
    return destinations


def plot_aggressive_learning_curves(root):
    """A.1-style policy-gap comparisons; empirical IQR is not a confidence band."""
    root = Path(root)
    manifest = json.loads((root/'problems.json').read_text())
    cases = [c for c in manifest['cases'] if c['problem'] == 'nlqr_energy']
    algorithms = manifest['algorithms']

    def draw(group, destination):
        cols = 1 if len(group) == 1 else 2
        rows = int(np.ceil(len(group)/cols))
        fig, axes = plt.subplots(rows, cols, figsize=(12, 3.8*rows+1), squeeze=False)
        for ax, case in zip(axes.flat, group):
            visible = []
            for algo in algorithms:
                arrays, meta = rollouts.load(root/case['id']/algo)
                gap = rollouts.to_curves(arrays, meta).gaps
                q25, q75 = np.quantile(gap, [.25, .75], axis=0)
                mean = gap.mean(axis=0)
                ax.plot(arrays['steps'], np.maximum(mean, 1e-8), color=graphs.color(algo), label=graphs.label(algo))
                ax.fill_between(arrays['steps'], np.maximum(q25, 1e-8), np.maximum(q75, 1e-8),
                                color=graphs.color(algo), alpha=.17)
                visible.extend([mean, q25, q75])
            displayed = np.maximum(np.concatenate(visible), 1e-8)
            graphs.adaptive_y(ax, displayed, scale='linear')
            if np.ptp(displayed) < 1e-8:
                ax.set_ylim(max(1e-9, displayed[0]*.8), displayed[0]*1.05)
            if np.all(np.concatenate(visible) == 1):
                ax.text(.5, .55, 'Every seed at 100% evaluated gap', transform=ax.transAxes,
                        ha='center', fontsize=9)
            index = cases.index(case)+1
            params = case['problem_params']
            ax.set_title(f"Hard NLQR H{index:02d} | rho(A0) = {case['open_loop_spectral_radius']:.3f} | J* = {case['J_star']:.3f}"
                         f"\nbeta = {params['beta']:.3f}, alpha = {params['alpha']:.3f}, kappa = {params['kappa']:.3f}", fontsize=10)
            ax.set_xlabel('Training environment steps per seed')
            ax.set_ylabel('Evaluated cost gap (%)')
            lo, hi = ax.get_ylim()
            ax.set_ylim(lo, min(hi, 1.05))
            ax.yaxis.set_major_locator(FixedLocator(np.linspace(max(0, lo), min(hi, 1.0), 5)))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100*y:.3g}%"))
            ax.minorticks_off()
            ax.grid(axis='y', which='both', alpha=.2)
            ax.text(.98, .03, 'Exact optimum: 0%; fitted linear axis', transform=ax.transAxes,
                    ha='right', fontsize=8, bbox=dict(facecolor='white', alpha=.85, edgecolor='none'))
        for ax in list(axes.flat)[len(group):]:
            ax.set_visible(False)
        handles, labels = axes.flat[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc='lower center', ncol=3)
        fig.suptitle('Harder nonlinear environments — learning curves against exact optimal cost\n'
                     f"Lines: means of {seed_text(manifest)} seeds; shading: middle 50% of seeds (not confidence intervals)\n"
                     'Independent fitted linear axes; no-control origin is unstable; lower is better', fontsize=12)
        fig.tight_layout(rect=(0, .045, 1, .91))
        fig.savefig(destination, dpi=180)
        plt.close(fig)
    for i, case in enumerate(cases, 1):
        draw([case], root/f'hard_H{i:02d}_learning_curve.png')
        # Keep the historical gap definition, but fit the axis to the means.
        curves = []
        for algo in algorithms:
            arrays, meta = rollouts.load(root/case['id']/algo)
            curves.append(rollouts.to_curves(arrays, meta))
        fig, ax = plt.subplots(figsize=(12, 6))
        for curve in curves:
            mean = curve.gaps.mean(axis=0)
            ax.plot(curve.steps, mean, marker='o', markersize=4,
                    color=graphs.color(curve.name),
                    label=f'{graphs.label(curve.name)} — final {100*mean[-1]:.1f}%')
        means = np.concatenate([curve.gaps.mean(axis=0) for curve in curves])
        graphs.adaptive_y(ax, means, scale='linear')
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(0, lo), min(1.02, hi))
        ax.yaxis.set_major_locator(MaxNLocator(nbins=6))
        ax.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=1))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x/1000:g}k'))
        ax.set(xlabel='Training environment steps per seed', ylabel='Mean optimality gap (%)')
        ax.grid(axis='y', alpha=.25)
        ax.legend(loc='upper center', bbox_to_anchor=(.5, -.17), ncol=1, frameon=False)
        if lo <= 0:
            ax.axhline(0, color='black', linestyle='--', linewidth=1)
        ax.text(.02, .04, 'Exact optimum: 0%' + (' (below view)' if lo > 0 else ''),
                transform=ax.transAxes, fontsize=9)
        if np.ptp(means) < 1e-10:
            ax.text(.5, .5, 'All three mean curves coincide at 100%',
                    transform=ax.transAxes, ha='center')
        fig.suptitle(f"Hard NLQR H{i:02d} — optimality gap during training\n"
                     f"J* = {case['J_star']:.3f}; {seed_text(manifest)} seeds per algorithm", fontsize=12)
        fig.subplots_adjust(top=.84, bottom=.28)
        fig.savefig(root/f'hard_H{i:02d}_historical_gap.png', dpi=180, bbox_inches='tight')
        plt.close(fig)
    for start in range(0, len(cases), 5):
        stop = min(start+5, len(cases))
        draw(cases[start:stop], root/f'hard_H{start+1:02d}_H{stop:02d}_learning_curves.png')


# ================================================================================================
# Matched bounded scalar LQR comparison
# Reuse the common runner/report for the fixed bounded scalar comparison.
# ================================================================================================

ALGORITHMS = ('ppo-nn', 'monte_carlo', 'td-mpc2-lg')
PROTOCOL = dict(action_bound=2., gamma=.99, x0=1., dynamics='x_next=x+u',
    cost='x^2+u^2', evaluation='upper infinite-horizon gap bound; tail <= 1e-6',
    planner_streams=[910000, 910001, 910002],
    interpretation='Equal physical interaction budgets; optimizer work and reset schedules differ. '
                   'LG uses a scalar structured model; NN uses neural models and critics.')


def manifest(algorithms):
    problem = BoundedScalarLQR()
    return dict(profile='matched-bounded-lqr', algorithms=list(algorithms), protocol=PROTOCOL,
        cases=[dict(id='lqr_bounded', problem='lqr_bounded', problem_params={},
                    J_star=problem.J_star, P=problem.P.tolist(), K_linearization=problem.K_star.tolist())])


def run_matched(out, algorithms=ALGORITHMS, seeds=3, steps=10000, checkpoints=5,
                workers=1, master_seed=0, device="cpu", seed_batch_size=None, workers_per_gpu=1, prepare_only=False):
    algorithms = canonical_algorithms(algorithms)
    if min(seeds, steps, checkpoints, workers) < 1 or steps % 2000:
        raise ValueError('Positive counts required; steps must be a multiple of 2000 for PPO rollouts')
    for algorithm in algorithms:
        get_algorithm(algorithm).validate_problem('lqr_bounded')
        get_algorithm(algorithm).configuration('matched', steps, checkpoints)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    info = manifest(algorithms)
    info.update(seeds=seeds, steps_per_seed=steps, master_seed=master_seed, checkpoints=checkpoints,
                analysis_protocol=dict(success_thresholds=list(SUCCESS_THRESHOLDS),failure_penalty_gap=1.,problem_weights='equal'))
    rollouts.atomic_write(out/'problems.json', lambda stream: stream.write(json.dumps(info, indent=2).encode()))
    if prepare_only:
        return out
    for algorithm in algorithms:
        config = get_algorithm(algorithm).configuration('matched', steps, checkpoints)
        rollouts.run(algorithm, 'lqr_bounded', seeds, master_seed, .99, workers,
                     config, out_dir=out/'lqr_bounded'/algorithm, device=device, seed_batch_size=seed_batch_size, workers_per_gpu=workers_per_gpu)
    return suite_report(out)


def import_published(source, out=None):
    """Convert saved published metrics, preserving seeds/protocol; no retraining."""
    source = Path(source)
    out = Path(out) if out else source/'unified'
    mapping = {'ppo': 'ppo-lg-published', 'td': 'td-mpc2-lg'}
    info = manifest(mapping.values())
    info['source'] = str(source.resolve())
    out.mkdir(parents=True, exist_ok=True)
    for original, algorithm in mapping.items():
        saved = json.loads((source/original/'manifest.json').read_text())
        result = json.loads((source/original/'result.json').read_text())
        if saved['action_bound'] != 2 or saved['gamma'] != .99:
            raise ValueError('Published results do not match the fixed bounded protocol')
        history = result['history']
        stack = lambda key: np.asarray([r[key] for r in history]).T
        arrays = dict(steps=np.array([r['step'] for r in history]), seeds=np.array(saved['seeds']),
                      gaps=stack('gap_upper'), gap_lower=stack('gap_lower'),
                      cost_lower=stack('cost_lower'), cost_upper=stack('cost_upper'),
                      diverged=~stack('alive').astype(bool))
        meta = dict(algo=algorithm, problem='lqr_bounded', problem_params={}, gamma=.99,
                    J_star=BoundedScalarLQR().J_star, K_star=BoundedScalarLQR().K_star.ravel().tolist(),
                    curvature=None, n_seeds=len(saved['seeds']), config=result.get('config', saved.get('td_config', {})),
                    problem_specification=BoundedScalarLQR.benchmark_specification,
                    source_manifest=saved, evaluation_protocol=PROTOCOL, wall_seconds=result['elapsed'])
        folder = out/'lqr_bounded'/algorithm
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder/'arrays.npz', **arrays)
        (folder/'meta.json').write_text(json.dumps(meta, indent=2))
    (out/'problems.json').write_text(json.dumps(info, indent=2))
    return suite_report(out)
