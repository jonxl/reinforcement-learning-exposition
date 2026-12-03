"""Benchmark suites and their reports.

* ``run_suite``: the generated exact NLQR suite (plus the scalar LQR reference) for any algorithms.
* ``run_matched`` / ``import_published``: the matched bounded scalar LQR comparison.
* ``suite_report`` / ``problem_report``: LaTeX and HTML reports, with compiled suite PDFs.
"""
import csv
import html
import json
import shutil
import subprocess
import warnings
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, MaxNLocator

from utils import rollouts
from algos.families import VARIANTS, ALIASES, canonical_name, canonical_algorithms, get_algorithm
from utils import envs
from utils.envs import EnergyNLQRProblem, BoundedScalarLQR, generate_parameters, validate
from utils.graphs import color, label, adaptive_y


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
    adaptive_y(ax, values, scale='linear')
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
        fig.suptitle(f'{identity} | {caption}', fontsize=12)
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
        ax.plot(c.steps, c.gaps[index], marker='.', color=color(c.name),
                label=f'{label(c.name)} | seed {seed}')
    ax.legend(fontsize=8)
    save(fig, 'single_seed', 'One predetermined seed per algorithm')

    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3*len(runs)), squeeze=False)
    for ax, (c, _, _) in zip(axes.flat, runs):
        for gap in c.gaps:
            ax.plot(c.steps, gap, color=color(c.name), alpha=.2, lw=.8)
        ax.plot(c.steps, c.mean(), color=color(c.name), lw=2.5, label='Mean learning curve')
        _axis(ax, all_gaps, 'Training environment steps', limits)
        ax.set_title(f'{label(c.name)} | {c.n_seeds} seeds; thin: individual runs; thick: mean')
    save(fig, 'seeds_and_mean', 'All training seeds and their mean learning curves')

    fig, ax = plt.subplots(figsize=(9, 4.5))
    for c, _, _ in runs:
        ax.plot(c.steps, c.mean(), marker='.', color=color(c.name),
                label=f'{label(c.name)} | final {100*c.mean()[-1]:.2f}%')
    _axis(ax, all_gaps, 'Training environment steps', limits)
    ax.legend(fontsize=8)
    save(fig, 'mean_learning_curve', 'Mean learning curves; same scale as individual runs')

    # One common training budget; latest available checkpoint at or before it.
    budget = min(c.steps[-1] for c, _, _ in runs)
    if budget < max(c.steps[0] for c, _, _ in runs):
        raise ValueError('Algorithms have no overlapping training budgets')
    fig, axes = plt.subplots(len(runs), 1, figsize=(9, 3*len(runs)), squeeze=False)
    statistics = {}
    for ax, (c, arrays, m) in zip(axes.flat, runs):
        checkpoint = int(np.searchsorted(c.steps, budget, side='right')-1)
        order = np.argsort(arrays['seeds'])
        values = c.gaps[order, checkpoint]
        counts = np.arange(1, c.n_seeds+1)
        running = np.cumsum(values)/counts
        # Permutations reuse the same finite sample; they are not additional seeds.
        rng = np.random.default_rng(0)
        paths = np.array([np.cumsum(rng.permutation(values))/counts for _ in range(20)])
        for path in paths:
            ax.plot(counts, path, color=color(c.name), alpha=.15, lw=.8)
        ax.plot(counts, running, marker='.', color=color(c.name), lw=2)
        ax.axhline(values.mean(), color='black', ls='--', label='Full-sample mean (not known expectation)')
        _axis(ax, paths, 'Number of training seeds included')
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(f'{label(c.name)} | fixed checkpoint: {int(c.steps[checkpoint]):,} steps')
        ax.legend(fontsize=8)
        statistics[c.name] = dict(n_seeds=c.n_seeds, single_seed=selected[c.name],
            final_step=int(c.steps[-1]), final_mean_gap=float(c.mean()[-1]),
            final_std_gap=float(c.std()[-1]), final_se_gap=float(c.standard_error()[-1]),
            final_gap_one_fraction=float(np.mean(c.gaps[:, -1] >= 1)),
            averaging_checkpoint=int(c.steps[checkpoint]), running_mean=running.tolist(),
            training_config=m.get('config', {}), seeds=[int(s) for s in arrays['seeds']])
    save(fig, 'seed_averaging', 'Averaging at a fixed training checkpoint')
    report = dict(schema_version=1, problem_id=identity, problem=meta['problem'],
        problem_params=meta.get('problem_params', {}), gamma=meta['gamma'], J_star=meta['J_star'],
        training_y_limits=list(limits), algorithms=statistics, figures=figures,
        interpretation='Seed averaging illustrates finite-sample behavior, not proof of convergence. '
        'Permutations reuse the same seeds and all end at the same empirical mean. '
        'Problems are never pooled. Gap one includes failed evaluations.')
    report['run_metadata'] = {c.name: m for c, _, m in runs}
    report['algorithm_roles'] = {c.name: ALGORITHM_ROLES.get(c.name, 'Additional configured algorithm.')
                               for c, _, _ in runs}
    (out/'report.json').write_text(json.dumps(report, indent=2))
    intro = f"Fixed problem: {identity}; gamma={meta['gamma']}; exact optimal cost J*={meta['J_star']:.6g}."
    if meta.get('problem_specification'):
        spec = meta['problem_specification']
        intro += (f" Applied actions are clipped to +/-{spec['action_bound']}; "
                  f"x0={spec['x0']}. Scores include an omitted-cost bound <= {spec['tail_tolerance']}. "
                  'The optimal reference is valid from this initial state.')
    body = f'<h1>{html.escape(identity)}</h1><p>{html.escape(intro)}</p>'
    body += '<pre>'+html.escape(json.dumps(report['problem_params'], indent=2))+'</pre>'
    body += '<p>'+html.escape(report['interpretation'])+'</p>'
    roles = ' '.join(report['algorithm_roles'].values())
    roles += (' Linear and neural PPO differ in actor, critic, and implementation; '
              'this is not an isolated actor-architecture comparison. '
              'PPO optimality gaps evaluate deterministic mean controllers; Gaussian action noise is used during PPO training. '
              'TD-MPC2-LQ deployment retains planner randomness; its reported gap is conditional on the fixed evaluation streams.')
    body += '<p>'+html.escape(roles)+'</p>'
    latex = [r'\section{'+tex_escape(identity)+'}', tex_escape(intro),
             tex_escape(report['interpretation']), tex_escape(roles), r'\begin{verbatim}',
             json.dumps(report['problem_params'], indent=2), r'\end{verbatim}']
    body += '<table><tr><th>Algorithm</th><th>Seeds</th><th>Final mean gap</th><th>SD</th><th>Gap-one fraction</th></tr>'
    latex += [r'\begin{tabular}{lrrrr} Algorithm & Seeds & Mean gap & SD & Gap-one fraction \\ \hline']
    for name, stat in statistics.items():
        vals = [label(name), str(stat['n_seeds'])]+[f"{100*stat[k]:.2f}%" for k in
                    ('final_mean_gap', 'final_std_gap', 'final_gap_one_fraction')]
        body += '<tr>'+''.join('<td>'+html.escape(v)+'</td>' for v in vals)+'</tr>'
        latex += [' & '.join(tex_escape(v) for v in vals)+r' \\']
    body += '</table>'
    latex += [r'\end{tabular}']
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


def suite_report(root, out=None, grouped=False):
    """Render every fixed instance in a saved suite, with its declared algorithms."""
    from utils import rollouts
    root = Path(root)
    out = Path(out) if out else root/'benchmark_report'
    manifest = json.loads((root/'problems.json').read_text())
    out.mkdir(parents=True, exist_ok=True)
    reports = []
    for case in manifest['cases']:
        runs = []
        for name in manifest['algorithms']:
            arrays, meta = rollouts.load(root/case['id']/name)
            runs.append((rollouts.to_curves(arrays, meta), arrays, meta))
        groups = [('all', runs)]
        if grouped:
            groups = [(variant, [run for name, run in zip(manifest['algorithms'], runs)
                                  if get_algorithm(name).variant == variant or name == 'monte_carlo'])
                      for variant in ('lg', 'nn')] + groups
        for group, selected in groups:
            identity = f"{case['id']}/{group}" if grouped else case['id']
            reports.append(problem_report(selected, out/identity, identity))
    (out/'index.html').write_text('<!doctype html><meta charset="utf-8"><h1>Fixed-problem benchmark</h1>'
        '<p>Each problem has its own exact reference. Training seeds are averaged within each problem.</p><ul>'+
        ''.join(f'<li><a href="{html.escape(r["problem_id"])}/index.html">{html.escape(r["problem_id"])}'
                f' ({html.escape(r["problem"])})</a></li>' for r in reports)+'</ul>')
    (out/'benchmark.tex').write_text('\n'.join([
        r'\documentclass{article}\usepackage[margin=1in]{geometry}\usepackage{graphicx}',
        r'\usepackage[colorlinks=true]{hyperref}\usepackage{bookmark}\begin{document}',
        r'\tableofcontents\clearpage']+
        [r'\input{'+(out/r['problem_id']/'report.tex').resolve().as_posix()+'}' for r in reports]+
        [r'\end{document}']))
    (out/'manifest.json').write_text(json.dumps(dict(source=str(root.resolve()),
        generator_seed=manifest.get('generator_seed'), profile=manifest.get('profile'),
        fixed_problems=manifest['cases'],
        problem_ids=[r['problem_id'] for r in reports], algorithms=manifest['algorithms'],
        grouped=grouped), indent=2))
    pdf = compile_report(out)
    if pdf is not None:
        print(f'PDF report: {pdf}', flush=True)
    return out


def comparison_report(roots, out):
    """Rebuild LG, NN and combined views, then bind them into one final report."""
    out = Path(out)
    roots = [Path(root) for root in roots]
    if len({root.name for root in roots}) != len(roots):
        raise ValueError('Comparison source directories must have distinct names')
    sections, links, sources = [], [], []
    for root in roots:
        destination = suite_report(root, out/root.name, grouped=True)
        info = json.loads((destination/'manifest.json').read_text())
        sections.append(r'\part{'+tex_escape(root.name)+'}')
        sections.extend(r'\input{'+(destination/identity/'report.tex').resolve().as_posix()+'}'
                        for identity in info['problem_ids'])
        links.append(f'<li><a href="{html.escape(root.name)}/index.html">{html.escape(root.name)}</a></li>')
        sources.append(info)
    (out/'benchmark.tex').write_text('\n'.join([
        r'\documentclass{article}\usepackage[margin=1in]{geometry}\usepackage{graphicx}',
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
              training_profile="suite", include_lqr_reference=True):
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
    (root / 'problems.json').write_text(json.dumps(manifest, indent=2))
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


def plot_suite(root, yscale="auto"):
    """Plot the LQR reference separately from the generated nonlinear problems."""
    root = Path(root)
    manifest = json.loads((root / 'problems.json').read_text())
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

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
                ax.plot(steps, gap, marker='o', markersize=3, label=label(algo),
                        color=color(algo))
            if nonlinear_group:
                index = nonlinear.index(case) + 1
                p = case['problem_params']
                panel = (f"NLQR {index:02d}  |  saved ID: {case['id']}  |  J* = {case['J_star']:.4f}"
                         f"\nP = diag({p['p1']:.3f}, {p['p2']:.3f}), beta = {p['beta']:.3f}, "
                         f"h = {p['p']:.3f}, alpha = {p['alpha']:.3f}")
            else:
                panel = 'Scalar LQR reference: x(t+1) = x(t) + u(t), cost = x² + u²\nx(0) = 1; J* = ' + f"{case['J_star']:.6f}"
            values = np.concatenate([curves[case['id'], algo][1] for algo in algorithms])
            scale = adaptive_y(ax, values, scale=yscale)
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
        subtitle = (f"{manifest['seeds']} training seeds per problem; gamma = {manifest['gamma']}; no process noise"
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
    from utils.graphs import plot_training_rewards
    import matplotlib.pyplot as plt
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
                plot_training_rewards(runs, ax)
            else:
                ax.text(.5, .5, 'Training rewards were not recorded', ha='center', transform=ax.transAxes)
            title = 'Scalar LQR reference' if case['problem']=='lqr' else f"NLQR {nl.index(case)+1:02d} (saved ID: {case['id']})"
            ax.set_title(title + f" | J* = {case['J_star']:.4f}")

        for ax in list(axes.flat)[len(cases):]:
            ax.set_visible(False)
        fig.suptitle('Observed training stage reward — higher (less negative) is better\n'
                     f"{manifest['seeds']} seeds; mean since previous checkpoint; includes exploration; 128-step resets\nIndependent y limits; scale shown on each axis", fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, .92))
        if any_rewards:
            dest = root / f'training_rewards_{name}.png'
            fig.savefig(dest, dpi=180)
            destinations.append(dest)
        plt.close(fig)
    return destinations


def plot_aggressive_learning_curves(root):
    """A.1-style policy-gap comparisons; empirical IQR is not a confidence band."""
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FixedLocator, FuncFormatter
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
                ax.plot(arrays['steps'], np.maximum(mean, 1e-8), color=color(algo), label=label(algo))
                ax.fill_between(arrays['steps'], np.maximum(q25, 1e-8), np.maximum(q75, 1e-8),
                                color=color(algo), alpha=.17)
                visible.extend([mean, q25, q75])
            displayed = np.maximum(np.concatenate(visible), 1e-8)
            adaptive_y(ax, displayed, scale='linear')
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
                     f"Lines: means of {manifest['seeds']} seeds; shading: middle 50% of seeds (not confidence intervals)\n"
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
                    color=color(curve.name),
                    label=f'{label(curve.name)} — final {100*mean[-1]:.1f}%')
        means = np.concatenate([curve.gaps.mean(axis=0) for curve in curves])
        adaptive_y(ax, means, scale='linear')
        lo, hi = ax.get_ylim()
        ax.set_ylim(max(0, lo), min(1.02, hi))
        from matplotlib.ticker import MaxNLocator, PercentFormatter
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
                     f"J* = {case['J_star']:.3f}; {manifest['seeds']} seeds per algorithm", fontsize=12)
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
                workers=1, master_seed=0, device="cpu", seed_batch_size=None, workers_per_gpu=1):
    algorithms = canonical_algorithms(algorithms)
    if min(seeds, steps, checkpoints, workers) < 1 or steps % 2000:
        raise ValueError('Positive counts required; steps must be a multiple of 2000 for PPO rollouts')
    for algorithm in algorithms:
        get_algorithm(algorithm).validate_problem('lqr_bounded')
        get_algorithm(algorithm).configuration('matched', steps, checkpoints)
    if 'td-mpc2-lg' in algorithms:
        import numba  # noqa: F401  TD-MPC2-LG needs the optional 'lq' extra; fail before training
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    info = manifest(algorithms)
    info.update(seeds=seeds, steps_per_seed=steps, master_seed=master_seed, checkpoints=checkpoints)
    (out/'problems.json').write_text(json.dumps(info, indent=2))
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
