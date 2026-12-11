from pathlib import Path
from subprocess import CompletedProcess
import inspect
import json
import os
import shutil
import subprocess

from matplotlib.colors import to_rgba
import matplotlib.pyplot as plt
import numpy as np
import pytest

from algos.families import VARIANTS, get_algorithm
from main import build_parser
from utils import benchmarks
from utils.benchmarks import compile_report, problem_description, problem_report, run_suite
from utils.envs import EnergyNLQRProblem, generate_parameters
from utils.graphs import color, plot_running_means, ALGO_SLOT
from utils.learning_curves import LearningCurves
from utils.rollouts import DEFAULT_BENCHMARK_ALGOS


def run(name, steps=(0, 10), gaps=((1., .2), (.5, .4)), seeds=(9, 3), **params):
    curve = LearningCurves(np.array(steps), np.array(gaps), name=name)
    return curve, {'seeds': np.array(seeds)}, dict(problem='nlqr_energy', gamma=.99,
        J_star=2., problem_params=params)


def test_report_seed_selection_averaging_and_shared_limits(tmp_path):
    report = problem_report([run('ppo'), run('custom_algorithm', steps=(0, 8, 12),
        gaps=((1., .6, .1), (.8, .8, .3)))], tmp_path)
    assert report['algorithms']['ppo']['single_seed'] == 3
    assert report['algorithms']['ppo']['running_mean'] == pytest.approx([.4, .3])
    assert report['algorithms']['custom_algorithm']['averaging_checkpoint'] == 8
    assert report['algorithms']['custom_algorithm']['running_mean'] == pytest.approx([.8, .7])
    assert report['training_y_limits'][0] <= .1
    assert report['training_y_limits'][1] >= 1
    assert [f['stem'] for f in report['figures']] == ['mean_learning_curve', 'bands_ppo', 'bands_custom_algorithm',
                                                     'final_gap_ecdf']
    for f in report['figures']:
        assert (tmp_path/(f['stem']+'.pdf')).exists()
    assert 'custom_algorithm' in (tmp_path/'index.html').read_text()
    assert json.loads((tmp_path/'report.json').read_text())['schema_version'] == 1
    assert 'PPO neural variant' in report['algorithm_roles']['ppo']


def test_primary_defaults_and_optional_linear_baseline():
    parser = build_parser()
    for command in ('suite', 'crude'):
        assert tuple(parser.parse_args([command]).algos) == DEFAULT_BENCHMARK_ALGOS
        assert parser.parse_args([command, '--algos', 'ppo', 'monte_carlo', 'ppo_linear']).algos == [
            'ppo', 'monte_carlo', 'ppo_linear']
    assert inspect.signature(run_suite).parameters['algorithms'].default == DEFAULT_BENCHMARK_ALGOS


def test_grouped_report_reuses_runs_and_binds_all_views(tmp_path, monkeypatch):
    loaded, rendered = [], []
    for name in ('lqr', 'nlqr'):
        root = tmp_path/name
        root.mkdir()
        (root/'problems.json').write_text(json.dumps(dict(
            algorithms=list(VARIANTS), cases=[dict(id='case')])) )
    def load(path):
        loaded.append(path)
        return {}, {'algo': path.name}
    def render(runs, out, identity):
        out.mkdir(parents=True)
        (out/'report.tex').write_text(identity)
        rendered.append([run[2]['algo'] for run in runs])
        return dict(problem_id=identity, problem='test')
    monkeypatch.setattr(benchmarks.rollouts, 'load', load)
    monkeypatch.setattr(benchmarks.rollouts, 'to_curves', lambda *args: None)
    monkeypatch.setattr(benchmarks, 'problem_report', render)
    monkeypatch.setattr(benchmarks, 'compile_report', lambda out: None)
    out = benchmarks.comparison_report([tmp_path/'lqr', tmp_path/'nlqr'], tmp_path/'report')
    assert len(loaded) == 2*len(VARIANTS)
    assert rendered[0] == ['ppo-lg', 'td-mpc2-lg', 'td3-lg', 'monte_carlo', 'sac-lg', 'ddpg-lg']
    assert rendered[1] == ['ppo-nn', 'td-mpc2-nn', 'td3-nn', 'monte_carlo', 'sac-nn', 'ddpg-nn']
    assert rendered[2] == list(VARIANTS)
    assert (out/'benchmark.tex').read_text().count('\\input{') == 6


def test_million_step_matched_presets_have_no_rounding():
    for name in VARIANTS:
        algo = get_algorithm(name)
        cfg = algo.Config(**algo.configuration('matched', 1_000_000, 100))
        # PPO-NN collects a final partial rollout; structured PPO uses full rollouts.
        quantum = cfg.n_envs if name == 'ppo-nn' else cfg.horizon*cfg.n_envs if name.startswith('ppo') else (
            cfg.horizon if name == 'monte_carlo' else 1)
        assert cfg.total_steps % quantum == 0


@pytest.mark.skipif(os.name == 'nt', reason='POSIX Bash wrapper; native Python CLI is tested separately')
def test_comparison_script_controls_and_report_only(tmp_path):
    executable = tmp_path/'python'
    log = tmp_path/'commands'
    executable.write_text('#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$COMMAND_LOG"\n')
    executable.chmod(0o755)
    env = dict(os.environ, PATH=f'{tmp_path}:{os.environ["PATH"]}', COMMAND_LOG=str(log))
    script = Path(__file__).resolve().parents[1]/'scripts/compare-all.sh'
    subprocess.run(['bash', str(script), '--steps', str(tmp_path/'results')], env=env, check=True)
    commands = log.read_text().splitlines()
    assert commands == [f'scripts/run.py compare-all {tmp_path / "results"} --auto']
    log.write_text('')
    subprocess.run(['bash', str(script), '--report', str(tmp_path/'results')], env=env, check=True)
    assert log.read_text().splitlines() == [f'scripts/run.py report {tmp_path / "results"}']


def test_no_pooling_different_problems(tmp_path):
    with pytest.raises(ValueError, match='one fixed problem'):
        problem_report([run('ppo', beta=.2), run('ppo_linear', beta=.3)], tmp_path)


def test_single_seed_zero_and_failed_curves(tmp_path):
    report = problem_report([run('ppo', gaps=((0., 0.),), seeds=(3,)),
                             run('ppo_linear', gaps=((1., 1.),), seeds=(3,))], tmp_path)
    assert report['training_y_limits'][0] == 0
    assert report['algorithms']['ppo']['final_se_gap'] == 0
    assert report['algorithms']['ppo_linear']['final_gap_one_fraction'] == 1


def test_single_seed_report_includes_every_variant(tmp_path):
    names = list(VARIANTS)
    report = problem_report([
        run(name, gaps=((1., .2),), seeds=(3,)) for name in names
    ], tmp_path)
    assert set(report['algorithms']) == set(names)
    assert 'known critic instability' in report['algorithm_roles']['td3-lg']
    assert '400-300' in report['algorithm_roles']['td3-nn']
    for name in names:
        assert report['algorithms'][name]['single_seed'] == 3
    assert len(report['figures']) == 13  # mean curve, one band comparison per variant (11), final-gap ECDF
    assert {f'bands_{name}' for name in names} <= {f['stem'] for f in report['figures']}


def test_exact_nlqr_description_and_color_metadata(tmp_path):
    params = generate_parameters(1, seed=3, profile='aggressive')[0]
    problem = EnergyNLQRProblem(**params)
    curve, arrays, meta = run('ppo-nn')
    meta.update(problem_params=params,J_star=problem.J_star)
    report = problem_report([(curve,arrays,meta)],tmp_path)
    definition = problem_description(meta, lambda fig, *args: plt.close(fig))
    assert definition['parameters']['alpha'] == params['alpha']
    assert definition['diagnostics']['local_open_loop_spectral_radius'] > 1
    assert max(definition['diagnostics']['validation'].values()) < 1e-10
    assert definition['diagnostics']['policy_minus_linear_max_abs'] > 0
    assert report['algorithm_colors'] == {'ppo-nn':color('ppo-nn')}
    assert len(report['figures']) == 3
    assert not (tmp_path/'exact_problem.pdf').exists()
    assert r'D(x)(u-u^*(x))^2' not in (tmp_path/'report.tex').read_text()
    assert 'Exact problem and solution' not in (tmp_path/'index.html').read_text()
    assert 'Nonlinear problem notes' in (tmp_path/'report.tex').read_text()
    assert 'nonlinear-problems.pdf' in (tmp_path/'index.html').read_text()


def test_algorithm_colors_independent_of_order_and_statistical_bands():
    names = ['ppo-nn','td-mpc2-lg','custom-one','custom-two']
    before = dict(ALGO_SLOT)
    colors = {name:color(name) for name in names}
    assert {name:color(name) for name in reversed(names)} == colors
    assert ALGO_SLOT == before
    assert color('ppo') == color('ppo-nn')
    ax = plot_running_means(run('ppo-nn')[0])
    assert tuple(ax.collections[0].get_facecolor()[0][:3]) == to_rgba(color('ppo-nn'))[:3]
    # The final three algorithm lines are both bounds, the selected path, and sample mean.
    for line in ax.lines[:24]:
        assert line.get_color() == color('ppo-nn')
    plt.close(ax.figure)


def test_missing_tex_tools_preserves_source(tmp_path, monkeypatch):
    source = tmp_path / 'benchmark.tex'
    source.write_text('saved source')
    monkeypatch.setattr(benchmarks.shutil, 'which', lambda _: None)
    with pytest.warns(RuntimeWarning, match='install latexmk'):
        assert benchmarks.compile_report(tmp_path) is None
    assert source.read_text() == 'saved source'


def test_failed_tex_build_keeps_previous_pdf(tmp_path, monkeypatch):
    target = tmp_path / 'benchmark.pdf'
    target.write_bytes(b'previous successful PDF')
    monkeypatch.setattr(benchmarks.shutil, 'which', lambda name: name)
    monkeypatch.setattr(benchmarks.subprocess, 'run', lambda *a, **k: CompletedProcess(a, 1))
    with pytest.raises(RuntimeError, match='LaTeX compilation failed'):
        benchmarks.compile_report(tmp_path)
    assert target.read_bytes() == b'previous successful PDF'
    assert (tmp_path / '.build/report/build.log').exists()


def test_tex_report_compiles_to_pdf(tmp_path):
    if not all(shutil.which(tool) for tool in ('latexmk', 'pdflatex')):
        pytest.skip('requires LaTeX tools')
    (tmp_path / 'benchmark.tex').write_text(
        r'\documentclass{article}\begin{document}Report test.\end{document}')
    target = compile_report(tmp_path)
    assert target.read_bytes().startswith(b'%PDF')


def test_selected_report_does_not_load_other_algorithms(tmp_path, monkeypatch):
    from utils import benchmarks
    root = tmp_path/'nlqr'
    root.mkdir()
    source = root/'problems.json'
    source.write_text(json.dumps(dict(algorithms=['ppo-nn', 'td3-nn'], cases=[dict(id='case')])))
    original = source.read_bytes()
    loaded = []
    def load(path):
        loaded.append(path.name)
        return {}, {'algo': path.name}
    def render(runs, out, identity):
        out.mkdir(parents=True)
        (out/'report.tex').write_text(identity)
        return dict(problem_id=identity, problem='test')
    monkeypatch.setattr(benchmarks.rollouts, 'load', load)
    monkeypatch.setattr(benchmarks.rollouts, 'to_curves', lambda *args: None)
    monkeypatch.setattr(benchmarks, 'problem_report', render)
    monkeypatch.setattr(benchmarks, 'compile_report', lambda out: None)
    benchmarks.comparison_report([root], tmp_path/'report', algorithms=['ppo-nn'])
    assert loaded == ['ppo-nn']
    assert source.read_bytes() == original
