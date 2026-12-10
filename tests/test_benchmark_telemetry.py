from dataclasses import asdict
import json

import matplotlib.pyplot as plt
import numpy as np
import pytest

from algos.families import get_algorithm
from utils import envs, telemetry, rollouts
from utils.benchmarks import benchmark_diagnostics, suite_overview
from utils.learning_curves import LearningCurves


def small_config(name):
    common = dict(total_steps=8,n_checkpoints=2,eval_horizon=40)
    if name.startswith('ppo'):
        common.update(horizon=2,n_envs=2,epochs=1)
        common.update(dict(hidden_size=8,minibatch_size=2) if name.endswith('nn') else dict(n_minibatches=2))
    elif name.startswith('td3'):
        common.update(warmup=2,batch_size=2,episode_length=4,update_every=2)
        if name.endswith('nn'):
            common['hidden_sizes'] = (8,6)
    elif name.startswith('ddpg'):
        common.update(batch_size=2,episode_length=4,update_every=2,hidden_sizes=(8,6))
    elif name.startswith('td-mpc2'):
        common.update(horizon=2,warmup=4,update_every=2,episode_length=8,
                      candidates=4,elites=2,prior_candidates=1,iterations=1,eval_streams=2)
        if name.endswith('nn'):
            common.update(batch_size=2,hidden_size=8,latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False,num_bins=21,num_critics=2)
        else:
            common['batch'] = 2
    else:
        common['horizon'] = 2
    return get_algorithm(name).Config(**common)


@pytest.mark.parametrize('name', ['ppo-lg','ppo-nn','td3-lg','td3-nn','td-mpc2-lg','td-mpc2-nn','monte_carlo','ddpg-nn'])
def test_measurements_preserve_training_and_capture_actual_evaluations(name):
    algorithm = get_algorithm(name)
    problem = envs.make_problem('nlqr_energy',gamma=.5)
    cfg = small_config(name)
    expected = algorithm.train(problem,[3,7],cfg)
    with telemetry.collect([3,7],problem) as audit:
        actual = algorithm.train(problem,[3,7],cfg)
        measurements = audit.export(actual)
    for key,value in expected.items():
        if isinstance(value,np.ndarray):
            np.testing.assert_array_equal(actual[key],value)
    assert measurements['evaluation_cost'].shape == actual['gaps'].shape
    assert measurements['trajectory_states'].shape == (2,64,2)
    assert (measurements['trajectory_checkpoint'] == 8).all()
    np.testing.assert_array_equal(measurements['trajectory_states'][:,0],np.tile(problem.x0,(2,1)))
    assert measurements['active_interactions'][:,-1].tolist() == [8,8]
    np.testing.assert_allclose(measurements['batch_elapsed_seconds'],
        measurements['training_seconds']+measurements['evaluation_seconds'])
    assert (np.diff(measurements['batch_elapsed_seconds'],axis=1)>=0).all()
    assert measurements['evaluation_observed'].all()
    assert (measurements['failure_step'] == -1).all()
    np.testing.assert_allclose(actual['gaps'],np.maximum(0,1-problem.J_star/measurements['evaluation_cost']),atol=1e-12)


def test_failure_mapping_and_eval_streams_are_separate():
    problem = envs.scalar_lqr(.5)
    with telemetry.collect([11,13,17],problem) as audit:
        @telemetry.checkpoint()
        def score(step):
            telemetry.observe(dict(J=np.array([2.,4.,6.,8.]),diverged=np.array([False,True,False,False]),
                states=np.arange(8.).reshape(2,4,1),controls=np.zeros((2,4,1))),indices=[0,2],streams=2)
        telemetry.interactions(4,[True,True,True])
        telemetry.failure(4,[False,True,False],'test failure')
        score(4)
        out = audit.export({'steps':np.array([4])})
    np.testing.assert_allclose(out['evaluation_cost'][:,0],[3,np.nan,7])
    assert out['measured_evaluation_diverged'][:,0].tolist() == [True,False,False]
    assert out['training_failed'][:,0].tolist() == [False,True,False]
    assert out['evaluation_observed'][:,0].tolist() == [True,False,True]
    assert out['failure_step'].tolist() == [-1,4,-1]
    assert out['trajectory_states'][2,0,0] == 2  # first stream, correct seed


def test_runner_merges_timing_and_preserves_seed_batch_identity(tmp_path):
    cfg = small_config('ppo-lg')
    path = rollouts.run('ppo-lg','nlqr_energy',gamma=.5,n_seeds=3,workers=1,seed_batch_size=2,
        overrides=asdict(cfg),out_dir=tmp_path/'run',device='cpu')
    a,m = rollouts.load(path)
    assert a['seed_batch_index'].tolist() == [0,0,1]
    assert (a['experiment_elapsed_seconds']>=a['batch_elapsed_seconds']).all()
    assert m['measurement_protocol']['success_thresholds'] == [.01,.05,.1]
    assert m['precision'] == 'float64'
    assert 'checkpoint_clock_seconds' not in a
    assert (path/'batches/00001/arrays.npz').exists()


def test_diagnostic_charts_and_equal_problem_weighting(tmp_path):
    curve = LearningCurves(np.array([0,4,8]),np.array([[1,.05,.01],[1,.5,1]]),name='ppo-nn')
    a = dict(seeds=np.array([3,7]),steps=curve.steps,batch_elapsed_seconds=np.array([[1,2,3],[2,3,4]]),
        training_failed=np.array([[False]*3,[False,True,True]]),
        measured_evaluation_diverged=np.array([[False]*3,[False,True,True]]),evaluation_observed=np.ones((2,3),bool),
        evaluation_cost=np.array([[2,1.1,1.01],[2,np.inf,np.inf]]),
        trajectory_states=np.zeros((2,64,2)),trajectory_actions=np.zeros((2,64,1)),trajectory_checkpoint=np.array([8,4]))
    meta = dict(J_star=1,wall_seconds=8)
    saved = []
    def save(fig,stem,caption):
        saved.append(stem)
        plt.close(fig)
    info = benchmark_diagnostics([(curve,a,meta)],save,8)
    assert {'final_gap_ecdf','success_rates','training_failures','evaluation_divergence',
            'gap_vs_time','run_wall_time','evaluation_cost','ppo-nn_trajectories_01'} <= set(saved)
    assert info['algorithms']['ppo-nn']['success_rates']['0.01'] == .5
    assert not info['unavailable']
    # Unequal seed counts must not change the equal-problem aggregate.
    reports = [dict(problem_id='p1/all',diagnostics=info),
               dict(problem_id='p2/all',diagnostics=dict(common_budget=8,algorithms={
                   'ppo-nn':dict(comparison_mean_gap=.2)}))]
    suite_overview(reports,tmp_path)
    overview = json.loads((tmp_path/'overview.json').read_text())
    assert overview['all']['equal_problem_mean'][0] == pytest.approx((.505+.2)/2)
