"""The nonlinear benchmark, the problem registry and the scoring shared by the algorithms."""

from scipy.optimize import minimize_scalar
import numpy as np
import pytest

from algos import monte_carlo as mc, ppo
from utils import envs, seeds, rollouts

NLQR = [lambda **kw: envs.nlqr(**kw), lambda **kw: envs.scalar_nlqr(**kw)]


@pytest.mark.parametrize("gamma", [0.9, 0.99, 1.0])
def test_constructed_system_has_the_requested_diagonal_riccati_matrix(gamma):
    A, B = envs.diagonal_riccati_system(2.0, 1.5, 0.5, b=1.0, gamma=gamma)
    P, _ = envs.solve_discounted_riccati(A, B, np.eye(2), 1.0, gamma)
    assert P == pytest.approx(np.diag([2.0, 1.5]), abs=1e-9)


def test_default_instance_is_open_loop_stable_with_J_star_3_5():
    prob = envs.nlqr(0.99)
    assert envs.spectral_radius(prob.linear.A) < 1.0
    assert prob.J_star == pytest.approx(3.5)


@pytest.mark.parametrize("make", NLQR)
@pytest.mark.parametrize("k", [0.0, 1.0, 2.0, 5.0])
def test_value_function_satisfies_the_bellman_equation(make, k):
    """V(x) = min_u [c(x, u) + gamma V(f(x, u))] with V = x'Px, and the minimum is at u*(x)."""
    prob = make(gamma=0.99, k=k)
    rng = np.random.default_rng(0)

    def q(x, u):
        x, u = x[None, :], np.array([[u]])
        nxt = prob.dynamics(x, u)[0]
        return prob.stage_cost(x, u)[0] + prob.gamma * nxt @ prob.P @ nxt

    for x in rng.uniform(-3.0, 3.0, size=(25, prob.n_state)):
        best = minimize_scalar(lambda u: q(x, u), bounds=(-50.0, 50.0), method="bounded", options={"xatol": 1e-12})
        assert best.fun == pytest.approx(x @ prob.P @ x, rel=1e-9, abs=1e-12)
        assert q(x, prob.optimal_policy(x[None, :])[0, 0]) == pytest.approx(x @ prob.P @ x, rel=1e-12, abs=1e-12)


@pytest.mark.parametrize("make", NLQR)
def test_optimal_policy_attains_J_star_and_linear_gain_does_not(make):
    prob = make(gamma=0.99, k=2.0)
    ev = envs.Env(prob, 1).evaluate(prob.optimal_policy)
    assert ev["J"][0] == pytest.approx(prob.J_star, rel=1e-10)
    gaps, unstable = envs.score_gains(prob, prob.K_star[None])
    assert 1e-3 < gaps[0] < 0.1 and not unstable[0]  # the LQR gain of the linearization is suboptimal


@pytest.mark.parametrize("make", NLQR)
def test_k_zero_is_the_linear_problem(make):
    prob = make(gamma=0.99, k=0.0)
    rng = np.random.default_rng(1)
    x, u = rng.normal(size=(7, prob.n_state)), rng.normal(size=(7, 1))
    assert prob.dynamics(x, u) == pytest.approx(prob.linear.dynamics(x, u))
    assert prob.optimal_policy(x) == pytest.approx(prob.linear.optimal_policy(x))
    gaps, _ = envs.score_gains(prob, prob.K_star[None])
    assert gaps[0] == pytest.approx(0.0, abs=1e-9)


def test_construction_rejects_problems_it_does_not_cover():
    with pytest.raises(ValueError):  # LQI: the control enters the first state, not the last
        envs.NLQRProblem(envs.scalar_lqi(0.99).augmented)
    coupled = envs.LQRProblem(A=[[0.5, 0.3], [0.2, 0.4]], B=[[0.0], [1.0]], Q=np.eye(2), R=1.0, gamma=0.99, x0=[1, 1])
    with pytest.raises(ValueError):  # a generic system: P is not diagonal
        envs.NLQRProblem(coupled)


# -- registry and scoring ---------------------------------------------------------------------------


@pytest.mark.parametrize("name", sorted(envs.PROBLEMS))
def test_every_registered_problem_builds_and_its_optimal_policy_attains_J_star(name):
    prob = envs.make_problem(name, gamma=0.99)
    ev = envs.Env(prob, 2).evaluate(prob.optimal_policy)
    assert ev["J"] == pytest.approx([prob.J_star] * 2, rel=1e-9)


def test_unknown_problem_is_an_error():
    with pytest.raises(KeyError):
        envs.make_problem("pendulum")


def test_rollout_scoring_agrees_with_exact_scoring_on_a_linear_problem():
    prob = envs.make_problem("lqi", 0.99)
    K = prob.K_star[None] + np.array([[[0.0, 0.0]], [[0.1, -0.05]], [[-0.2, 0.1]]])
    exact, _ = envs.score_gains(prob, K)
    ev = envs.Env(prob, 3).evaluate(lambda x: -np.einsum("en,ejn->ej", x, K))
    assert envs.gap(ev["J"], prob.J_star) == pytest.approx(exact, abs=1e-9)


@pytest.mark.parametrize("algo, cfg", [
    ("ppo", {"total_steps": 4_000, "n_checkpoints": 2, "eval_horizon": 500}),
    ("ppo_linear", {"total_steps": 4_000, "n_checkpoints": 2, "eval_horizon": 500}),
    ("monte_carlo", {"total_steps": 2_000, "horizon": 100, "n_checkpoints": 2, "eval_horizon": 500, "n_bins": 11}),
])
def test_both_algorithms_run_on_the_nonlinear_problem_and_the_run_is_rebuildable(tmp_path, algo, cfg):
    out = rollouts.run(algo, "nlqr", n_seeds=2, master_seed=3, workers=1, overrides=cfg,
                       out_dir=tmp_path / "run", problem_params={"k": 3.0})
    arrays, meta = rollouts.load(out)
    curves = rollouts.to_curves(arrays, meta)
    assert curves.gaps.shape == (2, len(arrays["steps"]))
    assert meta["problem_params"] == {"k": 3.0} and meta["curvature"] is None
    rebuilt = rollouts.problem_of(meta)
    assert isinstance(rebuilt, envs.NLQRProblem) and rebuilt.k == 3.0
    assert rebuilt.J_star == pytest.approx(meta["J_star"])


def test_ppo_seed_result_independent_of_batch_on_the_nonlinear_problem():
    prob = envs.nlqr(0.99)
    cfg = ppo.LGConfig(total_steps=2 * 250 * 8, n_checkpoints=2, eval_horizon=500)
    s = seeds.draw_seeds(3, master_seed=4)
    together = ppo.train_lg(prob, s, cfg)
    alone = ppo.train_lg(prob, s[2:3], cfg)
    assert together["gaps"][2] == pytest.approx(alone["gaps"][0])


def test_mixed_problem_gives_every_seed_its_own_problem():
    a, b = envs.nlqr(0.99, k=1.0), envs.nlqr(0.99, k=3.0, x0=[0.5, 1.0])
    mixed = envs.MixedProblem([a, b], [0, 1, 1])
    rng = np.random.default_rng(0)
    x, u = rng.normal(size=(6, 2)), rng.normal(size=(6, 1))  # 2 rows per seed, seed-major
    rows = {0: [0, 1], 1: [2, 3, 4, 5]}
    for i, p in enumerate((a, b)):
        assert np.array_equal(mixed.dynamics(x, u)[rows[i]], p.dynamics(x[rows[i]], u[rows[i]]))
        assert np.array_equal(mixed.stage_cost(x, u)[rows[i]], p.stage_cost(x[rows[i]], u[rows[i]]))
    assert np.array_equal(envs.initial_states(mixed, 6), np.stack([a.x0, a.x0, b.x0, b.x0, b.x0, b.x0]))
    assert np.array_equal(mixed.J_star, [a.J_star, b.J_star, b.J_star])
    K = a.K_star[None] + rng.normal(scale=0.05, size=(3, 1, 2))
    gaps, _ = envs.score_gains(mixed, K, 500)
    assert gaps[0] == envs.score_gains(a, K[:1], 500)[0][0]
    assert np.array_equal(gaps[1:], envs.score_gains(b, K[1:], 500)[0])
    some, _ = envs.score_gains(mixed, K[[0, 2]], 500, seed_indices=[0, 2])
    assert np.array_equal(some, gaps[[0, 2]])
    with pytest.raises(ValueError):
        envs.MixedProblem([a, envs.scalar_nlqr(0.99)], [0, 1])


def test_ppo_seeds_of_mixed_problems_train_as_if_alone():
    a, b = envs.nlqr(0.99, k=1.0), envs.nlqr(0.99, k=3.0)
    cfg = ppo.LGConfig(total_steps=2 * 250 * 8, n_checkpoints=2, eval_horizon=500)
    s = seeds.draw_seeds(4, master_seed=4)
    mixed = ppo.train_lg(envs.MixedProblem([a, b], [0, 0, 1, 1]), s, cfg)
    for p, part in ((a, slice(0, 2)), (b, slice(2, 4))):
        alone = ppo.train_lg(p, s[part], cfg)
        assert np.array_equal(mixed["gaps"][part], alone["gaps"])
        assert np.array_equal(mixed["gains"][part], alone["gains"])


@pytest.mark.parametrize("name", ["sac-nn", "ddpg-nn", "td-mpc2-nn"])
def test_neural_seeds_of_mixed_problems_train_as_if_alone(name):
    from algos import ddpg, sac, td_mpc2
    from utils.scheduling import POOLED
    assert name in POOLED
    train, cfg = {
        "sac-nn": (sac.train_nn, sac.NNConfig(hidden_sizes=(8, 8), total_steps=12, warmup=2, batch_size=4,
                                              episode_length=4, n_checkpoints=2, eval_horizon=64)),
        "ddpg-nn": (ddpg.train_nn, ddpg.NNConfig(hidden_sizes=(8, 8), total_steps=120, batch_size=8,
                                                 episode_length=50, n_checkpoints=2, eval_horizon=64)),
        # Two evaluation streams per seed: rows are (seed, stream), seed-major, as MixedProblem needs.
        "td-mpc2-nn": (td_mpc2.train_nn, td_mpc2.NNConfig(
            hidden_size=8, latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False, num_critics=2, num_bins=21,
            horizon=2, candidates=4, elites=2, prior_candidates=1, iterations=1, batch_size=2, warmup=4,
            update_every=2, episode_length=8, total_steps=16, n_checkpoints=2, eval_horizon=64, eval_streams=2)),
    }[name]
    a, b = envs.nlqr(0.99, k=1.0), envs.nlqr(0.99, k=3.0, x0=[0.5, 1.0])
    s = seeds.draw_seeds(4, master_seed=4)
    mixed = train(envs.MixedProblem([a, b], [0, 0, 1, 1]), s, cfg)
    for p, part in ((a, slice(0, 2)), (b, slice(2, 4))):
        alone = train(p, s[part], cfg)
        for key in ("gaps", "final_abs_state") if name == "td-mpc2-nn" else ("gaps", "gains", "unstable"):
            # Batched matmul over a different seed count may round 1 ulp apart (see test_ddpg_nn).
            np.testing.assert_allclose(mixed[key][part], alone[key], rtol=1e-7, atol=1e-10, err_msg=key)


def test_monte_carlo_table_handles_two_states():
    prob = envs.nlqr(0.99)
    cfg = mc.Config(total_steps=2_000, horizon=100, n_checkpoints=1, eval_horizon=300, n_bins=11)
    out = mc.train(prob, seeds.draw_seeds(2, master_seed=1), cfg)
    assert out["n_cells"] == 11**2 and np.all((out["gaps"] >= -1e-9) & (out["gaps"] <= 1.0))
