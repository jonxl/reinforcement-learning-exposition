"""TD3 with a linear actor and quadratic twin critics: gradients, exact critics, replay, schedule, seeds."""

import json

import numpy as np
import pytest

from algos import td3
from algos.families import TD3, TD3LG
from algos.td_mpc2 import features as td_mpc2_features
from utils import envs, seeds, rollouts
from utils.benchmarks import run_matched
from utils.graphs import color, label


def _exact_critic(problem: envs.LQRProblem, K: np.ndarray) -> np.ndarray:
    """w of the exact reward action value -Q^K(x, u) = -(x'Qx + u'Ru + gamma (Ax+Bu)'P_K(Ax+Bu)), shape (p,)."""
    A, Bm, Q, R, g = problem.A, problem.B, problem.Q, problem.R, problem.gamma
    P = envs.gain_cost_matrix(A, Bm, Q, R, K, g)
    H = np.block([[Q + g * A.T @ P @ A, g * A.T @ P @ Bm], [g * Bm.T @ P @ A, R + g * Bm.T @ P @ Bm]])
    k, l = np.triu_indices(H.shape[0])
    return np.concatenate([-H[k, l], [0.0]])  # off-diagonal features are doubled, so their weight is H_kl


def _random_case(n, m, M=3, b=40, seed=0):
    rng = np.random.default_rng(seed)
    p = td3.n_features(n, m)
    return (rng.normal(size=(M, m, n)), rng.normal(size=(M, 2, p)), rng.normal(size=(M, b, n)) * 1.5,
            rng.normal(size=(M, b, m)), rng.normal(size=(M, b)))


@pytest.mark.parametrize("n,m", [(1, 1), (2, 1), (2, 2)])
def test_features_are_the_symmetric_quadratic_form(n, m):
    _, w, x, u, _ = _random_case(n, m)
    z = np.concatenate([x, u], axis=-1)
    W = td3.symmetric(w, n + m)
    direct = np.einsum("mbi,mcij,mbj->mcb", z, W, z) + w[:, :, -1:]
    assert td3.q_values(w, x, u) == pytest.approx(direct, rel=1e-12)
    np.testing.assert_array_equal(W, W.swapaxes(-1, -2))


def test_scalar_features_match_td_mpc2_lg():
    x, u = np.array([[[0.7], [-1.3]]]), np.array([[[0.4], [2.0]]])
    assert td3.features(x, u) == pytest.approx(td_mpc2_features(x[..., 0], u[..., 0]))


@pytest.mark.parametrize("n,m", [(1, 1), (2, 1), (2, 2)])
def test_critic_gradient_matches_finite_differences(n, m):
    _, w, x, u, y = _random_case(n, m)
    phi = td3.features(x, u)
    _, grad = td3.critic_loss_and_grad(w, phi, y)
    h, num = 1e-6, np.zeros_like(w)
    for idx in np.ndindex(*w.shape[1:]):
        for s in (+1, -1):
            v = w.copy()
            v[(slice(None),) + idx] += s * h
            num[(slice(None),) + idx] += s * td3.critic_loss_and_grad(v, phi, y)[0] / (2 * h)
    assert grad == pytest.approx(num, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("n,m,bound", [(1, 1, None), (1, 1, 2.0), (2, 1, 1.0), (2, 2, 1.5)])
def test_actor_gradient_matches_finite_differences(n, m, bound):
    K, w, x, _, _ = _random_case(n, m)
    w1 = w[:, 0]

    def objective(K):
        a = td3.actions(K, x)
        if bound is not None:
            a = np.clip(a, -bound, bound)
        return td3.q_values(w1[:, None], x, a)[:, 0].mean(axis=1)

    if bound is not None:  # the case must exercise both saturated and free samples
        saturated = np.abs(td3.actions(K, x)) >= bound
        assert saturated.any() and (~saturated).any()
    grad = td3.actor_grad(K, w1, x, bound)
    h, num = 1e-7, np.zeros_like(K)
    for idx in np.ndindex(*K.shape[1:]):
        for s in (+1, -1):
            L = K.copy()
            L[(slice(None),) + idx] += s * h
            num[(slice(None),) + idx] += s * objective(L) / (2 * h)
    assert grad == pytest.approx(num, rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("make", [lambda: envs.scalar_lqr(0.99), lambda: envs.scalar_lqi(0.99).augmented])
def test_exact_critic_is_a_td_fixed_point_and_greedy_at_the_optimum(make):
    problem = make()
    n, m = problem.n_state, problem.n_control
    rng = np.random.default_rng(3)
    K = np.broadcast_to(problem.K_star, (2, m, n)).copy()
    w = np.broadcast_to(_exact_critic(problem, problem.K_star), (2, 2, td3.n_features(n, m))).copy()
    x, u = rng.normal(size=(2, 30, n)), rng.normal(size=(2, 30, m))
    xf, uf = x.reshape(-1, n), u.reshape(-1, m)
    r = -problem.stage_cost(xf, uf).reshape(2, 30)
    x_next = problem.dynamics(xf, uf).reshape(2, 30, n)
    y = td3.td_target(r, x_next, np.zeros((2, 30, m)), K, w, problem.gamma, None)
    assert y == pytest.approx(td3.q_values(w, x, u)[:, 0], rel=1e-9)
    assert td3.actor_grad(K, w[:, 0], x, None) == pytest.approx(0.0, abs=1e-9)
    assert td3.critic_gain(w[:, 0], n, m) == pytest.approx(K, rel=1e-9)


def test_exact_critic_of_a_worse_gain_moves_the_actor_towards_the_optimum():
    problem = envs.scalar_lqr(0.99)
    K = np.array([[[0.2]]])
    w = _exact_critic(problem, K[0])[None, :]
    x = np.linspace(-2, 2, 41)[None, :, None]
    assert td3.actor_grad(K, w, x, None)[0, 0, 0] > 0  # K* = 0.615 > 0.2: ascent raises K
    assert td3.critic_gain(w, 1, 1)[0, 0, 0] > K[0, 0, 0]  # policy improvement step


def test_critic_gain_is_nan_where_undefined():
    w = np.zeros((2, td3.n_features(1, 1)))
    w[1] = [-1.0, -0.3, -2.0, 0.0]
    gain = td3.critic_gain(w, 1, 1)
    assert np.isnan(gain[0]).all() and gain[1, 0, 0] == pytest.approx(0.15)


def test_replay_samples_whole_transitions_and_never_crosses_a_reset():
    L, M = 5, 2
    replay = td3.Replay(M, 1, 1, capacity=13, episode_length=L)
    x = np.zeros((M, 1))
    for t in range(13):
        u = np.full((M, 1), float(t))
        x_next = x + 1.0
        replay.add(x, u, -u[:, 0], x_next)
        x = np.zeros((M, 1)) if (t + 1) % L == 0 else x_next
    with pytest.raises(IndexError):
        replay.add(x, u, -u[:, 0], x)
    picks = np.tile((np.arange(13) + 0.5) / 13, (M, 1))
    picks[:, -1] = np.nextafter(1.0, 0.0)  # the largest uniform still maps inside the buffer
    xb, ub, rb, xb_next = replay.sample(picks)
    t = ub[..., 0]
    np.testing.assert_array_equal(np.sort(t[0]), np.arange(13))
    np.testing.assert_array_equal(xb[..., 0], t % L)  # x restarts at 0 after every reset
    np.testing.assert_array_equal(xb_next - xb, 1.0)
    np.testing.assert_array_equal(rb, -t)


@pytest.mark.parametrize("update_every,expected", [(1, 500), (16, 31)])
def test_update_schedule(update_every, expected):
    cfg = td3.LGConfig(total_steps=3000, warmup=2500, update_every=update_every, n_checkpoints=1)
    out = td3.train_lg(envs.make_problem("lqr_bounded"), np.array([5]), cfg)
    assert out["critic_updates"] == expected
    assert out["actor_updates"] == expected // cfg.policy_delay


def test_seed_result_independent_of_batch():
    cfg = td3.LGConfig(total_steps=3_500, warmup=500, episode_length=300, n_checkpoints=3)
    s = seeds.draw_seeds(3, master_seed=8)
    problem = envs.make_problem("lqr_bounded")
    together = td3.train_lg(problem, s, cfg)
    alone = td3.train_lg(problem, s[1:2], cfg)
    for key, value in together.items():
        if isinstance(value, np.ndarray) and key != "steps":
            np.testing.assert_array_equal(value[1], alone[key][0], err_msg=key)


def test_divergent_seed_is_scored_gap_one_and_stays_finite():
    cfg = td3.LGConfig(total_steps=400, warmup=0, init_gain=-5.0, n_checkpoints=2)  # x_{t+1} = 6 x_t
    with np.errstate(all="raise"):
        out = td3.train_lg(envs.scalar_lqr(0.99), np.array([1, 2]), cfg)
    assert out["diverged"][:, -1].all() and (out["gaps"][:, 1:] == 1.0).all()
    assert np.isfinite(out["critic"]).all()
    assert np.isneginf(out["training_stage_reward"][:, 1]).all()


def test_bounded_actions_respect_the_actuator():
    cfg = td3.LGConfig(total_steps=1_000, warmup=0, init_gain=50.0, n_checkpoints=1, actor_output="clip")
    out = td3.train_lg(envs.make_problem("lqr_bounded"), np.array([9]), cfg)
    # u = clip(-50 x + noise) saturates: x0 = 1 -> u = -2 -> x = -1 -> u = 2 -> ..., stage cost 1 + 4 = 5
    # (unclipped, the first action alone would cost 2500)
    assert out["training_stage_reward"][0, 1] == pytest.approx(-5.0)
    assert not out["diverged"].any()


def test_short_run_moves_gain_towards_optimum():
    problem = envs.make_problem("lqr_bounded")
    out = td3.train_lg(problem, seeds.draw_seeds(3, master_seed=0), td3.LGConfig(total_steps=20_000, n_checkpoints=2))
    K_star = problem.K_star.item()
    assert np.abs(out["gains"][:, -1, 0] - K_star).mean() < np.abs(out["gains"][:, 0, 0] - K_star).mean()
    assert out["gaps"][:, -1].mean() < out["gaps"][:, 0].mean()


def test_registered_variant_runs_through_the_common_runner(tmp_path):
    algo = rollouts.get_algo("td3-lg")
    assert isinstance(algo, TD3LG) and isinstance(algo, TD3)
    out = rollouts.run("td3-lg", "lqr_bounded", n_seeds=2, workers=1, out_dir=tmp_path / "run",
                       overrides=dict(total_steps=2_000, warmup=500, n_checkpoints=2))
    meta = json.loads((out / "meta.json").read_text())
    assert (meta["algo"], meta["algorithm_family"], meta["algorithm_variant"]) == ("td3-lg", "td3", "lg")
    assert (meta["critic_updates"], meta["actor_updates"], meta["action_bound"]) == (1_500, 750, 2.0)
    arrays, meta = rollouts.load(out)
    assert arrays["gaps"].shape == (2, 3) and arrays["critic"].shape == (2, 3, 2, 4)
    assert arrays["critic_value_x0"].shape == (2, 3, 2) and arrays["critic_gain"].shape == (2, 3, 1)
    rollouts.to_curves(arrays, meta)


def test_invalid_config_is_rejected():
    problem = envs.make_problem("lqr_bounded")
    for bad in (dict(policy_delay=0), dict(update_every=0), dict(tau=0.0), dict(batch_size=0), dict(warmup=-1)):
        with pytest.raises(ValueError):
            td3.train_lg(problem, np.array([1]), td3.LGConfig(total_steps=10, n_checkpoints=1, **bad))


def test_matched_lq_runs_td3_next_to_monte_carlo_and_reports(tmp_path):
    run_matched(tmp_path / "matched", algorithms=("monte_carlo", "td3-lg"), seeds=2, steps=4_000, checkpoints=2)
    saved = json.loads((tmp_path / "matched" / "problems.json").read_text())
    assert saved["algorithms"] == ["monte_carlo", "td3-lg"]
    seeds_by_algo = {}
    for algo in saved["algorithms"]:
        arrays, meta = rollouts.load(tmp_path / "matched" / "lqr_bounded" / algo)
        assert meta["problem"] == "lqr_bounded" and list(arrays["steps"]) == [0, 2_000, 4_000]
        seeds_by_algo[algo] = arrays["seeds"]
    np.testing.assert_array_equal(seeds_by_algo["monte_carlo"], seeds_by_algo["td3-lg"])  # same training seeds
    assert (tmp_path / "matched" / "benchmark_report").is_dir()
    assert label("td3-lg") == "TD3-LG" and color("td3-lg") not in {color(a) for a in ("monte_carlo", "ppo-nn", "ppo-lg", "td-mpc2-lg", "td-mpc2-nn")}


@pytest.mark.parametrize("n,m,bound", [(1, 1, 2.0), (2, 1, 1.0), (2, 2, 1.5)])
def test_tanh_actor_gradient_matches_finite_differences(n, m, bound):
    K, w, x, _, _ = _random_case(n, m)
    w1 = w[:, 0]

    def objective(K):
        return td3.q_values(w1[:, None], x, td3.bounded_actions(K, x, bound, "tanh"))[:, 0].mean(axis=1)

    grad = td3.actor_grad(K, w1, x, bound, "tanh")
    assert np.abs(grad).max() > 0  # unlike the clipped actor, saturated samples still pass a gradient
    h, num = 1e-7, np.zeros_like(K)
    for idx in np.ndindex(*K.shape[1:]):
        for s in (+1, -1):
            L = K.copy()
            L[(slice(None),) + idx] += s * h
            num[(slice(None),) + idx] += s * objective(L) / (2 * h)
    assert grad == pytest.approx(num, rel=1e-5, abs=1e-6)


def test_tanh_actor_is_the_default_and_stays_inside_the_bound():
    assert td3.LGConfig().actor_output == "tanh"
    K = np.array([[[0.5]]])
    x = np.linspace(-50, 50, 11).reshape(1, -1, 1)
    u = td3.bounded_actions(K, x, 2.0, "tanh")
    assert (np.abs(u) < 2.0).all()
    np.testing.assert_allclose(u, 2.0 * np.tanh(-0.5 * x / 2.0))
    np.testing.assert_allclose(td3.bounded_actions(K, x, None, "tanh"), -0.5 * x)  # unbounded: linear
    with pytest.raises(ValueError):
        td3.train_lg(envs.scalar_lqr(), np.array([1]), td3.LGConfig(actor_output="relu", total_steps=1, n_checkpoints=1))


def test_bounded_tanh_actor_is_scored_by_rollout_and_unbounded_by_exact_cost():
    cfg = td3.LGConfig(total_steps=1, warmup=1, n_checkpoints=1, init_gain=0.6)
    bounded = envs.make_problem("lqr_bounded")
    out = td3.train_lg(bounded, np.array([1]), cfg)
    policy = lambda obs: td3.bounded_actions(np.array([[[0.6]]]), obs[:, None], 2.0, "tanh")[:, 0]
    assert out["gaps"][0, 0] == pytest.approx(envs.score_policy(bounded, policy, 1, cfg.eval_horizon)["gaps"][0])
    out = td3.train_lg(envs.scalar_lqr(), np.array([1]), cfg)
    assert out["gaps"][0, 0] == pytest.approx(envs.scalar_lqr().gap(np.array([[0.6]])), rel=1e-12)
