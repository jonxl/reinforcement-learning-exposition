"""Shared optimizers agree with independent reference Adam runs per seed."""

import numpy as np
import os
import pytest
import torch

from algos.td_mpc2 import LQLearner
from utils.optim import NumpyAdam, TorchAdam, _adam_tensors


@pytest.mark.parametrize('device', ['cpu', pytest.param('cuda:0', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='requires GPU'))])
@pytest.mark.parametrize('dtype', [torch.float32, torch.float64])
def test_selected_backend_matches_eager_masked_state(device, dtype):
    generator = torch.Generator().manual_seed(42)
    initial = [torch.randn(shape, generator=generator, dtype=dtype).to(device)
               for shape in ((3, 4, 5), (3, 5))]
    eager = TorchAdam([p.clone().requires_grad_() for p in initial], .003)
    eager._tensor_update = _adam_tensors  # Test-only unfused reference.
    compiled = TorchAdam([p.clone().requires_grad_() for p in initial], .003)
    for selected in ([True, True, True], [True, False, True], [False]*3,
                     [False, True, True], [True]*3):
        mask = torch.tensor(selected, device=device)
        grads = [torch.randn(p.shape, generator=generator, dtype=dtype).to(device) for p in initial]
        for g in grads:
            g[~mask] = torch.nan
        frozen = [[p.detach().clone() for p in group]
                  for group in (compiled.params, compiled.m, compiled.v)]
        counts = compiled.t.clone()
        eager.step(grads, mask)
        compiled.step(grads, mask)
        torch.testing.assert_close(eager.t, compiled.t, rtol=0, atol=0)
        torch.testing.assert_close(compiled.t[~mask], counts[~mask], rtol=0, atol=0)
        for old, expected, actual in zip(frozen, (eager.params, eager.m, eager.v),
                                        (compiled.params, compiled.m, compiled.v)):
            for before, a, b in zip(old, expected, actual):
                torch.testing.assert_close(a, b, rtol=2e-5 if dtype == torch.float32 else 1e-12,
                                           atol=1e-7 if dtype == torch.float32 else 1e-14)
                torch.testing.assert_close(before[~mask], b[~mask], rtol=0, atol=0)


def test_backend_is_selected_by_platform_not_environment(monkeypatch):
    monkeypatch.setenv('RL_ADAM_BACKEND', 'eager')  # Obsolete setting has no effect.
    optimizer = TorchAdam([torch.ones(2, 3)], .001)
    assert (optimizer._tensor_update is _adam_tensors) == (os.name == 'nt')


@pytest.mark.parametrize('maximize', [False, True])
def test_numpy_matches_reference_and_freezes_failed_seed(maximize):
    initial = np.arange(12, dtype=float).reshape(2, 2, 3) / 10
    params = {'w': initial.copy()}
    optimizer = NumpyAdam(params, .03, b1=.8, b2=.95, maximize=maximize)
    references = [torch.tensor(p, requires_grad=True) for p in initial]
    reference_opts = [torch.optim.Adam([p], lr=.03, betas=(.8, .95), maximize=maximize)
                      for p in references]
    rng = np.random.default_rng(42)
    for i in range(6):
        grads = rng.normal(size=initial.shape)
        mask = np.array([True, i < 2])  # structured algorithms permanently mask failures
        grads[~mask] = np.nan
        optimizer.step(params, {'w': grads}, mask)
        for seed, (p, reference) in enumerate(zip(references, reference_opts)):
            if mask[seed]:
                p.grad = torch.tensor(grads[seed])
                reference.step()
            np.testing.assert_allclose(params['w'][seed], p.detach().numpy(), atol=1e-14, rtol=1e-12)
            # PyTorch negates gradients for maximize; our NumPy state keeps raw gradients.
            expected_m = reference.state[p]['exp_avg'].numpy() * (-1 if maximize else 1)
            np.testing.assert_allclose(optimizer.m['w'][seed], expected_m, atol=1e-14)
            np.testing.assert_allclose(optimizer.v['w'][seed], reference.state[p]['exp_avg_sq'].numpy(), atol=1e-14)


def test_torch_matches_reference_with_pauses_and_nonfinite_masked_gradients():
    params = [torch.ones((2, 3), dtype=torch.float64, requires_grad=True)]
    optimizer = TorchAdam(params, .02, b1=.8, b2=.95)
    references = [torch.ones(3, dtype=torch.float64, requires_grad=True) for _ in range(2)]
    reference_opts = [torch.optim.Adam([p], lr=.02, betas=(.8, .95)) for p in references]
    rng = np.random.default_rng(17)
    for selected in ([True, True], [True, False], [False, False], [False, True], [True, True]):
        grads = torch.tensor(rng.normal(size=(2, 3)), dtype=torch.float64)
        mask = torch.tensor(selected)
        grads[~mask] = torch.nan
        optimizer.step([grads], mask)
        for seed, (p, reference) in enumerate(zip(references, reference_opts)):
            if selected[seed]:
                p.grad = grads[seed].clone()
                reference.step()
            torch.testing.assert_close(params[0][seed], p, atol=1e-14, rtol=1e-12)
            torch.testing.assert_close(optimizer.m[0][seed], reference.state[p]['exp_avg'])
            torch.testing.assert_close(optimizer.v[0][seed], reference.state[p]['exp_avg_sq'])
            assert optimizer.t[seed].item() == reference.state[p]['step'].item()


def test_structured_tdmpc_groups_match_historical_updates_and_expose_live_state():
    learner = LQLearner([3, 7])
    params = learner.p.copy()
    m, v = np.zeros_like(params), np.zeros_like(params)
    counts = [0, 0]
    rng = np.random.default_rng(9)
    for actor in (False, False, True, False, True):
        grads = rng.normal(size=params.shape) * 30
        sl = slice(14, 16) if actor else slice(0, 14)
        counts[int(actor)] += 1
        g = grads[:, sl].copy()
        g *= np.minimum(1, 20 / (np.linalg.norm(g, axis=1) + 1e-12))[:, None]
        m[:, sl] = .9 * m[:, sl] + .1 * g
        v[:, sl] = .999 * v[:, sl] + .001 * g * g
        t = counts[int(actor)]
        params[:, sl] -= learner.cfg.lr * (m[:, sl] / (1 - .9**t)) / (
            np.sqrt(v[:, sl] / (1 - .999**t)) + 1e-8)
        learner._step(grads, actor=actor)
        np.testing.assert_allclose(learner.p, params, atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose(learner.m, m, atol=1e-14, rtol=1e-12)
        np.testing.assert_allclose(learner.v, v, atol=1e-14, rtol=1e-12)
        assert learner.t == counts
    # Failure handling resets these arrays; both optimizer groups must see it.
    learner.m[1] = 0
    learner.v[1] = 0
    for opt in learner.optimizers:
        assert not opt.m['p'][1].any()
        assert not opt.v['p'][1].any()
