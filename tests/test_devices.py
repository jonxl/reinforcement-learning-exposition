from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from threading import Barrier

import numpy as np
import pytest
import torch

from algos import ppo, td_mpc2
from main import build_parser
from utils import envs, rollouts, gpu
from utils.gpu import select_devices


def assert_run_results_equal(a, b, *, rtol, atol):
    assert a.keys() == b.keys()
    for key in a:
        if key.endswith('_seconds'):
            for result in (a, b):
                assert np.isfinite(result[key]).all()
                assert (result[key] >= 0).all()
                assert (np.diff(result[key], axis=1) >= 0).all()
        elif key == 'seed_batch_index':
            continue  # Scheduling can partition the same seeds differently.
        elif a[key].dtype.kind in 'US':
            np.testing.assert_array_equal(a[key], b[key])
        else:
            np.testing.assert_allclose(a[key], b[key], rtol=rtol, atol=atol, equal_nan=True)


def test_flags_and_cuda_discovery(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"test GPU {i}")
    monkeypatch.setattr(gpu, '_probe_cuda', lambda device: None)
    parser = build_parser()
    for command in (['run','--algo','ppo-nn'], ['crude'], ['suite'], ['matched-lq']):
        assert parser.parse_args(command+['--gpu']).device == 'gpu'
        assert parser.parse_args(command+['--cpu']).device == 'cpu'
        assert parser.parse_args(command+['--workers-per-gpu','2']).workers_per_gpu == 2
        with pytest.raises(SystemExit): parser.parse_args(command+['--cpu','--gpu'])
    monkeypatch.setattr(torch.cuda,'is_available',lambda: False)
    with pytest.warns(RuntimeWarning,match='falling back'):
        assert select_devices('gpu', supports_gpu=True, label='ppo-nn') == ['cpu']
    monkeypatch.setattr(torch.cuda,'is_available',lambda: True)
    monkeypatch.setattr(torch.cuda,'device_count',lambda: 2)
    assert select_devices('gpu', supports_gpu=True, label='ppo-nn') == ['cuda:0','cuda:1']
    assert select_devices('gpu', supports_gpu=False, label='ppo-lg') == ['cpu']
    assert select_devices('cpu', supports_gpu=True, label='ppo-nn') == ['cpu']


def test_unusable_cuda_falls_back(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"test GPU {i}")
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    def fail(device):
        raise RuntimeError('no kernel image is available')
    monkeypatch.setattr(gpu, '_probe_cuda', fail)
    with pytest.warns(RuntimeWarning) as caught:
        assert select_devices('gpu', supports_gpu=True, label='ppo-nn') == ['cpu']
    assert any('falling back to CPU' in str(w.message) for w in caught)


def test_usable_gpu_retained_when_another_fails(monkeypatch):
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda i: f"test GPU {i}")
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    def probe(device):
        if device == 'cuda:0':
            raise RuntimeError('driver error')
    monkeypatch.setattr(gpu, '_probe_cuda', probe)
    with pytest.warns(RuntimeWarning, match='skipping device'):
        assert select_devices('gpu', supports_gpu=True, label='ppo-nn') == ['cuda:1']


def test_gpu_queue_preserves_order_and_assigns_devices(monkeypatch):
    monkeypatch.setattr(rollouts,'ProcessPoolExecutor',lambda **kw: ThreadPoolExecutor(max_workers=1))
    monkeypatch.setattr(rollouts,'_run_chunk',lambda a,p,g,params,chunk,cfg: (chunk.tolist(),cfg.device))
    chunks=[np.array([i]) for i in range(7)]
    parts=rollouts._device_batches('ppo-nn','lqr',.5,{},chunks,ppo.NNConfig(),['cuda:0','cuda:1'])
    assert [p[0] for p in parts] == [[i] for i in range(7)]
    assert {p[1] for p in parts} == {'cuda:0','cuda:1'}


def test_fallback_batches_match_cpu_run(tmp_path,monkeypatch):
    monkeypatch.setattr(torch.cuda,'is_available',lambda: False)
    overrides=dict(total_steps=16,horizon=8,n_envs=2,epochs=1,minibatch_size=4,n_checkpoints=1,eval_horizon=64)
    cpu=rollouts.run('ppo-nn',n_seeds=3,workers=1,gamma=.5,overrides=overrides,out_dir=tmp_path/'cpu')
    with pytest.warns(RuntimeWarning,match='falling back'):
        gpu=rollouts.run('ppo-nn',n_seeds=3,workers=1,gamma=.5,overrides=overrides,out_dir=tmp_path/'gpu',device='gpu',seed_batch_size=2)
    a,_=rollouts.load(cpu); b,meta=rollouts.load(gpu)
    assert_run_results_equal(a,b,rtol=1e-12,atol=1e-12)
    assert {k:v for k,v in meta['execution'].items() if k != 'device_names'} == dict(
        requested='gpu',devices=['cpu'],seed_batch_size=2,batches=2)
    assert set(meta['execution']['device_names']) == {'cpu'}


def test_two_workers_share_one_gpu_concurrently(monkeypatch):
    barrier = Barrier(2, timeout=5)
    monkeypatch.setattr(rollouts, 'ProcessPoolExecutor', lambda **kw: ThreadPoolExecutor(max_workers=1))
    def run_chunk(a, p, g, params, chunk, cfg):
        barrier.wait()  # fails if the scheduler only runs one job at a time
        return chunk.tolist(), cfg.device
    monkeypatch.setattr(rollouts, '_run_chunk', run_chunk)
    chunks = [np.array([i]) for i in range(4)]
    parts = rollouts._device_batches('ppo-nn', 'lqr', .5, {}, chunks, ppo.NNConfig(),
                                 ['cuda:0'], workers_per_gpu=2)
    assert parts == [([i], 'cuda:0') for i in range(4)]


@pytest.mark.skipif(not torch.cuda.is_available(), reason='requires CUDA hardware')
@pytest.mark.parametrize('algorithm', ['ppo-nn', 'td-mpc2-nn'])
def test_cuda_multiworker_matches_singleworker(tmp_path, algorithm):
    overrides = dict(total_steps=16, horizon=8, n_envs=2, epochs=1,
                     minibatch_size=4, n_checkpoints=1, eval_horizon=64)
    if algorithm == 'td-mpc2-nn':
        overrides = dict(hidden_size=8, latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False, num_critics=2, num_bins=21,
            total_steps=8, horizon=2, warmup=4, update_every=2, episode_length=8, batch_size=2,
            candidates=4, elites=2, prior_candidates=1, iterations=1,
            n_checkpoints=1, eval_horizon=64, eval_streams=1)
    runs = []
    for workers in (1, 2):
        path = rollouts.run(algorithm, n_seeds=4, gamma=.5, overrides=overrides,
                            out_dir=tmp_path/str(workers), device='gpu',
                            seed_batch_size=2, workers_per_gpu=workers)
        runs.append(rollouts.load(path))
    assert_run_results_equal(runs[0][0], runs[1][0], rtol=1e-7, atol=1e-8)
    assert runs[1][1]['workers'] == min(2, 2 * len(runs[1][1]['execution']['devices']))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='requires CUDA hardware')
def test_cuda_neural_backends():
    problem=envs.make_problem('lqr',gamma=.5)
    cfg=ppo.NNConfig(total_steps=16,horizon=8,n_envs=2,epochs=1,minibatch_size=4,n_checkpoints=1,eval_horizon=64,
                     precision='float64')
    cpu=ppo.train_nn(problem,np.array([3,7]),cfg)
    gpu=ppo.train_nn(problem,np.array([3,7]),replace(cfg,device='cuda:0'))
    np.testing.assert_allclose(cpu['gaps'],gpu['gaps'],rtol=1e-7,atol=1e-8)
    cfg=td_mpc2.NNConfig(device='cuda:0',hidden_size=8,latent_dim=4, encoder_dim=8, simnorm_dim=4, pretrain=False,num_critics=2,num_bins=21,
        total_steps=8,horizon=2,warmup=4,update_every=2,episode_length=8,batch_size=2,
        candidates=4,elites=2,prior_candidates=1,iterations=1,n_checkpoints=1,eval_horizon=64,eval_streams=1)
    result=td_mpc2.train_nn(problem,[3],cfg)
    assert result['updates'][0,-1] == 3
    assert np.isfinite(result['model_parameters']).all()


def test_rocm_uses_shared_cuda_seed_scheduler(monkeypatch):
    monkeypatch.setattr(torch.version, 'hip', '7.2')
    monkeypatch.setattr(torch.version, 'cuda', None)
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 2)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: f'AMD test GPU {i}')
    probed = []
    monkeypatch.setattr(gpu, '_probe_cuda', probed.append)
    for algorithm in ('ppo-nn', 'td3-nn', 'td-mpc2-nn', 'ddpg-nn'):
        assert select_devices('auto', label=algorithm) == ['cuda:0', 'cuda:1']
    assert probed == ['cuda:0', 'cuda:1'] * 4
    assert rollouts.provenance()['torch_backend'] == 'rocm'
    assert rollouts.provenance()['hip_runtime'] == '7.2'


def test_auto_defaults_and_cpu_without_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    parser = build_parser()
    for command in (['run', '--algo', 'td3-nn'], ['crude'], ['suite'], ['matched-lq']):
        assert parser.parse_args(command).device == 'auto'
        assert parser.parse_args(command + ['--auto']).device == 'auto'
        with pytest.raises(SystemExit):
            parser.parse_args(command + ['--auto', '--cpu'])
    assert select_devices('auto', supports_gpu=True, label='td3-nn') == ['cpu']


def test_diagnostics_expose_probe_failure(monkeypatch):
    monkeypatch.setattr(torch.version, 'hip', '7.2')
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    monkeypatch.setattr(torch.cuda, 'device_count', lambda: 1)
    monkeypatch.setattr(torch.cuda, 'get_device_name', lambda i: 'unsupported AMD GPU')
    def fail(device):
        raise RuntimeError('unsupported architecture')
    monkeypatch.setattr(gpu, '_probe_cuda', fail)
    info = gpu.device_inventory()
    assert info['devices'] == [dict(device='cuda:0', name='unsupported AMD GPU',
                                    usable=False, error='unsupported architecture')]
    with pytest.warns(RuntimeWarning):
        assert select_devices('auto', supports_gpu=True, label='td3-nn') == ['cpu']


def test_probe_exercises_forward_and_backward(monkeypatch):
    synchronized = []
    monkeypatch.setattr(torch.cuda, 'synchronize', synchronized.append)
    gpu._probe_cuda('cpu')  # exercise real batched kernels without requiring a GPU
    assert synchronized == ['cpu']
