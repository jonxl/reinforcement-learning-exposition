"""The run driver: takes (algorithm, problem, number of seeds), runs the seeds, saves the results.

An algorithm module (``algos.<name>``) only knows how to train one batch of seeds:

    train(problem: envs.Problem, seeds: np.ndarray, cfg: Config) -> dict of per-seed arrays

with arrays shaped (n_seeds, n_checkpoints, ...) and a shared ``steps`` axis. The problem comes from
the registry in ``utils.envs`` by (name, gamma, params), so any algorithm runs on any environment and
the three values saved with a run are enough to rebuild its environment. Everything about
*running* lives here: drawing evaluation seeds, splitting them into chunks, running chunks in
parallel processes (processes, not threads: the work is many small numpy calls, which the GIL
would serialize), stitching the per-seed arrays back together, and saving them with enough
metadata (seeds, config, baseline) to reproduce any figure.

Because every seed draws its random numbers from its own generator, the result of a seed does not
depend on the chunking or on the number of workers.

Also here: execution-device selection (structured NumPy algorithms stay on CPU), validated merging
of seed batches, atomic persistence and provenance.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import time
import warnings
import multiprocessing as mp
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from dataclasses import fields, replace
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
import torch

from utils import envs, seeds
from utils.learning_curves import LearningCurves
from utils.progress import RunProgress, WorkerOutput, reporting
from algos.families import VARIANTS, ALIASES, canonical_name, get_algorithm


# ================================================================================================
# Execution devices
# Execution-device selection; structured NumPy algorithms remain on CPU.
# ================================================================================================


def _probe_cuda(device):
    """Exercise allocation and float64 kernels before committing a training job."""
    x = torch.ones((2, 2), dtype=torch.float64, device=device)
    (x @ x).sum().item()
    torch.cuda.synchronize(device)


def select_devices(request, algorithm):
    if request not in ('cpu', 'gpu'):
        raise ValueError('device must be cpu or gpu')
    if request == 'cpu':
        return ['cpu']
    if 'cuda' not in get_algorithm(algorithm).devices:
        print(f'{algorithm}: CPU backend (GPU request applies to neural variants)', flush=True)
        return ['cpu']
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except (RuntimeError, AssertionError) as exc:
        warnings.warn(f'CUDA discovery failed ({exc}); falling back to CPU.', RuntimeWarning, stacklevel=2)
        return ['cpu']
    if not count:
        warnings.warn('CUDA is unavailable; falling back to CPU.', RuntimeWarning, stacklevel=2)
        return ['cpu']
    devices = []
    for i in range(count):
        device = f'cuda:{i}'
        try:
            _probe_cuda(device)
        except (RuntimeError, AssertionError) as exc:
            warnings.warn(f'{device} is unusable ({exc}); skipping device.', RuntimeWarning, stacklevel=2)
        else:
            devices.append(device)
    if not devices:
        warnings.warn('No usable CUDA devices; falling back to CPU.', RuntimeWarning, stacklevel=2)
    return devices or ['cpu']


# ================================================================================================
# Seed-batch results and persistence
# Validated seed-batch results and atomic persistence for all training backends.
# ================================================================================================


def merge_batches(parts, sizes):
    """Merge seed axes only after checking schemas, step grids and shared metadata."""
    if not parts or len(parts) != len(sizes):
        raise ValueError('Expected one result per seed batch')
    first = parts[0]
    if 'steps' not in first:
        raise ValueError('Training results require a steps axis')
    arrays = {key for key, value in first.items() if isinstance(value, np.ndarray)}
    for part, size in zip(parts, sizes):
        if part.keys() != first.keys():
            raise ValueError('Seed batches returned different result fields')
        if not np.array_equal(part['steps'], first['steps']):
            raise ValueError('Seed batches returned different checkpoint steps')
        for key in arrays - {'steps'}:
            value = part[key]
            if not isinstance(value, np.ndarray) or value.ndim < 1 or value.shape[0] != size:
                raise ValueError(f'{key}: expected leading seed axis of length {size}')
            if value.shape[1:] != first[key].shape[1:]:
                raise ValueError(f'{key}: incompatible shapes across seed batches')
        for key in first.keys() - arrays - {'failure_records'}:
            left, right = part[key], first[key]
            if key == 'config':
                # Device placement is an execution detail; different GPU slots
                # must still agree on every learning hyperparameter.
                left = {k: v for k, v in left.items() if k != 'device'}
                right = {k: v for k, v in right.items() if k != 'device'}
            if left != right:
                raise ValueError(f'{key}: inconsistent shared metadata across seed batches')
    result = {key: np.concatenate([p[key] for p in parts], axis=0) for key in arrays - {'steps'}}
    result['steps'] = first['steps']
    result.update({key: first[key] for key in first.keys() - arrays})
    if 'failure_records' in first:
        result['failure_records'] = [record for part in parts for record in part['failure_records']]
    return result


def atomic_write(path, writer):
    """Replace one artifact only after its complete contents have reached disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, prefix=f'.{path.name}.', delete=False) as stream:
            temporary = Path(stream.name)
            writer(stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def save_result(directory, arrays, metadata):
    directory = Path(directory)
    atomic_write(directory/'arrays.npz', lambda stream: np.savez_compressed(stream, **arrays))
    atomic_write(directory/'meta.json', lambda stream: stream.write(
        json.dumps(metadata, indent=2, default=float).encode('utf-8')))


def save_batch(directory, index, seeds, result, context=None):
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    metadata = {key: value for key, value in result.items() if key not in arrays}
    save_result(Path(directory)/'batches'/f'{index:05d}', dict(arrays, seeds=seeds), dict(context or {}, **metadata))


def provenance():
    """Record numerical-library versions and the source used to start this run."""
    root = Path(__file__).resolve().parent
    sources = sorted([*root.glob('algos/*.py'), *root.glob('utils/*.py'),
                      root/'rollouts.py', root/'main.py'])
    return dict(python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, torch=torch.__version__, cuda_runtime=torch.version.cuda,
                source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sources})


# ================================================================================================
# The run driver

# ================================================================================================


RESULTS_DIR = Path("results")

ALGOS = dict(VARIANTS)
ALGO_CHOICES = tuple(VARIANTS) + tuple(ALIASES)
DEFAULT_BENCHMARK_ALGOS = ("ppo-nn", "monte_carlo")
PROBLEMS = tuple(envs.PROBLEMS)


def get_algo(name: str):
    return get_algorithm(name)


def problem_of(meta: dict) -> envs.Problem:
    """Rebuild the problem of a saved run from its metadata."""
    return envs.make_problem(meta["problem"], meta["gamma"], **meta.get("problem_params", {}))


def make_config(algo, overrides: dict | None):
    cfg = algo.Config()
    if overrides:
        known = {f.name for f in fields(cfg)}
        bad = set(overrides) - known
        if bad:
            raise KeyError(f"unknown config keys {sorted(bad)}; known: {sorted(known)}")
        cfg = replace(cfg, **overrides)
    return cfg


def _run_chunk(algo_name: str, problem_name: str, gamma: float, problem_params: dict, chunk: np.ndarray, cfg) -> dict:
    torch.set_num_threads(1)
    algo = get_algo(algo_name)
    algo.validate_problem(problem_name)
    return algo.train(envs.make_problem(problem_name, gamma, **problem_params), chunk, cfg)


def _run_chunk_progress(algo_name, problem_name, gamma, problem_params, chunk, cfg, queue, batch):
    output = WorkerOutput(queue.put)
    with reporting(queue.put, batch), redirect_stdout(output), redirect_stderr(output):
        try:
            return _run_chunk(algo_name, problem_name, gamma, problem_params, chunk, cfg)
        finally:
            output.flush()


def _device_batches(algo_name, problem_name, gamma, problem_params, chunks, cfg, devices,
                 workers_per_gpu=1, progress=None, queue=None, on_result=None):
    """Schedule seed batches on device slots; the same pool protocol serves CPU and CUDA."""
    parts = [None] * len(chunks)
    jobs = iter(enumerate(chunks))
    with ExitStack() as stack:
        slots = (devices * workers_per_gpu)[:len(chunks)]
        pools = [(device, stack.enter_context(ProcessPoolExecutor(
            max_workers=1, mp_context=mp.get_context('spawn')))) for device in slots]
        pending = {}

        def submit(device, pool):
            job = next(jobs, None)
            if job is None:
                return
            index, chunk = job
            worker_cfg = replace(cfg, device=device) if hasattr(cfg, 'device') else cfg
            args = (algo_name, problem_name, gamma, problem_params, chunk, worker_cfg)
            future = (pool.submit(_run_chunk_progress, *args, queue, index) if queue is not None
                      else pool.submit(_run_chunk, *args))
            pending[future] = (index, device, pool)

        for device, pool in pools:
            submit(device, pool)
        while pending:
            done, _ = wait(pending, timeout=.2, return_when=FIRST_COMPLETED)
            if progress is not None:
                progress.drain(queue)
            for future in done:
                index, device, pool = pending.pop(future)
                parts[index] = future.result()
                if on_result is not None:
                    on_result(index, parts[index])
                if progress is not None:
                    progress.complete_batch(index, chunks[index])
                submit(device, pool)
    return parts


_gpu_batches = _device_batches  # Backward-compatible scheduler entry point.


def run(
    algo_name: str,
    problem_name: str = "lqr",
    n_seeds: int = 32,
    master_seed: int = 0,
    gamma: float = 0.99,
    workers: int | None = None,
    overrides: dict | None = None,
    out_dir: Path | None = None,
    tag: str = "",
    problem_params: dict | None = None,
    device: str = "cpu",
    seed_batch_size: int | None = None,
    workers_per_gpu: int = 1,
) -> Path:
    """Run ``n_seeds`` evaluation seeds of one algorithm on one problem and save the results."""
    algo_name = canonical_name(algo_name)
    algo = get_algo(algo_name)
    algo.validate_problem(problem_name)
    if overrides and 'device' in overrides:
        raise ValueError('Select execution with --cpu/--gpu, not --set device=...')
    if n_seeds < 1 or (workers is not None and workers < 1):
        raise ValueError('seeds and workers must be positive')
    if seed_batch_size is not None and seed_batch_size < 1:
        raise ValueError('seed_batch_size must be positive')
    if workers_per_gpu < 1:
        raise ValueError('workers_per_gpu must be positive')
    devices = select_devices(device, algo_name)
    cfg = make_config(algo, overrides)
    problem_params = dict(problem_params or {})
    problem = envs.make_problem(problem_name, gamma, **problem_params)
    eval_seeds = seeds.split_seeds(n_tune=0, n_eval=n_seeds, master_seed=master_seed).eval

    gpu = devices[0].startswith('cuda:')
    if gpu:
        batch_size = seed_batch_size or algo.gpu_seed_batch
        chunks = [eval_seeds[i:i+batch_size] for i in range(0, n_seeds, batch_size)]
        devices = devices[:len(chunks)]
        actual_workers = min(len(chunks), len(devices) * workers_per_gpu)
    else:
        actual_workers = workers or min(os.cpu_count() or 1, n_seeds)
        chunks = ([eval_seeds[i:i+seed_batch_size] for i in range(0, n_seeds, seed_batch_size)]
                  if seed_batch_size else [c for c in np.array_split(eval_seeds, actual_workers) if len(c)])
        actual_workers = min(actual_workers, len(chunks))
    if out_dir is None:
        stamp = datetime.now().strftime('%Y%m%d-%H%M%S')
        out_dir = RESULTS_DIR / f"{stamp}_{algo_name}_{problem_name}{'_' + tag if tag else ''}"
    out_dir = Path(out_dir)
    source = provenance()
    context = dict(algo=algo_name, problem=problem_name, problem_params=problem_params,
                   gamma=gamma, master_seed=master_seed, provenance=source)

    def completed(index, result):
        save_batch(out_dir, index, chunks[index], result, context)

    print(f'{algo_name}: devices={devices}, workers={actual_workers}, seed batches={len(chunks)}', flush=True)
    t0 = time.perf_counter()
    with RunProgress(f'{problem_name}: {algo_name}', n_seeds) as progress, ExitStack() as stack:
        queue = None
        if progress.enabled and (gpu or actual_workers > 1):
            manager = stack.enter_context(mp.get_context('spawn').Manager())
            queue = manager.Queue()
        if gpu:
            parts = _gpu_batches(algo_name, problem_name, gamma, problem_params, chunks, cfg, devices,
                                 workers_per_gpu, progress, queue, completed)
        elif actual_workers == 1:
            parts = []
            for index, chunk in enumerate(chunks):
                with reporting(progress.handle if progress.enabled else lambda event: None, index):
                    parts.append(_run_chunk(algo_name, problem_name, gamma, problem_params, chunk, cfg))
                completed(index, parts[-1])
                progress.complete_batch(index, chunk)
        else:
            parts = _device_batches(algo_name, problem_name, gamma, problem_params, chunks, cfg,
                                    ['cpu'], actual_workers, progress, queue, completed)
    wall = time.perf_counter() - t0

    result = merge_batches(parts, list(map(len, chunks)))
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    arrays['seeds'] = eval_seeds
    scalars = {key: value for key, value in result.items() if key not in arrays}

    meta = {
        "provenance": source,
        "algo": algo_name,
        "algorithm_family": algo.family,
        "algorithm_variant": algo.variant,
        "problem": problem_name,
        "problem_params": problem_params,
        "gamma": gamma,
        "n_seeds": n_seeds,
        "master_seed": master_seed,
        "workers": actual_workers,
        "execution": {"requested": device, "devices": devices,
                      "seed_batch_size": max(map(len, chunks)), "batches": len(chunks)},
        "wall_seconds": wall,
        "J_star": problem.J_star,
        "K_star": problem.K_star.reshape(-1).tolist(),
        "problem_specification": getattr(problem, 'benchmark_specification', None),
        # K* is the optimum only where the optimal policy is a linear gain; the curvature of the gap
        # at K* (bias-variance split) exists only there. Elsewhere K* is the gain of the linearization.
        "curvature": (0.5 * problem.gap_hessian()).tolist() if hasattr(problem, "gap_hessian") else None,
        "created": datetime.now().isoformat(timespec="seconds"),
        **scalars,
    }
    save_result(out_dir, arrays, meta)
    return out_dir


def load(run_dir: Path) -> tuple[dict, dict]:
    run_dir = Path(run_dir)
    with np.load(run_dir / "arrays.npz") as f:
        arrays = {k: f[k] for k in f.files}
    meta = json.loads((run_dir / "meta.json").read_text())
    return arrays, meta


def to_curves(arrays: dict, meta: dict) -> LearningCurves:
    return LearningCurves(
        steps=arrays["steps"],
        gaps=_checked_gaps(arrays["gaps"]),
        gains=arrays.get("gains"),
        unstable=arrays.get("unstable"),
        name=meta["algo"],
        meta=meta,
    )


def _checked_gaps(gaps: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Clip round-off below zero; a clearly negative gap means J < J*, i.e. a bug or a truncated rollout."""
    if np.any(gaps < -tol):
        raise ValueError(f"gap below zero (min {gaps.min():.3g}): evaluation horizon too short or a bug")
    return np.clip(gaps, 0.0, 1.0)
