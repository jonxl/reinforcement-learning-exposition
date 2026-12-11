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

Device setup and detection live in ``utils.gpu``. This module handles seed-batch
scheduling, validated merging, atomic persistence and provenance.
"""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from contextlib import ExitStack, redirect_stdout, redirect_stderr
from dataclasses import asdict, fields, replace
from datetime import datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
import copy
import hashlib
import json
import multiprocessing as mp
import os
import platform
import time

import numpy as np
import torch

from algos.families import VARIANTS, ALIASES, canonical_name, get_algorithm
from utils import envs, seeds, gpu, telemetry
from utils.learning_curves import LearningCurves
from utils.progress import RunProgress, WorkerOutput, reporting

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


def split_batch(result, sizes):
    """Inverse of merge_batches: one trained batch back into its saved seed chunks."""
    total = sum(sizes)
    bounds = np.cumsum([0, *sizes])
    parts = []
    for start, stop in zip(bounds[:-1], bounds[1:]):
        part = {}
        for key, value in result.items():
            if key != 'steps' and isinstance(value, np.ndarray):
                if value.ndim < 1 or value.shape[0] != total:
                    raise ValueError(f'{key}: expected leading seed axis of length {total}')
                part[key] = value[start:stop].copy()
            elif key == 'failure_records':
                part[key] = [] if start else list(value)  # Not seed-indexed; keep each record once.
            else:
                part[key] = copy.deepcopy(value)
        parts.append(part)
    return parts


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
    root = Path(__file__).resolve().parents[1]
    sources = sorted([*root.glob('algos/*.py'), *root.glob('utils/*.py'), *root.glob('platform_support/*.py'),
                      root/'main.py'])
    return dict(python=platform.python_version(), platform=platform.platform(),
                numpy=np.__version__, torch=torch.__version__, cuda_runtime=torch.version.cuda,
                hip_runtime=torch.version.hip, torch_backend=gpu.torch_backend(),
                source_sha256={p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                               for p in sources})


# ================================================================================================
# The run driver

# ================================================================================================


RESULTS_DIR = Path("results")
AUTO_CHUNK = 32  # with seed_batch_size='auto': the piece size the shared queue groups into batches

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
    problem = envs.make_problem(problem_name,gamma,**problem_params)
    with telemetry.collect(chunk,problem,getattr(cfg,'device','cpu'),
                           paths=getattr(cfg,'trace_paths',False)) as audit:
        result = algo.train(problem,chunk,cfg)
        result.update(audit.export(result))
        result.setdefault("precision", "float64")
        result['torch_adam_backend'] = ('eager_windows' if os.name == 'nt' else 'compiled') if algo.variant == 'nn' or algo.family == 'sac' else 'not_used'
    return result


def _run_mixed_chunk(algo_name: str, pieces: list, cfg) -> dict:
    """Train pieces of several problems as one batch: pieces = [(problem, gamma, params, seeds)].
    Returns one result whose seed axis follows the pieces' order (split it with split_batch)."""
    torch.set_num_threads(1)
    algo = get_algo(algo_name)
    problems = []
    for name, gamma, params, _ in pieces:
        algo.validate_problem(name)
        problems.append(envs.make_problem(name, gamma, **params))
    seeds = np.concatenate([np.asarray(chunk) for *_, chunk in pieces])
    owner = np.repeat(np.arange(len(pieces)), [len(chunk) for *_, chunk in pieces])
    problem = problems[0] if len(pieces) == 1 else envs.MixedProblem(problems, owner)
    with telemetry.collect(seeds,problem,getattr(cfg,'device','cpu'),
                           paths=getattr(cfg,'trace_paths',False)) as audit:
        result = algo.train(problem,seeds,cfg)
        result.update(audit.export(result))
        result.setdefault("precision", "float64")
        result['torch_adam_backend'] = ('eager_windows' if os.name == 'nt' else 'compiled') if algo.variant == 'nn' or algo.family == 'sac' else 'not_used'
    return result


def _probe_config(cfg):
    """Training as configured, minus what is not training: one checkpoint, a short
    evaluation and a warmup just long enough to start updates. total_steps is kept,
    so replay and other buffers are allocated at their real size."""
    names = {f.name for f in fields(cfg)}
    changes = {}
    if 'n_checkpoints' in names:
        changes['n_checkpoints'] = 1
    if 'eval_horizon' in names:
        changes['eval_horizon'] = min(cfg.eval_horizon, max(64, getattr(cfg, 'horizon', 1)))
    if 'pretrain' in names:
        changes['pretrain'] = False
    if 'warmup' in names:
        start = max(getattr(cfg, 'batch_size', 1), 4*getattr(cfg, 'horizon', 1))
        current = getattr(cfg, 'seed_steps', cfg.warmup)  # TD-MPC2 derives warmup when None
        changes['warmup'] = min(start, current) if current is not None else start
    return replace(cfg, **changes)


def _probe_chunk(algo_name, problem_name, gamma, problem_params, seeds, cfg, settle, window):
    """Train throwaway seeds briefly and report steady seed-steps per second; nothing is saved."""
    torch.set_num_threads(1)
    algo = get_algo(algo_name)
    algo.validate_problem(problem_name)
    problem = envs.make_problem(problem_name, gamma, **problem_params)
    with telemetry.collect(seeds, problem, getattr(cfg, 'device', 'cpu')), \
            telemetry.probing(settle, window) as probe:
        probe_cfg = _probe_config(cfg)
        for _ in range(50):  # Short runs end before the window: train again on the same clock.
            try:
                algo.train(problem, seeds, probe_cfg)
            except telemetry.ProbeFinished:
                break
        if probe['end'] is None and probe['start'] is not None:
            probe['end'] = time.monotonic()  # Training ended inside the window.
            probe['steps'] = telemetry.seed_steps()-probe['start_steps']
    if probe['start'] is None or probe['end'] <= probe['start']:
        raise RuntimeError('Probe finished before reaching steady training')
    return dict(start=probe['start'], end=probe['end'], steps=probe['steps'], seeds=len(seeds))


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
    seed_batch_size: int | str | None = None,
    workers_per_gpu: int = 1,
    resume: bool = False,
    batch_queue=None,
) -> Path:
    """Run ``n_seeds`` evaluation seeds of one algorithm on one problem and save the results."""
    algo_name = canonical_name(algo_name)
    algo = get_algo(algo_name)
    algo.validate_problem(problem_name)
    if overrides and 'device' in overrides:
        raise ValueError('Select execution with --cpu/--gpu/--auto, not --set device=...')
    if n_seeds < 1 or (workers is not None and workers < 1):
        raise ValueError('seeds and workers must be positive')
    grow = seed_batch_size == 'auto'
    if grow:
        if batch_queue is None:
            raise ValueError("seed_batch_size='auto' needs the shared comparison queue")
        seed_batch_size = AUTO_CHUNK  # pieces; the queue chooses how many train together
    elif seed_batch_size is not None and (not isinstance(seed_batch_size, int) or seed_batch_size < 1):
        raise ValueError("seed_batch_size must be a positive integer or 'auto'")
    if workers_per_gpu < 1:
        raise ValueError('workers_per_gpu must be positive')
    select_devices = gpu.select_devices if batch_queue is None else batch_queue.select_devices
    devices = select_devices(device, supports_gpu='cuda' in algo.devices, label=algo_name)
    cfg = make_config(algo, overrides)
    problem_params = dict(problem_params or {})
    problem = envs.make_problem(problem_name, gamma, **problem_params)
    eval_seeds = seeds.split_seeds(n_tune=0, n_eval=n_seeds, master_seed=master_seed).eval

    use_gpu = devices[0].startswith('cuda:')
    if use_gpu:
        batch_size = seed_batch_size or algo.gpu_seed_batch
        chunks = [eval_seeds[i:i+batch_size] for i in range(0, n_seeds, batch_size)]
        if batch_queue is None:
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

    def validate_saved(arrays, metadata, expected_seeds):
        for key in ('algo', 'problem', 'problem_params', 'gamma', 'master_seed'):
            if metadata.get(key) != context[key]:
                raise ValueError(f'Resume mismatch: {key}')
        normalized = lambda value: json.loads(json.dumps({k:v for k,v in value.items() if k != 'device'}))
        saved_config = dict(metadata['config'])
        saved_config.setdefault('trace_paths', False)  # Runs saved before --traces existed.
        if algo_name == 'ppo-nn' and cfg.implementation_version in (None, 'paper-v1'):
            saved_config.setdefault('implementation_version', None)  # Explicit legacy continuation only.
            saved_config.setdefault('episode_length', None)
        if algo_name == 'td3-nn':
            saved_config.setdefault('precision','float64')  # Historical TD3 hardcoded float64.
        if normalized(saved_config) != normalized(asdict(cfg)):
            raise ValueError('Resume mismatch: training configuration')
        if not np.array_equal(arrays['seeds'], expected_seeds):
            raise ValueError('Resume mismatch: seed IDs or batch layout')
        if arrays['steps'][-1] != cfg.total_steps:
            raise ValueError('Cannot reuse an incomplete seed batch')

    if resume and (out_dir/'meta.json').exists():
        arrays, metadata = load(out_dir)
        validate_saved(arrays, metadata, eval_seeds)
        if batch_queue is not None:
            batch_queue.restored(f'{out_dir.parent.name}: {algo_name}', n_seeds)
        print(f'{out_dir.parent.name}: {algo_name}: reuse completed run ({n_seeds} seeds)', flush=True)
        return out_dir

    # Cache identity is the saved seed IDs, independent of execution grouping.
    cached = []
    batch_ids = list(range(len(chunks)))
    if resume:
        folders = sorted((out_dir/'batches').glob('[0-9]*'))
        used = set()
        allowed = set(eval_seeds.tolist())
        for folder in folders:
            if not (folder/'meta.json').exists():
                continue  # Interrupted write: no committed batch.
            arrays, metadata = load(folder)
            ids = arrays['seeds']
            validate_saved(arrays, metadata, ids)
            values = ids.tolist()
            if ids.ndim != 1 or not values or len(set(values)) != len(values) or not set(values) <= allowed:
                raise ValueError('Resume mismatch: invalid seed IDs')
            if used.intersection(values):
                raise ValueError('Resume mismatch: duplicate cached seed IDs')
            used.update(values)
            cached.append((int(folder.name), ids, arrays, metadata))
        remaining = np.array([seed for seed in eval_seeds if seed not in used], dtype=eval_seeds.dtype)
        size = max(map(len, chunks))
        pending = [remaining[i:i+size] for i in range(0, len(remaining), size)]
        next_id = max((int(folder.name) for folder in folders), default=-1) + 1
        chunks = [entry[1] for entry in cached] + pending
        batch_ids = [entry[0] for entry in cached] + list(range(next_id, next_id+len(pending)))

    parts = [None] * len(chunks)
    batch_records = [None] * len(chunks)
    def record(index, result, metadata):
        if resume:
            result['config'] = json.loads(json.dumps(result['config']))
            result['config'].setdefault('trace_paths', False)
            if algo_name == 'td3-nn':
                result['config'].setdefault('precision','float64')
            backend = result.pop('torch_adam_backend', metadata.get('torch_adam_backend', 'legacy_unrecorded'))
            result['seed_adam_backend'] = np.full(len(chunks[index]),backend,dtype='<U32')
            # These clocks belong to different process invocations, not one timeline.
            result.pop('experiment_elapsed_seconds', None)
            result.pop('torch_adam_backend_requested', None)
        parts[index] = result
        batch_records[index] = dict(index=batch_ids[index], seeds=chunks[index].tolist(),
            provenance=metadata.get('provenance',source),
            torch_adam_backend=metadata.get('torch_adam_backend','legacy_unrecorded'))

    for index, (_, _, arrays, metadata) in enumerate(cached):
        result = {**{k:v for k,v in arrays.items() if k != 'seeds'},
                  **{k:v for k,v in metadata.items() if k not in context}}
        record(index,result,metadata)
    missing = [i for i,p in enumerate(parts) if p is None]
    pending_chunks = [chunks[i] for i in missing]
    if batch_queue is not None:
        batch_queue.restored(f'{out_dir.parent.name}: {algo_name}',
                            sum(len(chunks[i]) for i, part in enumerate(parts) if part is not None))

    def completed(local_index, result):
        index = missing[local_index]
        if 'checkpoint_clock_seconds' in result:
            result['experiment_elapsed_seconds'] = result.pop('checkpoint_clock_seconds')-t0
            result['seed_batch_index'] = np.full(len(chunks[index]),batch_ids[index],dtype=np.int64)
        save_batch(out_dir, batch_ids[index], chunks[index], result, context)
        record(index,result,dict(context,torch_adam_backend=result.get('torch_adam_backend','legacy_unrecorded')))

    print(f'{algo_name}: devices={devices}, workers={actual_workers}, '
          f'seed batches={len(chunks)}, cached={len(chunks)-len(missing)}, '
          f'cached seeds={sum(len(chunks[i]) for i, part in enumerate(parts) if part is not None)}', flush=True)
    t0 = time.perf_counter()
    display = RunProgress(f'{out_dir.parent.name}: {algo_name}', n_seeds)
    if batch_queue is not None:
        display.enabled = False
        display.bars.disable = True  # Concurrent runs use labelled completion lines, not competing live displays.
    with display as progress, ExitStack() as stack:
        for index, part in enumerate(parts):
            if part is not None:
                progress.restore_batch(-index-1,chunks[index])
        queue = None
        if missing and progress.enabled and (use_gpu or actual_workers > 1):
            manager = stack.enter_context(mp.get_context('spawn').Manager())
            queue = manager.Queue()
        if missing and batch_queue is not None:
            batch_queue.run(algo_name, problem_name, gamma, problem_params, pending_chunks, cfg,
                            devices, progress, completed, grow=grow)
        elif missing and (use_gpu or actual_workers > 1):
            _device_batches(algo_name, problem_name, gamma, problem_params, pending_chunks, cfg,
                            devices if use_gpu else ['cpu'], workers_per_gpu if use_gpu else actual_workers,
                            progress, queue, completed)
        elif missing:
            for local_index, chunk in enumerate(pending_chunks):
                with reporting(progress.handle if progress.enabled else lambda event: None, local_index):
                    result = _run_chunk(algo_name, problem_name, gamma, problem_params, chunk, cfg)
                completed(local_index,result)
                progress.complete_batch(local_index,chunk)
    wall = time.perf_counter() - t0

    result = merge_batches(parts, list(map(len, chunks)))
    arrays = {key: value for key, value in result.items() if isinstance(value, np.ndarray)}
    merged_seeds = np.concatenate(chunks)
    positions = {int(seed): i for i, seed in enumerate(merged_seeds)}
    order = [positions[int(seed)] for seed in eval_seeds]
    arrays = {key: value if key == 'steps' else value[order] for key, value in arrays.items()}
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
                      "seed_batch_size": max(map(len, chunks)), "batches": len(chunks),
                      "device_names": {d: torch.cuda.get_device_name(d) if d.startswith("cuda") else platform.processor() or platform.machine() for d in devices}},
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
    if batch_queue is not None:
        meta['execution']['shared_queue'] = dict(workers_per_gpu=batch_queue.workers_per_gpu,
                                                cpu_workers=batch_queue.cpu_workers)
        meta['execution']['timing_note'] = 'Concurrent workloads; wall time includes queue waits and device contention.'
        if batch_queue.resources is not None:
            meta['execution']['memory_admission'] = dict(
                ram_headroom_gib=2, gpu_headroom_gib=1, minimum_headroom_fraction=.1,
                estimates='Full replay capacity plus runtime slack; descendant PSS and fresh allocator observations reserve remaining growth.',
                worker_reuse='Credit measured startup baseline only; retire idle workers under pressure',
                compiler_threads=batch_queue.compile_threads, idle_timeout_seconds=batch_queue.idle_timeout)
    if resume:
        meta['continuation_batches'] = batch_records
        meta['torch_adam_backend'] = sorted(set(arrays['seed_adam_backend'].tolist()))
        meta['reused_seed_batches'] = len(chunks)-len(missing)
        if meta['reused_seed_batches']:
            meta['continuation_wall_seconds'] = meta.pop('wall_seconds')
            meta['timing_note'] = 'Continuation invocation only; original total wall time is unavailable for partial runs.'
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
