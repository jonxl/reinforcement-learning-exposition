"""Hardware setup, CUDA/ROCm discovery, kernel checks and CPU fallback.

This module does not know algorithms, problems, seeds or reports. Callers pass
whether their workload supports GPUs. The module-header PyTorch import is optional
so the launcher can bootstrap an environment before PyTorch is installed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import warnings

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != 'torch':
        raise
    torch = None  # The bootstrap launcher runs before dependencies are installed.


def environment(root, backend, refresh=False):
    if not re.fullmatch(r'auto|cpu|cu\d+|rocm\d+(?:\.\d+)+', backend):
        raise ValueError('Backend must be auto, cpu, cuXYZ or rocmX.Y (as supported by uv).')
    folder = root / '.venv-hardware'
    python = folder / ('Scripts/python.exe' if os.name == 'nt' else 'bin/python')
    stamp = folder / 'setup.json'
    project = root / 'pyproject.toml'
    wanted = dict(schema=1, backend=backend,
                  requirements_sha256=hashlib.sha256(project.read_bytes()).hexdigest())
    try:
        ready = json.loads(stamp.read_text()) == wanted
    except (FileNotFoundError, ValueError):
        ready = False
    if python.exists() and ready and not refresh:
        return python
    uv = shutil.which('uv')
    if uv is None:
        raise RuntimeError('Install uv first: https://docs.astral.sh/uv/getting-started/installation/')
    if not python.exists():
        subprocess.run([uv, 'venv', '--python', '3.12', str(folder)], cwd=root, check=True)
    # Invalidate the stamp before installation, so interrupted setup is retried.
    stamp.unlink(missing_ok=True)
    command = [uv, 'pip', 'install', '--python', str(python), '-r', str(project),
               '--extra', 'lq', '--torch-backend', backend]
    if refresh or not ready:
        command += ['--reinstall-package', 'torch']
    print(f'Setting up {folder.name}: PyTorch backend {backend}.', flush=True)
    subprocess.run(command, cwd=root, check=True)
    frozen = subprocess.run([uv, 'pip', 'freeze', '--python', str(python)],
                            cwd=root, check=True, text=True, capture_output=True)
    (folder / 'requirements-resolved.txt').write_text(frozen.stdout)
    stamp.write_text(json.dumps(wanted, indent=2))
    return python


def torch_backend():
    """ROCm uses torch.cuda and cuda:N device names, just like NVIDIA PyTorch."""
    if torch.version.hip:
        return 'rocm'
    return 'cuda' if torch.version.cuda else 'cpu'


def _probe_cuda(device):
    """Check batched forward/backward kernels in both supported GPU precisions."""
    with torch.enable_grad():
        for dtype in (torch.float32, torch.float64):
            x = torch.ones((2, 3, 4), dtype=dtype, device=device)
            weights = torch.ones((2, 4, 2), dtype=dtype, device=device, requires_grad=True)
            bias = torch.zeros((2, 1, 2), dtype=dtype, device=device)
            torch.baddbmm(bias, x, weights).tanh().sum().backward()
            if not torch.isfinite(weights.grad).all().item():
                raise RuntimeError(f'Nonfinite batched gradients with {dtype}')
    torch.cuda.synchronize(device)


def device_inventory():
    """Inspect the installed build and test visible NVIDIA/AMD devices, without training."""
    info = dict(torch=str(torch.__version__), backend=torch_backend(),
                cuda_runtime=torch.version.cuda, hip_runtime=torch.version.hip,
                devices=[], error=None)
    try:
        count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    except (RuntimeError, AssertionError) as exc:
        info['error'] = str(exc)
        return info
    for i in range(count):
        device = f'cuda:{i}'
        entry = dict(device=device, name=device, usable=False, error=None)
        try:
            _probe_cuda(device)
            entry['usable'] = True
        except (RuntimeError, AssertionError) as exc:
            entry['error'] = str(exc)
        try:
            entry['name'] = torch.cuda.get_device_name(i)
        except (RuntimeError, AssertionError):
            pass  # A name is diagnostic; the kernel probe decides usability.
        info['devices'].append(entry)
    return info


def select_devices(request, *, supports_gpu=True, label='algorithm'):
    if request not in ('cpu', 'gpu', 'auto'):
        raise ValueError('device must be cpu, gpu or auto')
    if request == 'cpu':
        return ['cpu']
    if not supports_gpu:
        print(f'{label}: CPU backend (GPU request applies to neural variants)', flush=True)
        return ['cpu']
    info = device_inventory()
    backend = info['backend'].upper()
    if info['error']:
        warnings.warn(f'{backend} GPU discovery failed ({info["error"]}); falling back to CPU.',
                      RuntimeWarning, stacklevel=2)
        return ['cpu']
    devices = []
    for entry in info['devices']:
        if entry['usable']:
            devices.append(entry['device'])
            print(f'{label}: {backend} {entry["device"]} — {entry["name"]}', flush=True)
        else:
            warnings.warn(f'{entry["device"]} is unusable ({entry["error"]}); skipping device.',
                          RuntimeWarning, stacklevel=2)
    if not devices and (request == 'gpu' or info['devices']):
        warnings.warn('No usable NVIDIA/AMD GPU in this PyTorch installation; falling back to CPU. '
                      'Run python scripts/run.py devices for hardware-aware setup and diagnostics. '
                      'AMD requires a compatible ROCm build and supported GPU/driver.',
                      RuntimeWarning, stacklevel=2)
    return devices or ['cpu']


def memory_available(device):
    """Driver-visible free/total bytes; PyTorch supports CUDA and ROCm here."""
    return tuple(int(value) for value in torch.cuda.mem_get_info(device))


def worker_memory(device):
    """Allocator observations for one CUDA/ROCm worker; CPU needs no probing."""
    if device == 'cpu':
        return dict(gpu_allocated=0, gpu_reserved=0, gpu_peak_allocated=0)
    return dict(gpu_allocated=int(torch.cuda.memory_allocated(device)),
                gpu_reserved=int(torch.cuda.memory_reserved(device)),
                gpu_peak_allocated=int(torch.cuda.max_memory_allocated(device)))


def release_worker_cache(device):
    """Release unused device allocations after batch objects have been collected."""
    if device != 'cpu':
        with torch.cuda.device(device):
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
