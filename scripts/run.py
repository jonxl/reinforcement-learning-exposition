"""Hardware-aware launcher: python scripts/run.py devices (or any main.py command).

Detects NVIDIA (nvidia-smi) or AMD (rocminfo / amd-smi / /dev/kfd), otherwise CPU,
and runs main.py through uv with the matching PyTorch extra from uv.lock, so no
CUDA or ROCm packages for absent hardware are downloaded. Override with
--torch-backend cpu|cu132|rocm or RL_TORCH_BACKEND. No training starts for devices.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from utils import gpu


def main(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--torch-backend', default=os.environ.get('RL_TORCH_BACKEND', 'auto'))
    options, command = parser.parse_known_args(argv)
    try:
        backend, launch = gpu.launch_command(ROOT, options.torch_backend, command or ['devices'])
        source = 'detected' if options.torch_backend == 'auto' else 'requested'
        print(f'PyTorch backend: {backend} ({source})', file=sys.stderr, flush=True)
        return subprocess.run(launch, cwd=ROOT).returncode
    except (ValueError, RuntimeError) as exc:
        print(f'Startup failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
