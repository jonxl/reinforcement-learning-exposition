"""Hardware-aware launcher: python scripts/run.py devices (or any main.py command).

Uses a separate environment so uv sync's NVIDIA lock cannot replace AMD PyTorch.
Pass --refresh-env to reinstall dependencies, or --torch-backend cpu/rocmX.Y/cuXYZ
when an explicit backend is needed. No training starts for the devices command.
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
    parser.add_argument('--refresh-env', action='store_true')
    options, command = parser.parse_known_args(argv)
    try:
        python = gpu.environment(ROOT, options.torch_backend, options.refresh_env)
        return subprocess.run([str(python), str(ROOT / 'main.py'), *(command or ['devices'])],
                              cwd=ROOT).returncode
    except (ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        print(f'Startup failed: {exc}', file=sys.stderr)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
