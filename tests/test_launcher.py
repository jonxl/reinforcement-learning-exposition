from pathlib import Path
import subprocess
import sys

import pytest

from scripts import run as launcher
from utils import gpu


def fake_tools(monkeypatch, tools=(), kfd=False):
    monkeypatch.setattr(gpu.sys, 'platform', 'linux')
    monkeypatch.setattr(gpu.platform, 'machine', lambda: 'x86_64')
    monkeypatch.setattr(gpu.shutil, 'which', lambda name: f'/bin/{name}' if name in (*tools, 'uv') else None)
    monkeypatch.setattr(gpu.os.path, 'exists', lambda path: kfd and path == '/dev/kfd')


@pytest.mark.parametrize('tools, kfd, backend', [
    (('nvidia-smi',), False, 'cu132'),
    (('nvidia-smi', 'rocminfo'), True, 'cu132'),
    (('rocminfo',), False, 'rocm'),
    (('amd-smi',), False, 'rocm'),
    ((), True, 'rocm'),
    ((), False, 'cpu'),
])
def test_backend_follows_installed_driver_tools(monkeypatch, tools, kfd, backend):
    fake_tools(monkeypatch, tools, kfd)
    assert gpu.detect_backend() == backend


def test_macos_uses_cpu_extra(monkeypatch):
    fake_tools(monkeypatch, ('nvidia-smi',))
    monkeypatch.setattr(gpu.sys, 'platform', 'darwin')
    assert gpu.detect_backend() == 'cpu'


@pytest.mark.parametrize('system, machine', [('win32', 'AMD64'), ('linux', 'aarch64')])
def test_amd_without_rocm_wheels_uses_cpu(monkeypatch, system, machine):
    fake_tools(monkeypatch, ('amd-smi', 'rocminfo'), kfd=True)
    monkeypatch.setattr(gpu.sys, 'platform', system)
    monkeypatch.setattr(gpu.platform, 'machine', lambda: machine)
    assert gpu.detect_backend() == 'cpu'


def test_launch_uses_one_locked_extra(tmp_path, monkeypatch):
    fake_tools(monkeypatch, ('rocminfo',))
    backend, command = gpu.launch_command(tmp_path, 'auto', ['devices'])
    assert backend == 'rocm'
    assert command == ['/bin/uv', 'run', '--extra', 'rocm', '--extra', 'lq',
                       'python', str(tmp_path / 'main.py'), 'devices']
    assert gpu.launch_command(tmp_path, 'cpu', [])[1][3] == 'cpu'
    with pytest.raises(ValueError):
        gpu.launch_command(tmp_path, 'rocm7.2', [])


def test_launcher_forwards_training_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'ROOT', tmp_path)
    fake_tools(monkeypatch)
    calls = []
    monkeypatch.setattr(launcher.subprocess, 'run',
                        lambda command, **kwargs: calls.append(command) or subprocess.CompletedProcess(command, 0))
    assert launcher.main(['--torch-backend', 'cpu', 'run', '--algo', 'td3-nn',
                          '--seeds', '8', '--seed-batch-size', '4', '--cpu']) == 0
    assert calls[-1][1:4] == ['run', '--extra', 'cpu']
    assert calls[-1][-8:] == ['run', '--algo', 'td3-nn', '--seeds', '8',
                             '--seed-batch-size', '4', '--cpu']


def test_gpu_setup_imports_without_training_dependencies():
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-S', '-c',
                    'import sys; from utils import gpu; '
                    'assert "torch" not in sys.modules; '
                    'assert "algos.families" not in sys.modules; '
                    'assert "utils.rollouts" not in sys.modules'],
                   cwd=root, check=True)
