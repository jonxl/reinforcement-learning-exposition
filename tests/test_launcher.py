import json
import subprocess

import pytest
from scripts import run as launcher
from utils import gpu


def fake_setup(tmp_path, monkeypatch):
    (tmp_path / 'pyproject.toml').write_text('[project]\nname="test"\n')
    calls = []
    monkeypatch.setattr(gpu.shutil, 'which', lambda _: '/bin/uv')
    def run(command, **kwargs):
        calls.append(command)
        if command[1] == 'venv':
            python = tmp_path / '.venv-hardware' / (
                'Scripts/python.exe' if gpu.os.name == 'nt' else 'bin/python')
            python.parent.mkdir(parents=True)
            python.touch()
        return subprocess.CompletedProcess(command, 0, stdout='torch==test\n')
    monkeypatch.setattr(gpu.subprocess, 'run', run)
    return calls


def test_hardware_environment_is_cached_and_separate(tmp_path, monkeypatch):
    calls = fake_setup(tmp_path, monkeypatch)
    python = gpu.environment(tmp_path, 'auto')
    assert '.venv-hardware' in str(python)
    install = calls[1]
    assert install[1:3] == ['pip', 'install']
    assert install[install.index('--torch-backend') + 1] == 'auto'
    assert '--extra' in install
    count = len(calls)
    assert gpu.environment(tmp_path, 'auto') == python
    assert len(calls) == count
    assert (tmp_path / '.venv-hardware/requirements-resolved.txt').read_text() == 'torch==test\n'
    gpu.environment(tmp_path, 'rocm7.2')
    assert calls[-2][-3:] == ['rocm7.2', '--reinstall-package', 'torch']
    assert json.loads((tmp_path / '.venv-hardware/setup.json').read_text())['backend'] == 'rocm7.2'


def test_failed_setup_is_retried(tmp_path, monkeypatch):
    fake_setup(tmp_path, monkeypatch)
    gpu.environment(tmp_path, 'auto')
    def fail(*args, **kwargs):
        raise subprocess.CalledProcessError(1, args[0])
    monkeypatch.setattr(gpu.subprocess, 'run', fail)
    with pytest.raises(subprocess.CalledProcessError):
        gpu.environment(tmp_path, 'auto', refresh=True)
    assert not (tmp_path / '.venv-hardware/setup.json').exists()


def test_launcher_forwards_training_arguments(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, 'ROOT', tmp_path)
    calls = fake_setup(tmp_path, monkeypatch)
    assert launcher.main(['--torch-backend', 'cpu', 'run', '--algo', 'td3-nn',
                          '--seeds', '8', '--seed-batch-size', '4', '--cpu']) == 0
    assert calls[-1][2:] == ['run', '--algo', 'td3-nn', '--seeds', '8',
                            '--seed-batch-size', '4', '--cpu']


def test_gpu_setup_imports_without_training_dependencies():
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    subprocess.run([sys.executable, '-S', '-c',
                    'import sys; from utils import gpu; '
                    'assert "torch" not in sys.modules; '
                    'assert "algos.families" not in sys.modules; '
                    'assert "utils.rollouts" not in sys.modules'],
                   cwd=root, check=True)
