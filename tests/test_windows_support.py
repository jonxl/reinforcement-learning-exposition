"""OS boundary tests: no scientific training allocation is launched here."""
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

import pytest
import torch
from utils import optim, resources, rollouts


def test_linux_adam_still_requests_original_compilation(monkeypatch):
    calls = []
    monkeypatch.setattr(optim, 'os', SimpleNamespace(name='posix'))
    def compile(function, **kwargs):
        calls.append(kwargs)
        return function
    monkeypatch.setattr(torch, 'compile', compile)
    optim._compiled_adam_update.cache_clear()
    try:
        optim._compiled_adam_update(('linux-platform-test',))
        assert calls == [dict(fullgraph=True, dynamic=False)]
    finally:
        optim._compiled_adam_update.cache_clear()


def test_windows_adam_does_not_invoke_compiler(monkeypatch):
    monkeypatch.setattr(optim, 'os', SimpleNamespace(name='nt'))
    def forbidden(*args, **kwargs):
        pytest.fail('Windows Adam must not need an Inductor installation')
    monkeypatch.setattr(torch, 'compile', forbidden)
    optim._compiled_adam_update.cache_clear()
    try:
        assert optim._compiled_adam_update(('windows-platform-test',)) is optim._adam_tensors
    finally:
        optim._compiled_adam_update.cache_clear()


@pytest.mark.skipif(os.name != 'nt', reason='native Windows services')
def test_memory_snapshot_and_conservative_private_credit():
    snapshot = resources.read_snapshot('cpu')
    assert 0 < snapshot.ram_available <= snapshot.ram_total
    assert snapshot.gpu_total == snapshot.gpu_available == 0
    assert os.getpid() in resources.descendant_pids(os.getpid())
    assert 0 < resources.process_tree_memory(os.getpid()) <= resources.resident_bytes(os.getpid())


@pytest.mark.skipif(os.name != 'nt', reason='native Windows byte locks')
def test_lock_excludes_another_process_and_releases_on_close(tmp_path):
    from platform_support.windows import lock_exclusive
    path = tmp_path/'comparison.lock'
    command = [sys.executable, '-c', '''
import sys
from platform_support.windows import lock_exclusive
with open(sys.argv[1], 'a+') as stream:
    try:
        lock_exclusive(stream)
    except BlockingIOError:
        print('busy')
    else:
        print('acquired')
''', str(path)]
    with path.open('w') as stream:
        lock_exclusive(stream)
        assert subprocess.check_output(command, text=True).strip() == 'busy'
    assert subprocess.check_output(command, text=True).strip() == 'acquired'


def worker_with_child(folder, block):
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(60)'])
    Path(folder, 'child.pid').write_text(str(child.pid))
    if block:
        time.sleep(60)
    return child.pid


@pytest.mark.skipif(os.name != 'nt', reason='Windows Job Object lifecycle')
@pytest.mark.parametrize('crash', [False, True])
def test_job_object_cleans_children_on_retirement_and_crash(tmp_path, crash):
    import psutil
    from utils.scheduling import SharedBatchQueue
    with SharedBatchQueue(cpu_workers=1, idle_timeout=.1) as queue:
        future = queue._submit('cpu', worker_with_child, (str(tmp_path), crash))
        deadline = time.monotonic()+20
        marker = tmp_path/'child.pid'
        while not marker.exists():
            assert time.monotonic() < deadline
            time.sleep(.05)
        pid = int(marker.read_text())
        try:
            if crash:
                queue.pools['cpu'].workers[0].process.kill()
                with pytest.raises(RuntimeError):
                    future.result(timeout=10)
            else:
                assert future.result(timeout=10) == pid
            while psutil.pid_exists(pid):
                assert time.monotonic() < deadline
                time.sleep(.05)
        finally:
            if psutil.pid_exists(pid):
                psutil.Process(pid).kill()


def test_provenance_hashes_platform_layer():
    assert 'platform_support/windows.py' in rollouts.provenance()['source_sha256']
