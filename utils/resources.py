"""Conservative memory admission for independent training batches.

Estimates include full replay capacity; they are planning bounds, not guarantees
against allocator/compiler peaks or competing applications allocating memory.
"""

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import threading

import torch

from utils.gpu import memory_available

GiB = 1024**3
MiB = 1024**2


@dataclass(frozen=True)
class MemoryNeed:
    ram: int
    gpu: int = 0


@dataclass(frozen=True)
class Snapshot:
    ram_available: int
    ram_total: int
    gpu_available: int = 0
    gpu_total: int = 0


@dataclass(frozen=True)
class Admission:
    allowed: bool
    reason: str
    additional_batches: int
    ram_budget: int
    gpu_budget: int


def check_resources(need, snapshot, reserved=MemoryNeed(0), *, ram_headroom=2*GiB, gpu_headroom=GiB):
    """Return the fit threshold after headroom and outstanding growth reservations."""
    ram = max(0, snapshot.ram_available-max(ram_headroom, int(.1*snapshot.ram_total))-reserved.ram)
    gpu = max(0, snapshot.gpu_available-max(gpu_headroom, int(.1*snapshot.gpu_total))-reserved.gpu)
    ram_slots = ram//max(1,need.ram)
    gpu_slots = gpu//need.gpu if need.gpu else ram_slots
    slots = min(ram_slots, gpu_slots)
    reason = 'ready' if slots else ('waiting for RAM' if not ram_slots else 'waiting for GPU memory')
    return Admission(slots > 0, reason, slots, ram, gpu)


def read_snapshot(device):
    fields = {}
    for line in Path('/proc/meminfo').read_text().splitlines():
        key, value = line.split(':',1)
        fields[key] = int(value.split()[0])*1024
    available, total = fields['MemAvailable'], fields['MemTotal']
    # Respect the process's cgroup v2 limit as well as physical RAM.
    for line in Path('/proc/self/cgroup').read_text().splitlines():
        if line.startswith('0::'):
            root = Path('/sys/fs/cgroup')/line[3:].lstrip('/')
            try:
                limit = (root/'memory.max').read_text().strip()
                if limit != 'max':
                    total = min(total,int(limit))
                    available = min(available,max(0,int(limit)-int((root/'memory.current').read_text())))
            except OSError:
                pass
    free_gpu = total_gpu = 0
    if device != 'cpu':
        free_gpu, total_gpu = memory_available(device)
    return Snapshot(available,total,free_gpu,total_gpu)


def estimate_batch(algo, problem, cfg, count, device):
    """Estimate replay, random blocks, network state, activations and runtime slack."""
    n, m = problem.n_state, problem.n_control
    neural = algo.endswith('-nn')
    host = GiB if neural else 512*MiB
    tensor = 0
    if algo.startswith('td3'):
        length = cfg.episode_length
        episodes = (cfg.total_steps+length-1)//length
        host += 8*count*episodes*((length+1)*n+length*(m+1))
        host += 3*8*count*min(1000,cfg.total_steps)*(2*m+cfg.batch_size*(1+m))
        if neural:
            h = cfg.hidden_sizes
            dims = (n,*h,m)
            actor = sum((a+1)*b for a,b in zip(dims,dims[1:]))
            dims = (n+m,*h,1)
            critic = sum((a+(m if i else 0)+1)*b for i,(a,b) in enumerate(zip(dims,dims[1:])))
            width = 8 if cfg.precision == 'float64' or (cfg.precision == 'auto' and device == 'cpu') else 4
            tensor = count*width*(10*(actor+2*critic)+16*cfg.batch_size*sum(h))
    elif algo.startswith('td-mpc2'):
        capacity = min(getattr(cfg,'replay_capacity',cfg.total_steps),cfg.total_steps)
        host += 8*capacity*(count*(2*n+m+1)+1)
        if neural:
            h, z = cfg.hidden_size, cfg.latent_dim
            networks = 8+2*cfg.num_critics
            tensor = count*8*networks*(h*h+2*h*(z+m+cfg.num_bins))*8
            tensor += count*8*cfg.candidates*cfg.horizon*h*networks*8
    elif algo.startswith('ppo'):
        samples = cfg.horizon*cfg.n_envs
        host += 8*count*samples*(2*n+m+12)*3
        if neural:
            h = cfg.hidden_size
            tensor = count*8*(16*(h*h+h*(n+m+2))+samples*h*12)
    # Compilation, allocator workspaces and evaluation can exceed training tensors.
    gpu = int(1.5*tensor)+512*MiB if neural and device != 'cpu' else 0
    if neural and device == 'cpu':
        host += int(1.5*tensor)
    return MemoryNeed(int(1.25*host),gpu)


def worker_record(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError,ValueError):
        return {}


def resident_bytes(pid):
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])*1024
    except OSError:
        pass
    return 0


def measured_batch(function, args, path, device):
    """Publish worker allocation observations without changing training results."""
    stop = threading.Event()
    def sample():
        used = torch.cuda.memory_reserved(device) if device != 'cpu' else 0
        record = dict(pid=os.getpid(),gpu_reserved=used)
        temporary = Path(path+'.tmp')
        temporary.write_text(json.dumps(record))
        temporary.replace(path)
    def heartbeat():
        while not stop.wait(1):
            sample()
    sample()
    thread = threading.Thread(target=heartbeat,daemon=True)
    thread.start()
    try:
        return function(*args)
    finally:
        stop.set()
        thread.join()
        sample()


class ResourceController:
    def __init__(self):
        self.directory = TemporaryDirectory(prefix='rl-resource-')
        self.running = {}
        self.counter = 0

    def check(self, need, device):
        ram_growth = gpu_growth = 0
        for cost, target, path in self.running.values():
            record = worker_record(path)
            # Reserve only the unallocated part; current usage is already reflected
            # by MemAvailable / CUDA mem_get_info. Missing heartbeat reserves all.
            resident = resident_bytes(record.get('pid',-1))
            ram_growth += max(0,cost.ram-resident)
            if target == device:
                gpu_growth += max(0,cost.gpu-record.get('gpu_reserved',0))
        return check_resources(need,read_snapshot(device),MemoryNeed(ram_growth,gpu_growth))

    def reserve(self, token, need, device):
        self.counter += 1
        path = str(Path(self.directory.name)/f'{self.counter}.json')
        self.running[token] = (need,device,path)
        return path

    def release(self, token):
        entry = self.running.pop(token,None)
        if entry:
            Path(entry[2]).unlink(missing_ok=True)

    def close(self):
        self.directory.cleanup()
