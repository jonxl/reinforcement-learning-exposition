"""Conservative memory admission for independent training batches.

Estimates include full replay capacity; they are planning bounds, not guarantees
against allocator/compiler peaks or competing applications allocating memory.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import time

from utils import gpu, telemetry

GiB = 1024**3
MiB = 1024**2
# Driver-visible memory of a CUDA worker beyond PyTorch's allocator: measured
# 132-162 MiB per process (RTX 3060, CUDA PyTorch); rounded up.
CUDA_CONTEXT = 192*MiB
MEASURED_MARGIN = .1


@dataclass(frozen=True)
class MemoryNeed:
    ram: int
    gpu: int = 0


@dataclass(frozen=True)
class BatchMemory:
    """Planning components, not measured allocations."""
    baseline: MemoryNeed
    cache: MemoryNeed
    storage: MemoryNeed
    temporary: MemoryNeed

    @property
    def ram(self):
        return sum(part.ram for part in (self.baseline, self.cache, self.storage, self.temporary))

    @property
    def gpu(self):
        return sum(part.gpu for part in (self.baseline, self.cache, self.storage, self.temporary))

    def additional(self, baseline=MemoryNeed(0)):
        # Only startup baseline is proven reusable. Never credit arbitrary idle heaps.
        return MemoryNeed(self.ram-min(self.baseline.ram, baseline.ram),
                          self.gpu-min(self.baseline.gpu, baseline.gpu))


@dataclass(frozen=True)
class SeedCost:
    """Measured from completed batches: fixed worker RAM, then RAM and VRAM per seed."""
    ram_fixed: int
    ram_seed: int
    gpu_seed: int


def measured_batch(cost, count, device):
    """Bottom-up need: fixed worker memory plus measured per-seed memory and a small margin."""
    gpu = device != 'cpu'
    return BatchMemory(baseline=MemoryNeed(cost.ram_fixed, CUDA_CONTEXT if gpu else 0),
                       cache=MemoryNeed(0),
                       storage=MemoryNeed(count*cost.ram_seed, count*cost.gpu_seed if gpu else 0),
                       temporary=MemoryNeed(int(MEASURED_MARGIN*count*cost.ram_seed),
                                            int(MEASURED_MARGIN*count*cost.gpu_seed) if gpu else 0))


def cap_unmeasured(need, snapshot, *, ram_headroom=2*GiB, gpu_headroom=GiB):
    """An unmeasured first batch never needs more than admission can grant.

    Its estimate is an upper bound; capping it to the same budget check_resources
    uses (available memory minus headroom) lets the batch run and be measured
    instead of waiting forever for memory the device does not have.
    """
    ram_cap = max(0, snapshot.ram_available-max(ram_headroom, int(.1*snapshot.ram_total)))
    gpu_cap = max(0, snapshot.gpu_available-max(gpu_headroom, int(.1*snapshot.gpu_total)))
    over_ram, over_gpu = max(0, need.ram-ram_cap), max(0, need.gpu-gpu_cap) if snapshot.gpu_total else 0
    if not over_ram and not over_gpu:
        return need
    temporary = MemoryNeed(max(0, need.temporary.ram-over_ram), max(0, need.temporary.gpu-over_gpu))
    over_ram -= need.temporary.ram-temporary.ram
    over_gpu -= need.temporary.gpu-temporary.gpu
    storage = MemoryNeed(max(0, need.storage.ram-over_ram), max(0, need.storage.gpu-over_gpu))
    return replace(need, temporary=temporary, storage=storage)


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
    if os.name == 'nt':
        from platform_support.windows import available_memory
        available, total = available_memory()
        free_gpu, total_gpu = gpu.memory_available(device) if device != 'cpu' else (0, 0)
        return Snapshot(available, total, free_gpu, total_gpu)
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
        free_gpu, total_gpu = gpu.memory_available(device)
    return Snapshot(available,total,free_gpu,total_gpu)


def estimate_batch(algo, problem, cfg, count, device):
    """Estimate replay, random blocks, network state, activations and runtime slack."""
    n, m = problem.n_state, problem.n_control
    neural = algo.endswith('-nn')
    host = GiB if neural else 512*MiB
    tensor = 0
    if algo.startswith(('td3', 'sac', 'ddpg')):
        length = cfg.episode_length
        episodes = (cfg.total_steps+length-1)//length
        host += 8*count*episodes*((length+1)*n+length*(m+1))
        host += 3*8*count*min(1000,cfg.total_steps)*(2*m+cfg.batch_size*(1+m))
        if neural:
            h = cfg.hidden_sizes
            dims = (n,*h,2*m if algo == 'sac-nn' else m)
            actor = sum((a+1)*b for a,b in zip(dims,dims[1:]))
            dims = (n+m,*h,1)
            critic = sum((a+(m if i and algo != 'sac-nn' else 0)+1)*b for i,(a,b) in enumerate(zip(dims,dims[1:])))
            width = 8 if cfg.precision == 'float64' or (cfg.precision == 'auto' and device == 'cpu') else 4
            tensor = count*width*(10*(actor+2*critic)+16*cfg.batch_size*sum(h))
    elif algo.startswith('td-mpc2'):
        capacity = min(getattr(cfg,'replay_capacity',cfg.total_steps),cfg.total_steps)
        host += 8*capacity*(count*(2*n+m+1)+1)
        if neural:
            h, z, e, k = cfg.hidden_size, cfg.latent_dim, cfg.encoder_dim, cfg.num_critics
            def parameters(dims, normalized=False):
                return sum((a+1)*b + (2*b if i < len(dims)-2 or normalized else 0)
                           for i,(a,b) in enumerate(zip(dims,dims[1:])))
            encoder = parameters((n,e,z), True)
            dynamics = parameters((z+m,h,h,z), True)
            head = parameters((z+m,h,h,cfg.num_bins))
            actor = parameters((z,h,h,2*m))
            online = encoder+dynamics+(k+1)*head+actor
            width = 8 if cfg.precision == 'float64' or (cfg.precision == 'auto' and device == 'cpu') else 4
            # Weights, gradients, Adam moments and optimizer temporaries; target critics.
            tensor = count*width*(8*online+k*head)
            training = cfg.batch_size*(cfg.horizon+1)*(e+z+2*h*(k+3))*12
            planning = cfg.eval_streams*cfg.candidates*(z+2*h*(k+3))*4
            tensor += count*width*max(training, planning)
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
    baseline = MemoryNeed(512*MiB, 256*MiB if gpu else 0)
    cache = MemoryNeed(512*MiB if neural else 0, 0)
    storage = MemoryNeed(max(0, host-baseline.ram-cache.ram), tensor if gpu else 0)
    temporary = MemoryNeed(int(1.25*host)-host, max(0, gpu-baseline.gpu-storage.gpu))
    return BatchMemory(baseline, cache, storage, temporary)


def worker_record(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError,ValueError):
        return {}


def resident_bytes(pid):
    if os.name == 'nt':
        from platform_support.windows import resident_bytes as windows_resident_bytes
        return windows_resident_bytes(pid)
    try:
        for line in Path(f'/proc/{pid}/status').read_text().splitlines():
            if line.startswith('VmRSS:'):
                return int(line.split()[1])*1024
    except OSError:
        pass
    return 0


def descendant_pids(pid):
    """Include children created from any worker thread (e.g. compiler pools)."""
    if os.name == 'nt':
        from platform_support.windows import descendant_pids as windows_descendants
        return windows_descendants(pid)
    found, pending = set(), [pid]
    while pending:
        current = pending.pop()
        if current in found:
            continue
        found.add(current)
        for path in Path(f'/proc/{current}/task').glob('*/children'):
            try:
                pending.extend(int(p) for p in path.read_text().split())
            except OSError:
                pass
    return found


def process_tree_memory(pid):
    """Proportional resident bytes, including descendants; zero if unreadable.

    Do not fall back to RSS for admission credits: shared pages could be counted
    several times. Missing observations therefore reserve the full estimate.
    """
    if os.name == 'nt':
        from platform_support.windows import private_tree_memory
        return private_tree_memory(pid)
    total = 0
    for child in descendant_pids(pid):
        try:
            for line in Path(f'/proc/{child}/smaps_rollup').read_text().splitlines():
                if line.startswith('Pss:'):
                    total += int(line.split()[1])*1024
        except OSError:
            pass
    return total


def fresh_record(path, max_age=5):
    record = worker_record(path)
    if time.monotonic()-record.get('time', float('-inf')) > max_age:
        return {}
    return record


def publish_worker(path, device):
    """Small atomic heartbeat; parent measures host memory including descendants."""
    record = dict(pid=os.getpid(), time=time.monotonic(), seed_steps=telemetry.seed_steps(),
                  **gpu.worker_memory(device))
    temporary = Path(str(path)+'.tmp')
    temporary.write_text(json.dumps(record))
    temporary.replace(path)


class ResourceController:
    def __init__(self):
        self.directory = TemporaryDirectory(prefix='rl-resource-')
        self.running = {}
        self.counter = 0
        self.last_snapshot = {}

    def growth(self, device):
        ram_growth = gpu_growth = 0
        for cost, target, path in self.running.values():
            record = fresh_record(path)
            resident = process_tree_memory(record['pid']) if record else 0
            ram_growth += max(0, cost.ram-resident)
            if target == device:
                # A live worker's CUDA context already shows in the device's used memory.
                context = cost.baseline.gpu if isinstance(cost, BatchMemory) and record else 0
                gpu_growth += max(0, cost.gpu-context-record.get('gpu_reserved', 0))
        return MemoryNeed(ram_growth, gpu_growth)

    def check(self, need, device, baseline=MemoryNeed(0)):
        additional = need.additional(baseline) if isinstance(need, BatchMemory) else need
        snapshot = read_snapshot(device)
        self.last_snapshot[device] = snapshot
        return check_resources(additional, snapshot, self.growth(device))

    def reserve(self, token, need, device, path=None):
        self.counter += 1
        path = path or str(Path(self.directory.name)/f'{self.counter}.json')
        self.running[token] = (need, device, path)
        return path

    def release(self, token):
        self.running.pop(token, None)

    def close(self):
        self.directory.cleanup()
