"""Short reproducible Adam and TD3 benchmark; run modes in separate processes."""
import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from algos import td3
from utils import envs
from utils import optim
from utils.optim import TorchAdam


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['eager', 'compiled'], required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    args = parser.parse_args()
    if args.mode == 'eager':
        # Benchmark-only reference; production TorchAdam always compiles.
        optim._compiled_adam_update = lambda signature: optim._adam_tensors
    torch.set_num_threads(1)
    device = args.device
    def sync():
        if device.startswith('cuda'):
            torch.cuda.synchronize(device)
    def timed(function):
        sync()
        start = time.perf_counter()
        value = function()
        sync()
        return time.perf_counter()-start, value

    # TD3 twin-critic shapes for eight scalar-control seeds, unchanged float64.
    rngs = [np.random.default_rng(i) for i in range(8)]
    params = td3.init_critics(rngs, 1, 1, (400, 300), 1., device)
    opt = TorchAdam(params, .0003)
    grads = [torch.full_like(p, .01) for p in params]
    mask = torch.ones(16, dtype=torch.bool, device=device)
    first, _ = timed(lambda: opt.step(grads, mask))
    for _ in range(10):
        opt.step(grads, mask)
    samples = []
    for _ in range(3):
        elapsed, _ = timed(lambda: [opt.step(grads, mask) for _ in range(50)])
        samples.append(elapsed/50)
    cfg = td3.NNConfig(device=device, total_steps=64, warmup=0,
                       n_checkpoints=1, eval_horizon=32)
    problem = envs.make_problem('lqr', gamma=.5)
    training = []
    for _ in range(2):
        seconds, result = timed(lambda: td3.train_nn(problem, np.arange(8), cfg))
        training.append(seconds)
    args.out.mkdir(parents=True, exist_ok=True)
    np.savez(args.out/'arrays.npz', **{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    summary = dict(mode=args.mode, device=device, torch=torch.__version__,
        gpu=torch.cuda.get_device_name(device) if device.startswith('cuda') else None,
        seeds=8, steps=64, dtype='float64', problem='lqr', gamma=.5,
        config=asdict(cfg), adam_first_seconds=first,
        adam_seconds_per_update=samples, td3_seconds=training,
        note='Short smoke test; GPU may be shared with ongoing experiments. First calls include compilation.')
    (args.out/'timing.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
