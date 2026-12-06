"""TD3 GPU execution smoke test, excluded from scientific comparison results."""

from dataclasses import asdict
from pathlib import Path
import argparse
import json
import time

import numpy as np
import torch

from algos import td3
from utils import envs, telemetry, rollouts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--precision', choices=['float64','float32'], default='float64')
    parser.add_argument('--steps', type=int, default=128)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    cfg = td3.NNConfig(device='cuda:0',precision=args.precision,total_steps=args.steps,warmup=0,n_checkpoints=1)
    problem = envs.make_problem('lqr_bounded')
    records = []
    for repeat in range(3):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with telemetry.collect(np.arange(args.batch),problem,'cuda:0') as audit:
            result = td3.train_nn(problem,np.arange(args.batch),cfg)
        torch.cuda.synchronize()
        total = time.perf_counter()-start
        # Between initial/final checkpoint: excludes initialization and evaluation.
        training = audit.rows[-1]['training_seconds'][0]-audit.rows[0]['training_seconds'][0]
        row = dict(repeat=repeat,total_seconds=total,training_seconds=training,
            evaluation_seconds=float(audit.rows[-1]['evaluation_seconds'][0]),
            seed_steps_per_second=args.batch*args.steps/training,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(),
            diverged_seeds=int(result['diverged'][:,-1].sum()))
        records.append(row)
        print(json.dumps(row),flush=True)
    np.savez(args.out/'arrays.npz',**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    summary = dict(batch=args.batch,precision=args.precision,config=asdict(cfg),
        gpu=torch.cuda.get_device_name(),provenance=rollouts.provenance(),records=records,
        caveat='Concurrent GPU load; short replay; warmup disabled. First repetition includes compilation. '
               'No long-run speed or learning-quality claim.')
    (args.out/'timing.json').write_text(json.dumps(summary,indent=2))


if __name__ == '__main__':
    main()
