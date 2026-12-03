"""Matched bounded PPO / TD-MPC2-LQ experiment. Run from repository root.

Example: python -m experiments.lq_comparison --method td --seeds 40 --steps 1000000
Evaluation is conditional on the three predeclared planner streams.
"""
import argparse
import copy
import hashlib
import json
import platform
import shutil
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import numpy as np
from algos import ppo
from algos.td_mpc2 import LQLearner as Learner, LQConfig as Config
from algos.td_mpc2 import lq_plan as plan
from utils.envs import scalar_lqr
from utils.seeds import split_seeds

from algos.td_mpc2 import EVAL_SEEDS, GAMMA, BOUND, TAIL_TOL, tail, evaluate_bounded as evaluate, score_td
from algos.td_mpc2 import EpisodeReplay as Replay
from algos.td_mpc2 import run_td as train_td


def run_td(seeds, steps, folder, cfg, n_checkpoints=20):
    def observer(event, **data):
        if event == 'checkpoint':
            learner, step = data['learner'], data['step']
            np.savez_compressed(folder/f'checkpoint_{step:07d}.npz', p=learner.p, target=learner.target,
                m=learner.m, v=learner.v, scale=learner.scale, alive=data['alive'],
                mean=learner.mean, adam_steps=learner.t)
            write(folder/'metrics.json', dict(history=data['history'], failures=data['failures']))
            print(json.dumps(dict(method='td', step=step, updates=data['history'][-1]['updates'],
                mean_gap=float(np.mean(data['history'][-1]['gap_upper'])), elapsed=data['elapsed'])), flush=True)
        elif event == 'failure':
            np.savez(folder/f"failure_{data['seed']}.npz", p=data['p'], target=data['target'])
        elif event == 'progress':
            write(folder/'progress.json', data)
            print(json.dumps(dict(method='td', **data)), flush=True)
        elif event == 'rng':
            write(folder/'rng-final.json', data['states'])
    result = train_td(seeds, steps, cfg, n_checkpoints, observer)
    result.pop('parameters')  # Historical JSON format stores weights in separate checkpoints.
    return result


def jsonable(v):
    if isinstance(v,np.ndarray):return v.tolist()
    if isinstance(v,np.generic):return v.item()
    if isinstance(v,dict):return {k:jsonable(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)):return [jsonable(x) for x in v]
    return v


def write(path,data):path.write_text(json.dumps(jsonable(data),indent=2),encoding='utf-8')




def run_ppo(seeds,steps,folder,n_checkpoints=20):
    history=[];clock=time.perf_counter();eval_seconds=0.
    def evaluator(step,params,alive):
        nonlocal eval_seconds
        tic=time.perf_counter();k=params['K'][:,0,0].copy()
        metrics=evaluate(lambda x:np.clip(-k*x,-BOUND,BOUND),len(seeds))
        eval_seconds+=time.perf_counter()-tic
        jstar=scalar_lqr().J_star
        metrics.update(step=step,alive=alive.copy(),gain=k,
                       gap_lower=np.where(alive,np.maximum(0,1-jstar/metrics['cost_lower']),1.),
                       gap_upper=np.where(alive,np.maximum(0,1-jstar/metrics['cost_upper']),1.),
                       elapsed=time.perf_counter()-clock)
        history.append(metrics)
        np.savez_compressed(folder/f'checkpoint_{step:07d}.npz',**params,alive=alive)
        write(folder/'metrics.json',dict(history=history))
        print(json.dumps(dict(method='ppo',step=step,mean_gap=float(np.mean(metrics['gap_upper'])),
                              elapsed=time.perf_counter()-clock)),flush=True)
        return metrics['gap_upper']
    result=ppo.train_published(scalar_lqr(),seeds,ppo.PublishedConfig(total_steps=steps,n_checkpoints=n_checkpoints),
                     action_bound=BOUND,evaluator=evaluator)
    np.savez_compressed(folder/'ppo-arrays.npz',**{k:v for k,v in result.items() if isinstance(v,np.ndarray)})
    return dict(history=history,elapsed=time.perf_counter()-clock,eval_seconds=eval_seconds,
                config=result['config'])


def parallel_td(seeds,steps,folder,cfg,n_checkpoints,workers):
    """Independent seed groups only; concatenate in the original draw order."""
    clock=time.perf_counter();groups=np.array_split(seeds,workers)
    dirs=[folder/f'shard_{i}' for i in range(workers)]
    for d in dirs:d.mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        futures=[pool.submit(run_td,s,steps,d,cfg,n_checkpoints) for s,d in zip(groups,dirs)]
        results=[f.result() for f in futures]
    history=[]
    for i in range(len(results[0]['history'])):
        rows=[r['history'][i] for r in results]
        history.append({k:np.concatenate([row[k] for row in rows]) if isinstance(rows[0][k],np.ndarray)
                        else max(row[k] for row in rows) for k in rows[0]})
        step=history[-1]['step'];files=[np.load(d/f'checkpoint_{step:07d}.npz') for d in dirs]
        combined={k:(files[0][k] if k=='adam_steps' else np.concatenate([f[k] for f in files])) for k in files[0].files}
        np.savez_compressed(folder/f'checkpoint_{step:07d}.npz',**combined)
        for f in files:f.close()
    failures=sum([r['failures'] for r in results],[])
    write(folder/'metrics.json',dict(history=history,failures=failures))
    return dict(history=history,failures=failures,elapsed=time.perf_counter()-clock,
                eval_seconds=max(r['eval_seconds'] for r in results),
                worker_elapsed=[r['elapsed'] for r in results],workers=workers)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--method',choices=['td','ppo'],required=True)
    parser.add_argument('--seeds',type=int,default=40)
    parser.add_argument('--steps',type=int,default=1_000_000)
    parser.add_argument('--checkpoints',type=int,default=20)
    parser.add_argument('--structure-only',action='store_true')
    parser.add_argument('--workers',type=int,default=1)
    parser.add_argument('--out',default='results/lq_comparison')
    args=parser.parse_args();folder=Path(args.out)/args.method;folder.mkdir(parents=True,exist_ok=True)
    if (folder/'manifest.json').exists():raise FileExistsError('Preserve existing experiment; choose a new output folder')
    seeds=split_seeds(0,args.seeds,0).eval
    cfg=Config()
    if args.structure_only:
        cfg=Config(candidates=512,elites=64,prior_candidates=24,iterations=6,batch=256,update_every=1)
    sources=['algos/td_mpc2.py','algos/ppo.py','experiments/lq_comparison.py']
    manifest=dict(arguments=vars(args),seeds=seeds,td_config=asdict(cfg),
                  action_bound=BOUND,gamma=GAMMA,eval_seeds=EVAL_SEEDS,tail_tolerance=TAIL_TOL,
                  python=platform.python_version(),numpy=np.__version__,platform=platform.platform(),
                  source_sha256={p:hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sources})
    write(folder/'manifest.json',manifest)
    for source in sources:
        dest=folder/'source'/source;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(source,dest)
    if args.method=='ppo':result=run_ppo(seeds,args.steps,folder,args.checkpoints)
    elif args.workers==1:result=run_td(seeds,args.steps,folder,cfg,args.checkpoints)
    else:result=parallel_td(seeds,args.steps,folder,cfg,args.checkpoints,args.workers)
    write(folder/'result.json',result)
    print('COMPLETE',args.method,result['elapsed'],flush=True)


if __name__=='__main__':main()
