"""High-level commands for the experiments.

    uv run main.py baseline --problem lqr --gamma 0.99     exact optimum the agents are scored against
    uv run main.py baseline --problem lqi --gamma 0.99
    uv run main.py baseline --problem nlqr --problem-set k=2
    uv run main.py suite --count 10 --seeds 3 --steps 32768 --workers 1  # exact NLQR + PPO pilot
    uv run main.py budget --eps 0.05 --delta 0.05 --checkpoints 20    seeds needed for a confidence band

    uv run main.py crude --algos monte_carlo --problem lqr      small run + every metric and figure
    uv run main.py run --algo monte_carlo --problem lqr --seeds 1000 --set total_steps=2000000
    uv run main.py crude --algos monte_carlo ppo --problem nlqr --problem-set k=2
    uv run main.py report results/<run_a> results/<run_b> --out results/report_x

    uv run --extra slides main.py presentation presentation/final-presentation.tex   Beamer PDF + PowerPoint (one image per slide)

Problems (environments) are registered in ``utils.envs.PROBLEMS``; ``--problem-set KEY=VALUE`` sets
their parameters, e.g. the nonlinearity k of ``nlqr``. Algorithms are registered in ``algos.families.VARIANTS``.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
import argparse
import json
import shutil
import subprocess

import numpy as np

try:
    import torch  # noqa: F401  (installed as one hardware extra, not a core dependency)
except ModuleNotFoundError:
    raise SystemExit('PyTorch is not installed. Run python scripts/run.py <command> (detects the GPU), '
                     'or uv run --extra cu132|rocm|cpu --extra lq main.py <command>.')

from algos.families import canonical_algorithms
from utils import envs, learning_curves, graphs, rollouts, gpu
from utils.benchmarks import comparison_report, import_published, run_matched, run_suite, suite_report
from utils.continuation import continue_comparison, comparison, show_saved_progress


def cmd_baseline(args: argparse.Namespace) -> None:
    if args.problem == "lqr":
        prob = envs.scalar_lqr(gamma=args.gamma)
        lo, hi = envs.scalar_finite_cost_interval(args.gamma)
        print(f"Scalar LQR  (a = b = q = r = x0 = 1, gamma = {args.gamma})")
        print(f"  K*                     = {prob.K_star.item():.6f}")
        print(f"  J* = p                 = {prob.J_star:.6f}")
        print(f"  finite-cost interval   = ({lo:.6f}, {hi:.6f})")
        print(f"  curvature c_gamma      = {envs.scalar_curvature(args.gamma):.6f}   (g ~ c e^2 near K*)")
    elif args.problem in ("nlqr", "nlqr_scalar", "nlqr_energy"):
        prob = envs.make_problem(args.problem, args.gamma, **_parse_overrides(args.problem_set))
        gaps, unstable = envs.score_gains(prob, np.stack([prob.K_star, np.zeros_like(prob.K_star)]))
        print(f"Nonlinear benchmark {args.problem}  (k = {prob.k}, x0 = {prob.x0.tolist()}, gamma = {args.gamma})")
        print(f"  A (linearization)      = {np.round(prob.linear.A, 6).tolist()}")
        print(f"  B (linearization)      = {prob.linear.B.reshape(-1).tolist()},  open-loop spectral radius "
              f"{max(abs(np.linalg.eigvals(prob.linear.A))):.4f}")
        print(f"  P (exact value)        = {(np.round(prob.P, 6) + 0.0).tolist()}")
        print(f"  J* = x0' P x0          = {prob.J_star:.6f}")
        print(f"  K* of the linearization= {np.round(prob.K_star.reshape(-1), 6).tolist()}")
        print(f"  gap of u = -K* x       = {gaps[0]:.6f}   (unstable: {bool(unstable[0])})")
        print(f"  gap of u = 0           = {gaps[1]:.6f}   (unstable: {bool(unstable[1])})")
    else:
        prob = envs.scalar_lqi(gamma=args.gamma)
        x_ss, u_ss = prob.equilibrium
        K_x, K_z = prob.K_star.reshape(-1)
        print(f"Scalar LQI  (a = b = c = q = q_z = r = 1, y_ref = 1, x0 = 0, d = 0, gamma = {args.gamma})")
        print(f"  K* = [K_x, K_z]        = [{K_x:.6f}, {K_z:.6f}]")
        print(f"  J*                     = {prob.J_star:.6f}")
        print(f"  equilibrium x_ss, u_ss = {x_ss.item():.6f}, {u_ss.item():.6f}")
        print(f"  closed loop stable     = {prob.is_stable(prob.K_star)}")


def cmd_budget(args: argparse.Namespace) -> None:
    n = args.checkpoints
    print(f"Seeds so that every one of {n} checkpoint(s) is within eps = {args.eps} "
          f"of the expected curve with probability >= {1 - args.delta}:")
    print(f"  Hoeffding                 M >= {learning_curves.hoeffding_seeds(args.eps, args.delta, n)}")
    print(f"  Chebyshev (Var <= 1/4)    M >= {learning_curves.chebyshev_seeds(args.eps, args.delta / n)}")
    if args.seeds:
        eps = learning_curves.hoeffding_eps(args.seeds, args.delta, n)
        print(f"  with M = {args.seeds}: Hoeffding half-width eps = {eps:.4f}")


def _parse_overrides(pairs: list[str]) -> dict:
    """--set key=value ... -> {key: value}, with ints, floats and booleans parsed."""
    out = {}
    for pair in pairs or []:
        key, _, raw = pair.partition("=")
        if raw.lower() in ("true", "false"):
            out[key] = raw.lower() == "true"
            continue
        for cast in (int, float):
            try:
                out[key] = cast(raw)
                break
            except ValueError:
                continue
        else:
            out[key] = raw
    return out


def _report(run_dirs: list[Path], out: Path, delta: float) -> None:

    runs = []
    for d in run_dirs:
        arrays, meta = rollouts.load(d)
        runs.append((rollouts.to_curves(arrays, meta), arrays, meta))
    problems = {(meta["problem"], meta["gamma"], json.dumps(meta.get("problem_params", {}), sort_keys=True))
                for _, _, meta in runs}
    if len(problems) != 1:
        raise SystemExit(f"report needs runs on one problem with the same parameters, got {sorted(problems)}")
    floor, _ = envs.best_linear_gap(rollouts.problem_of(runs[0][2]))
    graphs.make_report(runs, out, delta, linear_floor=floor if floor > 0 else None)
    print((out / "summary.md").read_text())
    print(f"figures and summary written to {out}/")


def cmd_run(args: argparse.Namespace) -> None:
    out = rollouts.run(args.algo, args.problem, args.seeds, args.master_seed, args.gamma, args.workers,
                       _parse_overrides(args.set), tag=args.tag, problem_params=_parse_overrides(args.problem_set),
                       device=args.device, seed_batch_size=args.seed_batch_size, workers_per_gpu=args.workers_per_gpu)
    print(f"saved {out}/")


def cmd_report(args: argparse.Namespace) -> None:
    if len(args.runs) == 1:
        root = Path(args.runs[0])
        suites = [root/group for group in ('lqr','nlqr') if (root/group/'problems.json').is_file()]
        if suites and ((root/'comparison.json').is_file() or len(suites) == 2):
            comparison_report(suites, args.out or root/'report')
            return
    if args.grouped:
        if not all((Path(root)/'problems.json').exists() for root in args.runs):
            raise ValueError('--grouped requires saved suite directories')
        if len(args.runs) > 1:
            if not args.out:
                raise ValueError('Specify --out for a combined report')
            print(f'Comparison report: {comparison_report(args.runs, args.out)}/benchmark.tex')
            return
    if len(args.runs) == 1 and (Path(args.runs[0]) / 'td' / 'result.json').exists():
        print(f'Published comparison report: {import_published(args.runs[0], args.out)}/benchmark.tex')
        return
    if len(args.runs) == 1 and (Path(args.runs[0]) / 'problems.json').exists():
        print(f'Benchmark report: {suite_report(args.runs[0], args.out, grouped=args.grouped)}/benchmark.tex')
        return
    out = Path(args.out) if args.out else rollouts.RESULTS_DIR / f"report_{datetime.now():%Y%m%d-%H%M%S}"
    _report([Path(d) for d in args.runs], out, args.delta)


def cmd_crude(args: argparse.Namespace) -> None:
    """A quick, small estimate: run each algorithm on a few seeds, then every metric and figure."""
    args.algos = canonical_algorithms(args.algos)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    root = rollouts.RESULTS_DIR / f"crude_{stamp}_{args.problem}"
    overrides = _parse_overrides(args.set)
    run_dirs = []
    for algo in args.algos:
        print(f"running {algo} on {args.problem}: {args.seeds} seeds ...", flush=True)
        d = rollouts.run(algo, args.problem, args.seeds, args.master_seed, args.gamma, args.workers,
                         overrides, out_dir=root / algo, problem_params=_parse_overrides(args.problem_set),
                       device=args.device, seed_batch_size=args.seed_batch_size, workers_per_gpu=args.workers_per_gpu)
        run_dirs.append(d)
    _report(run_dirs, root / "report", args.delta)


def cmd_suite(args):
    out = args.out or rollouts.RESULTS_DIR / f"suite_{datetime.now():%Y%m%d-%H%M%S}"
    run_suite(out, args.count, args.seeds, args.steps, args.workers,
              args.generator_seed, args.master_seed, args.gamma, args.algos, args.profile, args.checkpoints, args.device, args.seed_batch_size, args.workers_per_gpu,
              training_profile=args.training_profile, include_lqr_reference=not args.no_lqr_reference)


def cmd_matched_lq(args):
    out = args.out or rollouts.RESULTS_DIR / f'matched_lq_{datetime.now():%Y%m%d-%H%M%S}'
    report = run_matched(out, args.algos, args.seeds, args.steps, args.checkpoints,
                         args.workers, args.master_seed, args.device, args.seed_batch_size, args.workers_per_gpu)
    print(f'Benchmark report: {report}/benchmark.tex')


def cmd_devices(args):
    info = gpu.device_inventory()
    print(json.dumps(info, indent=2))
    if not any(entry['usable'] for entry in info['devices']):
        print('Neural algorithms will use CPU. NVIDIA needs CUDA PyTorch; AMD needs ROCm '
              'PyTorch plus a supported GPU/OS/driver. Apple MPS and Intel XPU are not enabled.')
    print('Neural seed batches: ppo-nn, td3-nn, td-mpc2-nn, sac-nn, ddpg-nn. '
          'Structured variants and Monte Carlo use CPU.')


def seed_batch_size(value):
    """A positive seed count per batch, or 'auto' (shared queue: the throughput probe chooses)."""
    if value == 'auto':
        return value
    try:
        number = int(value)
    except ValueError:
        number = 0
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer or 'auto'")
    return number


def add_device_args(parser, seed_batch_help=None):
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--cpu', dest='device', action='store_const', const='cpu',
                       help='force CPU execution')
    group.add_argument('--gpu', dest='device', action='store_const', const='gpu',
                       help='use NVIDIA CUDA or AMD ROCm GPUs; warn and fall back to CPU if unavailable')
    group.add_argument('--auto', dest='device', action='store_const', const='auto',
                       help='automatically select usable NVIDIA/AMD GPUs, otherwise CPU (default)')
    parser.set_defaults(device='auto')
    parser.add_argument("--max-gpu-batches", "--workers-per-gpu", dest="workers_per_gpu",
                        type=int, default=1, metavar="N",
                        help="maximum simultaneous seed batches per GPU (default: %(default)s)")
    parser.add_argument('--seed-batch-size', type=seed_batch_size, default=None,
                        help=seed_batch_help or 'independent seeds per job (GPU default: 1024 for ppo-nn, 256 for td-mpc2-nn); separate from total --seeds')


def cmd_continue_comparison(args):
    continue_comparison(args.source,args.destination,args.device,args.inspect,
                        seed_batch_size=args.seed_batch_size,
                        workers_per_gpu=args.workers_per_gpu, cpu_workers=args.cpu_workers)


def cmd_comparison(args):
    comparison(args.root, resume=args.command == 'resume', device=args.device,
               seed_batch_size=args.seed_batch_size, workers_per_gpu=args.workers_per_gpu,
               cpu_workers=args.cpu_workers, algorithms=args.algos, groups=args.groups,
               saved_config=args.saved_config, seeds=args.seeds, steps=args.steps, max_seeds=args.max_seeds,
               traces=args.traces)


def cmd_inspect(args):
    show_saved_progress(args.root)


def cmd_presentation(args):
    """Beamer is the source; the PDF and the PowerPoint are regenerated from it."""
    try:
        from pptx import Presentation
        from pptx.util import Inches
        from PIL import Image
    except ImportError:
        raise SystemExit("python-pptx is missing: uv run --extra slides main.py presentation ...")
    src = Path(args.tex).resolve()
    out = Path(args.out or Path("output") / src.stem).resolve()
    build, pdf = out / ".build", out / f"{src.stem}.pdf"
    # Absolute directories, because .latexmkrc's $do_cd would otherwise build beside the source.
    subprocess.run(["latexmk", "-pdf", "-interaction=nonstopmode", "-halt-on-error",
                    f"-auxdir={build}", f"-outdir={out}", src.name], cwd=src.parent, check=True)

    pages = build / "pages"
    shutil.rmtree(pages, ignore_errors=True)
    pages.mkdir(parents=True)
    subprocess.run(["pdftoppm", "-png", "-r", str(args.dpi), str(pdf), str(pages / "slide")], check=True)
    images = sorted(pages.glob("slide-*.png"))
    deck = Presentation()
    with Image.open(images[0]) as first:
        width, height = first.size
    deck.slide_width = Inches(10)
    deck.slide_height = int(deck.slide_width * height / width)
    for image in images:
        slide = deck.slides.add_slide(deck.slide_layouts[6])  # blank layout
        slide.shapes.add_picture(str(image), 0, 0, deck.slide_width, deck.slide_height)
    deck.save(out / f"{src.stem}.pptx")

    print(f"Beamer PDF: {pdf}\nPowerPoint: {out / f'{src.stem}.pptx'}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    for command, help_text in (
        ('compare-all', 'start the fixed LQR + ten NLQR comparison'),
        ('resume', 'resume saved comparison batches in the same directory'),
    ):
        p = sub.add_parser(command, help=help_text)
        p.add_argument('root', help='comparison output directory')
        add_device_args(p, seed_batch_help="'auto' (default): the throughput probe sizes GPU batches from 32-seed pieces; "
                    "a number N: every batch is exactly N seeds, no probe")
        p.add_argument('--cpu-workers', type=int, default=4)
        p.add_argument('--seeds', type=int, default=None,
                       help='minimum seeds per problem and algorithm (compare-all default: 256; resume uses the saved value); '
                            'GPU algorithms that share large batches train more if the GPU still has room')
        p.add_argument('--max-seeds', type=int, default=None,
                       help='ceiling on seeds per problem and algorithm when the GPU could fill more (default: none; '
                            'resume uses the saved value)')
        p.add_argument('--steps', type=int, default=None,
                       help='training steps per seed (compare-all default: 1,000,000; resume uses the saved value)')
        p.add_argument('--algos', nargs='+', choices=sorted(rollouts.ALGO_CHOICES),
                       help='run only these algorithms; resume preserves saved data for other algorithms')
        p.add_argument('--groups', nargs='+', choices=['lqr', 'nlqr'],
                       help='select problem groups; nlqr queues all ten nonlinear problems')
        p.add_argument('--traces', action='store_true',
                       help='also record each algorithm\'s greedy path from x0 at every checkpoint on nlqr_00 '
                            'and add a traces section to the report (resume keeps the saved choice)')
        p.add_argument('--saved-config', action='store_true',
                       help='resume PPO-NN using the consistent configuration stored in its completed batches')
        p.set_defaults(func=cmd_comparison, workers_per_gpu=10, seed_batch_size='auto')
    p = sub.add_parser('inspect', help='show saved comparison progress without training')
    p.add_argument('root')
    p.set_defaults(func=cmd_inspect)

    p = sub.add_parser('continue-comparison', help='reuse completed comparison runs and seed batches')
    p.add_argument('source')
    p.add_argument('destination')
    p.add_argument('--inspect', action='store_true', help='list saved seeds without copying or training')
    add_device_args(p, seed_batch_help="'auto' (default): the throughput probe sizes GPU batches from 32-seed pieces; "
                    "a number N: every batch is exactly N seeds, no probe")
    p.add_argument('--cpu-workers', type=int, default=4, help='active CPU seed batches across all problems (default: 4)')
    p.set_defaults(func=cmd_continue_comparison, workers_per_gpu=10, seed_batch_size='auto')
    p.description = ('All LQR/NLQR problems feed a shared batch queue. With --seed-batch-size auto (default) a short probe doubles each GPU batch from 32 seeds '
                     'while total throughput rises by 10%, within measured memory; at most 10 batches per GPU and 4 CPU batches. '
                     'Chosen sizes are remembered per GPU model in ~/.cache/rl-exposition/probe_sizes.json.')

    p = sub.add_parser('devices', help='inspect PyTorch, GPU runtime and batched kernel support')
    p.set_defaults(func=cmd_devices)

    p = sub.add_parser('matched-lq', help='compare neural PPO, Monte Carlo and scalar TD-MPC2-LQ under matched action bounds')
    p.add_argument('--algos', nargs='+', choices=sorted(rollouts.ALGO_CHOICES),
                   default=['ppo-nn', 'monte_carlo', 'td-mpc2-lg'])
    p.add_argument('--seeds', type=int, default=3)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--checkpoints', type=int, default=5)
    p.add_argument('--workers', type=int, default=1)
    p.add_argument('--master-seed', type=int, default=0)
    p.add_argument('--out', default=None)
    add_device_args(p)
    p.set_defaults(func=cmd_matched_lq)

    p = sub.add_parser("baseline", help="print the exact optimum of a problem")
    p.add_argument("--problem", choices=list(rollouts.PROBLEMS), default="lqr")
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--problem-set", nargs="*", default=[], metavar="KEY=VALUE", help="problem parameters")
    p.set_defaults(func=cmd_baseline)

    p = sub.add_parser("budget", help="number of seeds for a confidence band of given width and risk")
    p.add_argument("--eps", type=float, default=0.05)
    p.add_argument("--delta", type=float, default=0.05)
    p.add_argument("--checkpoints", type=int, default=1, help="union bound over this many checkpoints")
    p.add_argument("--seeds", type=int, default=0, help="also report the band width for this many seeds")
    p.set_defaults(func=cmd_budget)

    def add_run_args(p, multi: bool):
        add_device_args(p)
        if multi:
            p.add_argument("--algos", nargs="+", default=list(rollouts.DEFAULT_BENCHMARK_ALGOS), choices=sorted(rollouts.ALGO_CHOICES))
        else:
            p.add_argument("--algo", required=True, choices=sorted(rollouts.ALGO_CHOICES))
        p.add_argument("--problem", choices=list(rollouts.PROBLEMS), default="lqr")
        p.add_argument("--gamma", type=float, default=0.99)
        p.add_argument("--master-seed", type=int, default=0)
        p.add_argument("--workers", type=int, default=None, help="processes (default: one per core, up to #seeds)")
        p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="algorithm config overrides")
        p.add_argument("--problem-set", nargs="*", default=[], metavar="KEY=VALUE",
                       help="problem parameters, e.g. k=3 for nlqr")

    p = sub.add_parser("run", help="run one algorithm on many seeds and save the learning curves")
    add_run_args(p, multi=False)
    p.add_argument("--seeds", type=int, default=32)
    p.add_argument("--tag", default="")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("report", help="rebuild reports from a saved suite or runs on one fixed problem")
    p.add_argument("--grouped", action="store_true", help="LG, NN and combined views for each saved suite problem")
    p.add_argument("runs", nargs="+", help="run directories under results/")
    p.add_argument("--out", default=None)
    p.add_argument("--delta", type=float, default=0.05)
    p.set_defaults(func=cmd_report)

    p = sub.add_parser("crude", help="small run of each algorithm, then every metric and figure")
    add_run_args(p, multi=True)
    p.add_argument("--seeds", type=int, default=40)
    p.add_argument("--delta", type=float, default=0.05)
    p.set_defaults(func=cmd_crude)
    p = sub.add_parser("suite", help="generate exact NLQR problems and benchmark neural PPO and Monte Carlo")
    p.add_argument("--algos", nargs="+", choices=sorted(rollouts.ALGO_CHOICES),
                   default=list(rollouts.DEFAULT_BENCHMARK_ALGOS),
                   help="default: ppo-nn monte_carlo; add td-mpc2-nn, ppo-lg, td3-lg, td3-nn, sac-nn or ddpg-nn to compare variants")
    p.add_argument("--training-profile", choices=["suite", "matched"], default="suite",
                   help="suite: steps multiple of 512; matched: same presets as matched-lq, multiple of 2000")
    p.add_argument("--no-lqr-reference", action="store_true", help="run only the generated NLQR problems")
    p.add_argument("--count", type=int, default=10)
    p.add_argument("--profile", choices=["moderate", "aggressive"], default="moderate")
    p.add_argument("--checkpoints", type=int, default=4)
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=4096, help="environment steps per seed; multiple required by training profile")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--generator-seed", type=int, default=0)
    p.add_argument("--master-seed", type=int, default=0)
    p.add_argument("--gamma", type=float, default=.99)
    p.add_argument("--out", default=None, help="new output directory (refuses overwrite)")
    add_device_args(p)
    p.set_defaults(func=cmd_suite)

    p = sub.add_parser("presentation", help="build a Beamer deck into a PDF and a PowerPoint of its slides")
    p.add_argument("tex", nargs="?", default="presentation/final-presentation.tex")
    p.add_argument("--out", default=None, help="output directory (default: output/<deck name>)")
    p.add_argument("--dpi", type=int, default=200, help="resolution of the exact PPTX slide images")
    p.set_defaults(func=cmd_presentation)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    np.set_printoptions(precision=6)
    args.func(args)


if __name__ == "__main__":
    main()
