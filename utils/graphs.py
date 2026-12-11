"""Figures for learning curves, with one consistent look across every run and every algorithm.

Conventions (fixed here so they never drift between figures):
* gap comparisons use a fixed logarithmic range and floor (``GAP_FLOOR``, ``_gap_axis``);
  Monte Carlo individual-run and seed-average charts use a linear [0, 1] scale
  to make variation far from the optimum visible;
* each algorithm owns one colour, assigned by name in a fixed order, never by rank;
* the exact optimum (the gap floor, K*) is drawn in ink as a dashed reference, never in a series colour;
* text is ink, never the series colour; gridlines are hairlines; one y-axis per chart;
* every chart has a legend (``_legend``) naming each line, band and reference, including the optimum;
  with two or more algorithms each line also gets a direct label at its end. The exceptions are the
  individual-runs and running-mean charts, where a legend would only repeat the subtitle over the data;
  their subtitle names every line.

Every function takes ``LearningCurves`` (``utils.learning_curves``) and an optional axis, so the same
pieces build single figures and the full report.
"""

from __future__ import annotations

from pathlib import Path
import hashlib
import json

import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

from algos.families import canonical_name, VARIANTS
from utils import learning_curves as lc, benchmarks

matplotlib.use("Agg")


# categorical slots in fixed order (validated light palette); algorithms are pinned to slots by name
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948", "#8a5a2b", "#5f8a00", "#00838f"]
ALGO_SLOT = {name: cls.color_slot for name, cls in VARIANTS.items()}
LABELS = {name: cls.label for name, cls in VARIANTS.items()}
# Historical report identifiers are not runnable algorithms.
for name in ('ppo_linear_legacy', 'ppo-lg-published'):
    ALGO_SLOT[name] = 2
    LABELS[name] = 'PPO-LG (published implementation)'

INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SURFACE = "#fcfcfb"

# The gap axis. A log axis cannot show zero, so every gap at or below GAP_FLOOR, including an exact
# optimum (gap 0), is drawn on the floor line. Diverged runs sit at gap 1, the top gridline.
GAP_FLOOR = 1e-8
GAP_LIMITS = (GAP_FLOOR / 3.0, 3.0)


def apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": SURFACE,
            "axes.facecolor": SURFACE,
            "savefig.facecolor": SURFACE,
            "axes.edgecolor": AXIS,
            "axes.labelcolor": INK_2,
            "axes.titlecolor": INK,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
            "axes.labelsize": 9,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "lines.linewidth": 1.6,
            "legend.frameon": False,
            "legend.fontsize": 8,
            "legend.labelcolor": INK_2,
            "font.size": 9,
            "figure.dpi": 150,
        }
    )


def color(name: str) -> str:
    name = canonical_name(name)
    slot = ALGO_SLOT.get(name)
    if slot is None:
        slot = int.from_bytes(hashlib.sha256(name.encode()).digest()[:4], "big")
    return SLOTS[slot % len(SLOTS)]


def label(name: str) -> str:
    name = canonical_name(name)
    return LABELS.get(name, name)


def _ax(ax):
    if ax is None:
        _, ax = plt.subplots(figsize=(6.4, 3.8))
    return ax


def _steps_label(x, _pos=None) -> str:
    if abs(x) >= 1e6:
        return f"{x / 1e6:g}M"
    if abs(x) >= 1e3:
        return f"{x / 1e3:g}k"
    return f"{x:g}"


def _title(ax, main: str, sub: str = "") -> None:
    """Short bold headline, with the explanatory note as a smaller line beneath it."""
    ax.set_title(main, loc="left", pad=18 if sub else 6)
    if sub:
        ax.text(0.0, 1.015, sub, transform=ax.transAxes, fontsize=7.5, color=INK_2, va="bottom", ha="left")


def _steps_axis(ax, xlabel="environment steps") -> None:
    ax.set_xlabel(xlabel)
    ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(_steps_label))


def _legend(ax, below: bool = False) -> None:
    """The legend every chart carries: inside on a light backing, or below the axes for long legends."""
    if below:
        ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    else:
        ax.legend(loc="best", frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=0.85)


def _finish(ax, curves: list[lc.LearningCurves], title: str, sub: str = "", xlabel="environment steps", ylabel="",
            legend_below: bool = False, legend: bool = True):
    _title(ax, title, sub)
    if xlabel == "environment steps":
        _steps_axis(ax)
    else:
        ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    if legend:
        _legend(ax, below=legend_below)


def _direct_label(ax, x, y, text, col):
    ax.annotate(text, (x, y), xytext=(4, 0), textcoords="offset points", va="center", fontsize=8, color=INK_2)
    ax.plot([x], [y], "o", ms=4, color=col, mec=SURFACE, mew=1.2)


def _on_gap_axis(values) -> np.ndarray:
    """Gap values as drawn: anything below the floor is placed on it."""
    return np.maximum(np.asarray(values, dtype=float), GAP_FLOOR)


def _gap_axis(ax, which: str = "y") -> None:
    """Make one axis of ``ax`` the standard gap axis: log scale, fixed limits, the optimum on the floor."""
    note = "optimum (gap ≤ $10^{%d}$)" % int(np.log10(GAP_FLOOR))
    if which == "y":
        ax.set_yscale("log")
        ax.set_ylim(*GAP_LIMITS)
        ax.axhline(GAP_FLOOR, color=INK, ls="--", lw=1.0, label=note)
    else:
        ax.set_xscale("log")
        ax.set_xlim(*GAP_LIMITS)
        ax.axvline(GAP_FLOOR, color=INK, ls="--", lw=1.0, label=note)


def _individual_gap_axis(ax, curve) -> bool:
    """Return whether this algorithm's individual view uses a linear gap axis."""
    linear = curve.name == "monte_carlo"
    if linear:
        ax.set_yscale("linear")
        ax.set_ylim(-0.03, 1.05)
        ax.yaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
        ax.axhline(0, color=INK, ls="--", lw=1.0, label="optimum (gap 0)")
    else:
        _gap_axis(ax)
    return linear


# -- figures --------------------------------------------------------------------------------------


def _linear_floor(ax, floor: float | None, which: str = "y") -> None:
    """The best gap any linear policy u = -Kx can reach (nonlinear problems only), as a reference line."""
    if floor is None:
        return
    text = f"best linear policy (gap {floor:.2g})"
    if which == "y":
        ax.axhline(floor, color=INK_2, ls="-.", lw=1.0, label=text)
    else:
        ax.axvline(floor, color=INK_2, ls="-.", lw=1.0, label=text)


def plot_learning_curves(curves, ax=None, delta=0.05, linear_floor=None):
    """Estimated curve g_hat with its simultaneous Hoeffding band, one line per algorithm.

    ``linear_floor``: on a nonlinear problem, the best gap of a linear policy, drawn as a reference.
    """
    ax = _ax(ax)
    for c in curves:
        col = color(c.name)
        lo, hi = c.hoeffding_band(delta)
        ax.plot(c.steps, _on_gap_axis(c.mean()), color=col, label=f"{label(c.name)}: mean gap (M = {c.n_seeds})")
        ax.fill_between(c.steps, _on_gap_axis(lo), _on_gap_axis(hi), color=col, alpha=0.15, lw=0,
                        label=f"{label(c.name)}: {int(100 * (1 - delta))}% Hoeffding band")
        if len(curves) >= 2:
            _direct_label(ax, c.steps[-1], _on_gap_axis(c.mean()[-1]), label(c.name), col)
    _gap_axis(ax)
    _linear_floor(ax, linear_floor)
    title = "Learning curve" if len(curves) >= 2 else f"Learning curve: {label(curves[0].name)}"
    sub = f"mean gap over seeds; shaded: {int(100 * (1 - delta))}% Hoeffding band, simultaneous over checkpoints"
    _finish(ax, curves, title, sub, ylabel="gap  g = 1 − J*/J  (log scale)", legend_below=True)
    return ax


def plot_runs(curve, ax=None, max_runs=None):
    """Every seed's curve, faint, with the min/max envelope and the mean. ``max_runs=None`` draws all seeds."""
    ax = _ax(ax)
    col = color(curve.name)
    values = np.asarray if curve.name == "monte_carlo" else _on_gap_axis
    for g in curve.gaps[:max_runs]:
        ax.plot(curve.steps, values(g), color=col, alpha=0.12, lw=0.7)
    lo, hi = curve.envelope()
    ax.plot(curve.steps, values(lo), color=col, lw=0.9, ls=":")
    ax.plot(curve.steps, values(hi), color=col, lw=0.9, ls=":")
    ax.plot(curve.steps, values(curve.mean()), color=col, lw=2.0)
    linear = _individual_gap_axis(ax, curve)
    shown = curve.n_seeds if max_runs is None else min(max_runs, curve.n_seeds)
    _finish(ax, [curve], f"Individual runs: {label(curve.name)}",
            f"one faint line per seed ({shown} of {curve.n_seeds}); dotted: min and max over seeds; thick: mean; "
            "dashed: optimum", ylabel=f"gap  ({'linear' if linear else 'log'} scale)", legend=False)
    return ax


def plot_unstable_fraction(curves, ax=None):
    ax = _ax(ax)
    for c in curves:
        frac = c.unstable_fraction()
        if frac is not None:
            ax.plot(c.steps, frac, color=color(c.name), label=label(c.name))
    ax.set_ylim(-0.02, 1.02)
    title = "Fraction of unstable runs" + ("" if len(curves) >= 2 else f": {label(curves[0].name)}")
    _finish(ax, curves, title, ylabel="fraction of seeds")
    return ax


def plot_gains(curve, K_star, ax=None, component_names=None, optimal=True):
    """Mean learned (or effective) gain +/- one standard deviation across seeds, against K*.

    ``optimal`` says whether K* is the optimum (linear problems) or only the gain of the linearization
    at the origin (nonlinear problems, where no linear gain is optimal).
    """
    ax = _ax(ax)
    col = color(curve.name)
    K_star = np.asarray(K_star, dtype=float).reshape(-1)
    names = component_names or ([r"$k$"] if K_star.size == 1 else [f"$K_{{{i}}}$" for i in range(K_star.size)])
    styles = ["-", "--", "-.", ":"]
    ref ="optimum" if optimal else "linearization, not optimal"
    for i, ks in enumerate(K_star):
        mean = curve.gains[:, :, i].mean(axis=0)
        sd = curve.gains[:, :, i].std(axis=0)
        ls = styles[i % len(styles)]
        ax.plot(curve.steps, mean, color=col, ls=ls, label=f"{names[i]}: mean over seeds")
        ax.fill_between(curve.steps, mean - sd, mean + sd, color=col, alpha=0.12, lw=0, label=f"{names[i]}: ± one sd")
        ax.axhline(ks, color=INK, ls=ls, lw=1.0, label=f"{names[i]}* = {ks:.3f} ({ref})")
    _legend(ax)
    _title(ax, f"Gains: {label(curve.name)}", "learned gain, or for a table or network the effective linear gain")
    _steps_axis(ax)
    ax.set_ylabel("gain")
    return ax


def plot_bias_variance(curve, K_star, curvature, ax=None):
    """Actual g_hat against the near-optimum prediction b'Cb + tr(C S), and its two parts."""
    ax = _ax(ax)
    col = color(curve.name)
    bv = curve.bias_variance(K_star, curvature)
    ax.plot(curve.steps, _on_gap_axis(curve.mean()), color=col, lw=2.0, label="actual mean gap")
    ax.plot(curve.steps, _on_gap_axis(bv["predicted_gap"]), color=INK, lw=1.2, ls="--", label="predicted: bias + variance")
    ax.plot(curve.steps, _on_gap_axis(bv["bias_term"]), color=INK_2, lw=1.0, ls="-.", label="bias term")
    ax.plot(curve.steps, _on_gap_axis(bv["variance_term"]), color=INK_2, lw=1.0, ls=":", label="variance term")
    _gap_axis(ax)
    _legend(ax)
    _title(ax, f"Bias and variance: {label(curve.name)}", "near-optimum prediction b'Cb + tr(CS) against the measured mean gap")
    _steps_axis(ax)
    ax.set_ylabel("gap  (log scale)")
    return ax


def plot_running_means(curve, ax=None, checkpoint=-1, delta=0.05, n_orderings=20):
    """Running averages with pointwise Hoeffding intervals around one ordering."""
    ax = _ax(ax)
    col = color(curve.name)
    paths = curve.running_means(checkpoint, n_orderings)
    m = np.arange(1, curve.n_seeds + 1)
    values = np.asarray if curve.name == "monte_carlo" else _on_gap_axis
    for p in paths:
        ax.plot(m, values(p), color=col, alpha=0.35, lw=0.8)
    center = curve.mean()[checkpoint]
    eps = np.array([lc.hoeffding_eps(k, delta) for k in m])
    lo, hi = np.clip(paths[0]-eps, 0, 1), np.clip(paths[0]+eps, 0, 1)
    ax.fill_between(m, values(lo), values(hi), color=col, alpha=.12)
    ax.plot(m, values(lo), color=col, lw=.9, ls=":")
    ax.plot(m, values(hi), color=col, lw=.9, ls=":")
    ax.plot(m, values(paths[0]), color=col, lw=2)
    ax.axhline(values(center), color=col, ls="--", lw=1)
    linear = _individual_gap_axis(ax, curve)
    step = curve.steps[checkpoint]
    _finish(
        ax,
        [curve],
        f"Running mean over seeds: {label(curve.name)}",
        f"at step {_steps_label(step)}; thick: one seed order; dashed: full-sample mean; "
        f"band: pointwise {100*(1-delta):g}% Hoeffding interval (independent seeds; not simultaneous)",
        xlabel="number of seeds M",
        ylabel=f"running mean of the gap  ({'linear' if linear else 'log'} scale)",
        legend=False,
    )
    return ax


def plot_final_ecdf(curves, ax=None, checkpoint=-1, linear_floor=None):
    """Distribution of the gap across seeds at one checkpoint (a performance profile)."""
    ax = _ax(ax)
    for c in curves:
        g = _on_gap_axis(np.sort(c.gaps[:, checkpoint]))
        ax.step(g, np.arange(1, g.size + 1) / g.size, where="post", color=color(c.name), label=label(c.name))
    _gap_axis(ax, "x")
    _linear_floor(ax, linear_floor, "x")
    ax.set_ylim(0, 1.02)
    title = "Final gap across seeds (ECDF)" + ("" if len(curves) >= 2 else f": {label(curves[0].name)}")
    _finish(ax, curves, title, xlabel="gap at final checkpoint  (log scale)", ylabel="fraction of seeds ≤ gap")
    return ax


def plot_seed_metric(steps, values, name, title, ylabel, ax=None, logy=False):
    """Any per-seed diagnostic (n_seeds, n_checkpoints): median and interquartile band."""
    ax = _ax(ax)
    col = color(name)
    q25, q50, q75 = np.quantile(values, [0.25, 0.5, 0.75], axis=0)
    ax.plot(steps, q50, color=col, label="median over seeds")
    ax.fill_between(steps, q25, q75, color=col, alpha=0.15, lw=0, label="interquartile range")
    if logy:
        ax.set_yscale("log")
    _legend(ax)
    _title(ax, f"{title}: {label(name)}", "median across seeds; shaded: interquartile range")
    _steps_axis(ax)
    ax.set_ylabel(ylabel)
    return ax


def plot_training_rewards(runs, ax=None):
    """Mean observed stage reward over each checkpoint interval, including exploration."""
    ax = _ax(ax)
    failures = []
    plotted = []
    for _, arrays, meta in runs:
        if "training_stage_reward" not in arrays:
            continue  # Older runs did not record rewards; do not fabricate them from gaps.
        values = arrays["training_stage_reward"]
        counts = arrays["training_reward_count"]
        mask = np.all(counts > 0, axis=0)
        means = values[:, mask].mean(axis=0)
        plotted.append(means)
        bad = ~np.isfinite(means)
        if bad.any():
            failures.append(f"{label(meta['algo'])}: {int(bad.sum())} nonfinite windows")
        ax.plot(arrays["steps"][mask], np.where(bad, np.nan, means), marker="o", ms=3,
                color=color(meta["algo"]), label=label(meta["algo"]))
    if failures:
        ax.text(.02, .03, "\n".join(failures), transform=ax.transAxes, fontsize=7)
    ax.set_title("Training stage reward (higher / less negative is better)")
    ax.set_xlabel("Environment steps per seed (end of averaging window)")
    scale = adaptive_y(ax, np.concatenate(plotted)) if plotted else "linear"
    ax.set_ylabel(f"Mean reward per transition ({scale})")
    ax.grid(axis="y", alpha=.2)
    ax.legend(fontsize=8)
    return ax


# -- many seeds on one problem: traces and the Hoeffding argument ---------------------------------


def _zoom_log(ax, values) -> None:
    """Fit a log gap axis to the data (down to the lowest drawn gap, up to 1): a band whose lower edge
    is 0 runs off the bottom, and its upper edge, which carries the 1/sqrt(N) narrowing, stays readable."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > GAP_FLOOR)]
    if v.size:
        ax.set_ylim(10 ** np.floor(np.log10(v.min())), 1.5)


def _seed_colors(name: str) -> list[str]:
    """Distinct colours for individual seeds, leaving out the algorithm's own (used for its mean)."""
    return [c for c in SLOTS if c != color(name)]


def _optimal_path(problem, n_steps: int) -> np.ndarray:
    """The exact optimal closed-loop path from x0: (n_steps + 1, n_state)."""
    path = [np.asarray(problem.x0, dtype=float)]
    for _ in range(n_steps):
        x = path[-1][None]
        path.append(problem.dynamics(x, problem.optimal_policy(x))[0])
    return np.asarray(path)


def _value_contours(ax, problem, lim: float) -> None:
    grid = np.linspace(-lim, lim, 81)
    xx, yy = np.meshgrid(grid, grid)
    value = problem.value(np.column_stack((xx.ravel(), yy.ravel()))).reshape(xx.shape)
    ax.contour(xx, yy, value, levels=12, colors=MUTED, linewidths=.6)


def plot_optimal_path(problem, ax=None, n_steps: int = 40):
    """The exact value contours and the exact optimal path from x0, with nothing learned on top."""
    ax = _ax(ax)
    optimal = _optimal_path(problem, n_steps)
    lim = 1.15 * float(np.abs(optimal).max())
    _value_contours(ax, problem, lim)
    ax.plot(optimal[:, 0], optimal[:, 1], "--", color=INK, lw=1.2, marker="o", ms=2.5, label="exact optimal path")
    ax.scatter(*problem.x0, color=INK, marker="s", s=20, zorder=6, label="initial state x0")
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="x1", ylabel="x2", aspect="equal")
    ax.set_title("Exact optimum: value contours and optimal path", loc="left")
    ax.legend(loc="upper center", bbox_to_anchor=(.5, -.15), ncol=2)
    return ax


def plot_traces(problem, curve, paths, shown):
    """Greedy closed-loop paths from x0 for a few seeds: one column per seed, coloured by checkpoint.

    Top: the seed's path at every checkpoint over the exact value contours, with the exact optimal
    path; below: the same seed's gap at those checkpoints, in the same colours.
    ``paths``: (seeds, checkpoints, steps + 1, 2) as recorded with --traces.
    """
    steps = curve.steps
    optimal = _optimal_path(problem, paths.shape[2] - 1)
    drawn = np.abs(paths[np.asarray(shown)])
    reach = max(float(np.abs(optimal).max()), float(np.nanmax(drawn)) if np.isfinite(drawn).any() else 0.)
    lim = min(1.15 * reach, 4.0)  # zoom to the paths; divergent seeds leave the frame
    cols = min(4, len(shown))
    rows = -(-len(shown) // cols)
    fig, axes = plt.subplots(2 * rows, cols, figsize=(3.4 * cols + 1, 5.8 * rows), squeeze=False,
                             gridspec_kw=dict(height_ratios=[3, 1.5] * rows, hspace=.6, wspace=.3))
    cmap = plt.get_cmap("viridis")
    norm = plt.Normalize(steps[0], steps[-1])
    for k, seed in enumerate(shown):
        ax, cx = axes[2 * (k // cols), k % cols], axes[2 * (k // cols) + 1, k % cols]
        _value_contours(ax, problem, lim)
        for j in range(paths.shape[1]):
            ax.plot(paths[seed, j, :, 0], paths[seed, j, :, 1], color=cmap(norm(steps[j])), lw=1, zorder=3)
        ax.plot(optimal[:, 0], optimal[:, 1], "--", color=INK, lw=1, zorder=2, label="exact optimal path (under the learned paths)")
        ax.scatter(*problem.x0, color=INK, marker="s", s=15, zorder=6, label="initial state x0")
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), xlabel="x1", ylabel="x2" if k % cols == 0 else None)
        ax.set_title(f"seed {seed}", loc="left")
        gaps = _on_gap_axis(curve.gaps[seed])
        cx.plot(steps, gaps, color=MUTED, lw=1, zorder=1)
        cx.scatter(steps, gaps, c=steps, cmap=cmap, norm=norm, s=10, zorder=2)
        _gap_axis(cx)
        _zoom_log(cx, curve.gaps[seed])
        _steps_axis(cx)
        cx.set_ylabel("gap (log)" if k % cols == 0 else "")
    for k in range(len(shown), rows * cols):
        axes[2 * (k // cols), k % cols].set_visible(False)
        axes[2 * (k // cols) + 1, k % cols].set_visible(False)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes, shrink=.6,
                 label="training steps (colour of each checkpoint)")
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(.45, .06), ncol=2)
    return fig


def plot_hoeffding_seeds(curve, shown, ax=None, delta=0.05):
    """One algorithm: mean gap with its simultaneous Hoeffding band, and a few seeds in their own colours."""
    ax = _ax(ax)
    linear = _individual_gap_axis(ax, curve)
    values = np.asarray if linear else _on_gap_axis
    palette = _seed_colors(curve.name)
    for k, seed in enumerate(shown):
        ax.plot(curve.steps, values(curve.gaps[seed]), color=palette[k % len(palette)], lw=.9, alpha=.85,
                label=f"{len(shown)} sampled seeds (one colour each)" if k == 0 else None)
    col = color(curve.name)
    lo, hi = curve.hoeffding_band(delta)
    eps = lc.hoeffding_eps(curve.n_seeds, delta, len(curve.steps))
    ax.fill_between(curve.steps, values(lo), values(hi), color=col, alpha=.18, lw=0,
                    label=f"{100 * (1 - delta):g}% Hoeffding band (±{eps:.3f}, all checkpoints at once)")
    ax.plot(curve.steps, values(curve.mean()), color=col, lw=2.4, label=f"mean gap over {curve.n_seeds} seeds")
    if not linear:
        _zoom_log(ax, curve.gaps[np.asarray(shown)])
    _finish(ax, [curve], f"Mean gap and Hoeffding band: {label(curve.name)}",
            "the band is about the mean; single seeds may lie outside it",
            ylabel=f"gap  g = 1 − J*/J  ({'linear' if linear else 'log'} scale)", legend_below=True)
    return ax


def snapshot_counts(n_seeds: int) -> list[int]:
    """Seed counts for the snapshots: 8, 32, 128, ... below the total, then the total."""
    counts, n = [], 8
    while n < n_seeds:
        counts.append(n)
        n *= 4
    return counts + [n_seeds]


def band_counts(n_seeds: int, wanted=(100, 1000)) -> list[int]:
    """Seed counts for the side-by-side band comparison: the wanted counts below the total, then the total."""
    return [n for n in wanted if n < n_seeds] + [n_seeds]


def plot_hoeffding_snapshots(curve, delta=0.05, max_lines=100, counts=None):
    """The mean and its simultaneous Hoeffding band from the first N seeds, one panel per N
    (default: 8, 32, 128, ... and all)."""
    counts = counts or snapshot_counts(curve.n_seeds)
    size = (12, 6) if len(counts) <= 3 else (3.6 * len(counts), 3.6)  # a few counts: large panels
    fig, axes = plt.subplots(1, len(counts), figsize=size, sharey=True, squeeze=False)
    col = color(curve.name)
    for ax, m in zip(axes[0], counts):
        part = lc.LearningCurves(curve.steps, curve.gaps[:m], name=curve.name)
        linear = _individual_gap_axis(ax, part)
        values = np.asarray if linear else _on_gap_axis
        for row in part.gaps[:max_lines]:
            ax.plot(part.steps, values(row), color=MUTED, alpha=.12, lw=.5, zorder=1)
        lo, hi = part.hoeffding_band(delta)
        ax.fill_between(part.steps, values(lo), values(hi), color=col, alpha=.3, lw=0, zorder=2)
        ax.plot(part.steps, values(hi), color=col, lw=.8, zorder=2)  # band edges stay visible over the seeds
        ax.plot(part.steps, values(lo), color=col, lw=.8, zorder=2)
        ax.plot(part.steps, values(part.mean()), color=col, lw=2.2, zorder=3)
        eps = lc.hoeffding_eps(m, delta, len(part.steps))
        ax.set_title(f"first {m} seeds: ε = ±{eps:.3f}", loc="left")
        _steps_axis(ax)
    if not _individual_gap_axis(axes[0, 0], curve):  # sharey: one zoom for every panel
        _zoom_log(axes[0, 0], curve.gaps[:max_lines])
    axes[0, 0].set_ylabel("gap  g = 1 − J*/J")
    handles = [matplotlib.lines.Line2D([], [], color=col, lw=2.2),
               matplotlib.patches.Patch(color=col, alpha=.2),
               matplotlib.lines.Line2D([], [], color=MUTED, alpha=.5, lw=1)]
    fig.legend(handles, ["mean gap of the first N seeds",
                         f"{100 * (1 - delta):g}% Hoeffding band, simultaneous over checkpoints",
                         f"individual seeds (at most {max_lines} drawn)"],
               loc="upper center", bbox_to_anchor=(.5, 0), ncol=3)
    fig.tight_layout()
    return fig


def plot_group_means(curves, ax=None, checkpoint=-1, delta=0.05):
    """Means of disjoint groups of N seeds against N, inside the all-seed mean ± Hoeffding eps(N)."""
    ax = _ax(ax)
    for i, c in enumerate(curves):
        col = color(c.name)
        g = c.gaps[:, checkpoint]
        full = float(g.mean())
        sizes = [2**k for k in range(int(np.log2(len(g))) + 1)]
        for N in sizes:
            means = g[:(len(g) // N) * N].reshape(-1, N).mean(axis=1)
            ax.scatter(np.full(len(means), N * 1.12**i), means, s=9, color=col, alpha=.45, lw=0, zorder=3,
                       label=f"{label(c.name)}: mean of one group of N seeds" if N == 1 else None)
        n = np.logspace(0, np.log10(len(g)), 200)
        eps = np.array([lc.hoeffding_eps(k, delta) for k in n])
        ax.fill_between(n, np.clip(full - eps, 0, 1), np.clip(full + eps, 0, 1), color=col, alpha=.12, lw=0,
                        label=f"{label(c.name)}: all-seed mean ± {100 * (1 - delta):g}% Hoeffding ε(N)")
        ax.axhline(full, color=col, ls="--", lw=1.2, label=f"{label(c.name)}: mean of all {len(g)} seeds = {full:.4f}")
    ax.set_xscale("log")
    ax.set_ylim(-.02, 1.02)
    name = "" if len(curves) >= 2 else f": {label(curves[0].name)}"
    _finish(ax, curves, f"Group means against seeds per group{name}",
            f"step {_steps_label(curves[0].steps[checkpoint])}; disjoint groups, so every dot is an independent estimate",
            xlabel="seeds per group N (log scale)", ylabel="mean gap of the group", legend_below=True)
    return ax


def plot_group_deviation(curves, ax=None, checkpoint=-1, delta=0.05):
    """How far each disjoint group's mean lands from the all-seed mean, against N, on log-log axes.

    The Hoeffding eps(N) is the straight line of slope -1/2; the dots are the observed distances.
    Groups exactly on the all-seed mean are drawn on the bottom edge."""
    ax = _ax(ax)
    floor = 1e-6
    for i, c in enumerate(curves):
        col = color(c.name)
        g = c.gaps[:, checkpoint]
        full = float(g.mean())
        sizes = [2**k for k in range(int(np.log2(len(g))))]  # leave out N = all seeds: distance 0
        for N in sizes:
            means = g[:(len(g) // N) * N].reshape(-1, N).mean(axis=1)
            ax.scatter(np.full(len(means), N * 1.12**i), np.maximum(np.abs(means - full), floor), s=9, color=col,
                       alpha=.45, lw=0, zorder=3,
                       label=f"{label(c.name)}: |group mean − all-seed mean|" if N == 1 else None)
    n = np.logspace(0, np.log10(max(len(c.gaps) for c in curves)), 200)
    ax.plot(n, [lc.hoeffding_eps(k, delta) for k in n], color=INK, lw=1.4,
            label=f"{100 * (1 - delta):g}% Hoeffding ε(N), slope −1/2")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _zoom_log(ax, [y for col in ax.collections for y in col.get_offsets()[:, 1]])
    _finish(ax, curves, "Distance of a group mean from the all-seed mean",
            f"step {_steps_label(curves[0].steps[checkpoint])}; disjoint groups of N seeds",
            xlabel="seeds per group N (log scale)", ylabel="distance (log scale)", legend_below=True)
    return ax


# -- the full report ------------------------------------------------------------------------------


def _save(fig, out: Path, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(out / f"{stem}.png", bbox_inches="tight")  # tight: keeps a legend placed below the axes
    fig.savefig(out / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


def make_report(runs: list[tuple[lc.LearningCurves, dict, dict]], out: Path, delta: float = 0.05,
                linear_floor: float | None = None) -> dict:
    """All figures and metrics for a set of runs on the same problem.

    ``runs`` holds (curves, arrays, meta) per algorithm, as returned by ``rollouts.load``.
    Writes PNG + PDF figures, summary.json and summary.md to ``out``; returns the summary.
    """
    apply_style()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    benchmarks.problem_report(runs, out / 'benchmark')
    curves = [c for c, _, _ in runs]
    if any("training_stage_reward" in arrays for _, arrays, _ in runs):
        fig, ax = plt.subplots(figsize=(7.2, 4.2))
        plot_training_rewards(runs, ax)
        _save(fig, out, "training_stage_reward")


    fig, ax = plt.subplots(figsize=(6.4, 5.0))  # taller: its legend sits below the axes
    plot_learning_curves(curves, ax, delta, linear_floor)
    _save(fig, out, "learning_curves")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    plot_unstable_fraction(curves, ax)
    _save(fig, out, "unstable_fraction")

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    plot_final_ecdf(curves, ax, linear_floor=linear_floor)
    _save(fig, out, "final_gap_ecdf")

    summary = {"problem": runs[0][2]["problem"], "problem_params": runs[0][2].get("problem_params", {}),
               "gamma": runs[0][2]["gamma"], "J_star": runs[0][2]["J_star"], "K_star": runs[0][2]["K_star"],
               "best_linear_gap": linear_floor, "algorithms": {}}
    for c, arrays, meta in runs:
        stem = c.name
        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        plot_runs(c, ax)
        _save(fig, out, f"{stem}_runs")

        fig, ax = plt.subplots(figsize=(6.4, 3.8))
        plot_running_means(c, ax, delta=delta)
        _save(fig, out, f"{stem}_running_means")

        s = c.summary(delta)
        if c.gains is not None:
            # the bias-variance split expands the gap around an optimal *gain*; it exists only where
            # the run saved a curvature, i.e. where the optimal policy is linear
            linear_optimum = meta.get("curvature") is not None
            names = [r"$K_x$", r"$K_z$"] if meta["problem"] == "lqi" else None
            fig, ax = plt.subplots(figsize=(6.4, 3.8))
            plot_gains(c, meta["K_star"], ax, names, optimal=linear_optimum)
            _save(fig, out, f"{stem}_gains")

            if linear_optimum:
                fig, ax = plt.subplots(figsize=(6.4, 3.8))
                plot_bias_variance(c, meta["K_star"], meta["curvature"], ax)
                _save(fig, out, f"{stem}_bias_variance")
                bv = c.bias_variance(meta["K_star"], meta["curvature"])
                s["final_bias_term"] = float(bv["bias_term"][-1])
                s["final_variance_term"] = float(bv["variance_term"][-1])
                s["final_predicted_gap"] = float(bv["predicted_gap"][-1])

        if "final_abs_state" in arrays:
            fig, ax = plt.subplots(figsize=(6.4, 3.8))
            plot_seed_metric(c.steps, np.maximum(arrays["final_abs_state"], 1e-16), c.name,
                             "Residual state", "|x| after the 5000-step evaluation", ax, logy=True)
            _save(fig, out, f"{stem}_residual_state")
            s["final_median_residual_state"] = float(np.median(arrays["final_abs_state"][:, -1]))
        if "visited_frac" in arrays:
            s["final_mean_visited_state_cells"] = float(arrays["visited_frac"][:, -1].mean())
        s["wall_seconds"] = meta.get("wall_seconds")
        summary["algorithms"][c.name] = s

    if len(curves) >= 2:
        summary["orderings"] = {}
        for i, c1 in enumerate(curves):
            for c2 in curves[i + 1 :]:
                same_grid = np.array_equal(c1.steps, c2.steps)
                x, y = lc.align(c1, c2)
                # name the pair so that the claim tested is "lower final mean gap <= higher"
                a, b = (x, y) if x.mean()[-1] <= y.mean()[-1] else (y, x)
                exp = lc.expected_ordered(a, b)
                conf = lc.confidently_ordered(a, b, delta)
                band = lc.band_separated(a, b)
                summary["orderings"][f"{a.name} <= {b.name}"] = {
                    "checkpoints": "identical" if same_grid else "step-hold on the union of checkpoints",
                    "band_separated_final": bool(band[-1]),
                    "expected_ordered_final": bool(exp[-1]),
                    "confidently_ordered_final": bool(conf[-1]),
                    "floor_ordered": bool(lc.floor_ordered(a, b)),
                    "crossing_step_band": lc.crossing_time(a.steps, band),
                    "crossing_step_expected": lc.crossing_time(a.steps, exp),
                    "crossing_step_confident": lc.crossing_time(a.steps, conf),
                }

    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float))
    (out / "summary.md").write_text(_summary_markdown(summary))
    return summary


def _summary_markdown(summary: dict) -> str:
    params = summary.get("problem_params") or {}
    spec = "".join(f", {k} = {v}" for k, v in params.items())
    lines = [f"# Run summary: {summary['problem'].upper()}{spec}, gamma = {summary['gamma']}", "",
             f"J* = {summary['J_star']:.6f}, K* = {np.round(summary['K_star'], 6).tolist()}", ""]
    if summary.get("best_linear_gap") is not None:
        lines[-1:-1] = [f"best gap of any linear policy u = -Kx: {summary['best_linear_gap']:.4g}"]
    for name, s in summary["algorithms"].items():
        lines.append(f"## {label(name)}  (M = {s['n_seeds']}, {s['final_step']:,.0f} steps per seed)")
        lo, hi = s["final_hoeffding_band"]
        lines.append(f"- final mean gap {s['final_mean_gap']:.4g} ± {s['final_se']:.2g} (SE); "
                     f"Hoeffding band [{lo:.4f}, {hi:.4f}] (half-width {s['hoeffding_half_width']:.4f})")
        med, q25, q75 = s["final_median_iqr"]
        mn, mx = s["final_min_max"]
        lines.append(f"- median {med:.4g} (IQR {q25:.4g}–{q75:.4g}); min {mn:.4g}, max {mx:.4g}")
        lines.append(f"- floor estimate {s['floor_estimate']:.4g}; infinite-cost fraction {s['final_infinite_cost_fraction']:.3f}"
                     + (f"; unstable fraction {s['final_unstable_fraction']:.3f}" if "final_unstable_fraction" in s else ""))
        for k, v in s.items():
            if k.startswith("reached_gap_"):
                thr = k.removeprefix("reached_gap_")
                med_steps = s.get(f"median_steps_to_gap_{thr}")
                lines.append(f"- reached gap ≤ {thr}: {v:.2%} of seeds" + (f", median {med_steps:,.0f} steps" if med_steps else ""))
        if "final_mean_gain" in s:
            lines.append(f"- final gain mean {np.round(s['final_mean_gain'], 4).tolist()}, sd {np.round(s['final_gain_std'], 4).tolist() if s['final_gain_std'] else None}")
        if "final_predicted_gap" in s:
            lines.append(f"- predicted gap (bias {s['final_bias_term']:.4g} + variance {s['final_variance_term']:.4g}) = {s['final_predicted_gap']:.4g}")
        if "final_median_residual_state" in s:
            cells = s.get("final_mean_visited_state_cells")
            lines.append(f"- median residual |state| {s['final_median_residual_state']:.3g}"
                         + (f"; visited state cells {cells:.2%}" if cells is not None else ""))
        lines.append(f"- wall time {s['wall_seconds']:.1f} s")
        lines.append("")
    for pair, o in summary.get("orderings", {}).items():
        lines.append(f"## Ordering {pair}")
        lines.extend(f"- {k}: {v}" for k, v in o.items())
        lines.append("")
    return "\n".join(lines)

LABELS['ppo-lg-published'] = 'PPO-LG (published implementation)'
ALGO_SLOT['ppo-lg-published'] = 2


# ================================================================================================
# Data-dependent axis limits
# Data-dependent plot limits without clipping finite observations.
# ================================================================================================


def adaptive_y(ax, values, scale='auto', padding=.08):
    """Fit all finite values, padding in axis coordinates; return the chosen scale.

    Auto uses linear axes for narrow ranges, log for positive data spanning two
    orders of magnitude, and symlog for signed/zero data with the same spread.
    Reference lines are deliberately excluded from the fit.
    """
    data = np.asarray(values, dtype=float).reshape(-1)
    data = data[np.isfinite(data)]
    if not data.size:
        return ax.get_yscale()
    nonzero = np.abs(data[data != 0])
    broad = bool(nonzero.size and nonzero.max() / nonzero.min() >= 100)
    if scale == 'auto':
        scale = ('log' if np.all(data > 0) else 'symlog') if broad else 'linear'
    if scale == 'log' and np.any(data <= 0):
        raise ValueError('Log scale requires strictly positive values; use symlog for zero or negative values')
    if scale == 'symlog':
        threshold = float(nonzero.min()) if nonzero.size else 1.0
        ax.set_yscale(scale, linthresh=threshold)
    else:
        ax.set_yscale(scale)
    transform = ax.yaxis.get_transform()
    lo, hi = transform.transform([data.min(), data.max()])
    span = hi - lo
    margin = padding * span if span else max(abs(lo) * .05, 1e-6)
    bounds = transform.inverted().transform([lo - margin, hi + margin])
    ax.set_ylim(*bounds)
    return scale
