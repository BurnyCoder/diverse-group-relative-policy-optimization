"""Phase 3: result figures for the README (and reusable panels for the summary images).

Local: draws per-step training curves and confidence-interval bar charts with matplotlib.
Global: every value comes from the parsed logs / summary dict, never typed by hand. The draw_*
functions take an Axes so summary_images.py can reuse the same panels on the X image and poster.
Palette: categorical slots 1-2 of the dataviz reference palette (blue/orange), validated for
colour-vision deficiency; orange is below 3:1 contrast, so every chart is direct-labelled and the
README carries the same numbers as a table.
"""

import matplotlib

matplotlib.use("Agg")  # file-only backend: no display needed (https://matplotlib.org/stable/users/explain/figure/backends.html)
import matplotlib.pyplot as plt  # noqa: E402  (pyplot must be imported after choosing the backend)
import matplotlib.ticker  # noqa: E402  PercentFormatter for 0-100% axes

from . import summarize  # noqa: E402  correct_completions() and column names

COLORS = {"grpo": "#257de0", "dgrpo": "#f47230"}  # series colour follows the run, everywhere
LABELS = {"grpo": "GRPO", "dgrpo": "DGRPO (Method 1)"}
TEXT, MUTED, GRID = "#191919", "#666666", "#e6e6e6"  # text inks and a recessive grid
WINDOW = 10  # trailing rolling-mean window (steps) used to show the trend under noisy per-step values

plt.rcParams.update({  # one shared style for every figure (https://matplotlib.org/stable/users/explain/customizing.html)
    "font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": TEXT, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "figure.facecolor": "white", "savefig.facecolor": "white",
})


def rolling_mean(values, window=WINDOW):
    """Trailing mean over the last `window` values (shorter at the start)."""
    return [sum(values[max(0, i - window + 1): i + 1]) / len(values[max(0, i - window + 1): i + 1])
            for i in range(len(values))]


def metric_series(runs: dict) -> dict:
    """{metric title: {run: per-step values}} for the four curve metrics comparable across runs."""
    metrics = {name: summarize.per_step_metrics(name, run["rows"]) for name, run in runs.items()}
    keys = ["correct", "format_reward", "completion_length", "kl"]  # any_correct is binary: shown as bars
    return {summarize.COMPARABLE[k]: {name: m[k] for name, m in metrics.items()} for k in keys}


def draw_curve(ax, steps, per_run: dict, title: str, label_ends: bool = False):
    """Raw per-step values (thin, faint) plus the 10-step trailing mean (2 px) for each run."""
    ends = {}  # last trend value per run, for the direct labels
    for name, values in per_run.items():
        ax.plot(steps, values, color=COLORS[name], linewidth=0.8, alpha=0.35)  # raw, recessive
        trend = rolling_mean(values)
        ax.plot(steps, trend, color=COLORS[name], linewidth=2, label=f"{LABELS[name]}, {WINDOW}-step trailing mean")
        ends[name] = trend[-1]
    if label_ends:  # direct labels at the right end of each trend line; text stays in text ink
        low, high = ax.get_ylim()
        close = abs(ends["grpo"] - ends["dgrpo"]) < 0.06 * (high - low)  # labels would collide
        upper = max(ends, key=ends.get)  # the run whose line ends higher gets the upper label
        for name, y in ends.items():
            nudge = (7 if name == upper else -7) if close else 0  # points; separates colliding labels
            ax.annotate(LABELS[name].split(" ")[0], (steps[-1], y), xytext=(4, nudge),
                        textcoords="offset points", va="center", color=TEXT, fontsize=10,
                        annotation_clip=False)
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.set_xlabel("Training step")
    ax.set_xlim(steps[0], steps[-1])


def draw_training_curves(axes, runs: dict):
    """Fill a 2x2 grid of Axes with the four comparable per-step metrics."""
    steps = [r["step"] for r in runs["grpo"]["rows"]]
    for ax, (title, per_run) in zip(axes.flat, metric_series(runs).items()):
        draw_curve(ax, steps, per_run, title, label_ends=True)
    axes.flat[0].set_ylim(bottom=0)  # counts start at zero


def draw_ci_bars(ax, labels, successes, trials, colors, title):
    """Proportions as bars from 0 with Wilson 95% CI whiskers and a k/n label on each bar."""
    props = [k / n for k, n in zip(successes, trials)]
    cis = [summarize.wilson_interval(k, n) for k, n in zip(successes, trials)]
    err = [[p - lo for p, (lo, _) in zip(props, cis)], [hi - p for p, (_, hi) in zip(props, cis)]]
    x = range(len(labels))
    ax.bar(x, props, color=colors, width=0.6, zorder=2)
    ax.errorbar(x, props, yerr=err, fmt="none", ecolor=TEXT, elinewidth=1.2, capsize=6, zorder=3)
    for i, (k, n, (_, hi)) in enumerate(zip(successes, trials, cis)):  # label above the whisker
        ax.text(i, hi + 0.03, f"{k}/{n} = {100 * k / n:.0f}%", ha="center", color=TEXT, fontsize=10)
    ax.set_xticks(list(x), labels)
    ax.set_ylim(0, 1.05)  # full 0-100% scale: no truncated axis
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    ax.set_title(title, loc="left", fontsize=11, color=TEXT)
    ax.grid(axis="x", visible=False)


def draw_steps_with_correct(ax, summary: dict, title: str = "Steps with ≥1 correct completion (95% Wilson CI)"):
    """GRPO vs DGRPO: share of training steps with >= 1 exact-match-correct completion."""
    runs = summary["runs"]
    draw_ci_bars(ax, [LABELS["grpo"], LABELS["dgrpo"]],
                 [runs["grpo"]["steps_any_correct"], runs["dgrpo"]["steps_any_correct"]],
                 [runs["grpo"]["n_steps"], runs["dgrpo"]["n_steps"]],
                 [COLORS["grpo"], COLORS["dgrpo"]], title)


def draw_reward_strictness(ax, summary: dict, title: str = None):
    """The 50 logged GRPO answers scored by exact match vs the last-number rule."""
    s = summary["samples"]
    draw_ci_bars(ax, ["Exact match\n(the training reward)", "Last number\nequals ground truth"],
                 [s["exact_match"], s["last_number_match"]], [s["n"], s["n"]],
                 [COLORS["grpo"], COLORS["grpo"]],
                 title or f"{s['n']} logged GRPO answers judged correct (95% Wilson CI)")


def save_figures(runs: dict, summary: dict, out_dir) -> list:
    """Write the README figures; returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5), constrained_layout=True)
    draw_training_curves(axes, runs)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncol=2, frameon=False)  # below the grid
    fig.suptitle("Pilot run: GRPO vs DGRPO, Qwen2.5-3B-Instruct on 50 GSM8K train prompts, 1 seed "
                 "(faint lines = raw per-step values)", fontsize=12, color=TEXT)
    curves = out_dir / "pilot_training_curves.png"
    fig.savefig(curves, dpi=150)
    plt.close(fig)

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    draw_steps_with_correct(left, summary)
    draw_reward_strictness(right, summary)
    bars = out_dir / "pilot_correctness.png"
    fig.savefig(bars, dpi=150)
    plt.close(fig)
    return [curves, bars]
