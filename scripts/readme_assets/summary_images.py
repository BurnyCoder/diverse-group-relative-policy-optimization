"""Phase 4: one-image summaries of the project, an X/Twitter card and a NeurIPS-style poster.

Local: lays out text, formulas (matplotlib mathtext) and the result panels from plots.py.
Global: all numbers are read from the summary dict built by summarize.py, so the images stay
consistent with README.md and results/.
Sizes: X card 1600x900 px, 16:9, an aspect ratio X supports for images
(https://business.x.com/en/help/campaign-setup/creative-ad-specifications); poster 140 x 90 cm
landscape, the NeurIPS 2026 main-conference maximum (https://neurips.cc/Conferences/2026/PosterInstructions).
"""

import textwrap  # wraps prose to the column width

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # boxes and arrows of the pipeline

from . import plots, summarize  # shared colours, result panels and example selection
from .plots import COLORS, MUTED, TEXT

REPO = "github.com/BurnyCoder/diverse-group-relative-policy-optimization"
AUTHOR = "Libor “Burny” Burian · Hypercurious Lab · burian.lib@gmail.com"
NO_DATE = {"CreationDate": None}  # PDF metadata without a timestamp keeps rebuilds byte-identical
CM = 1 / 2.54  # inches per centimetre
POSTER_SIZE = (140 * CM, 90 * CM)  # NeurIPS 2026 main-conference maximum, landscape

# Formulas as matplotlib mathtext (https://matplotlib.org/stable/users/explain/text/mathtext.html).
GRPO_ADVANTAGE = r"$A_i = \frac{r_i - \mathrm{mean}(r_1,\dots,r_G)}{\mathrm{std}(r_1,\dots,r_G)}$"
M1_REWARD = r"$r_i' = r_i + \alpha\,\max\left(0,\ 1 - p_i/\bar{p}\right)$   if $o_i$ is correct,   $\alpha = 0.5$"
M2_RARITY = (r"$\mathrm{rarity}_i = 1 - \frac{\overline{\mathrm{sim}}_i}{\max_k \overline{\mathrm{sim}}_k}$,"
             r"   $\overline{\mathrm{sim}}_i = \frac{1}{G}\sum_j \cos(v_i, v_j)$")
M2_SCORE = r"$s_i = (1-\lambda)\,\hat{r}_i + \lambda\,\mathrm{rarity}_i$,   $A_i = \frac{s_i - \mathrm{mean}(s)}{\mathrm{std}(s)}$"


def headline_numbers(summary: dict) -> dict:
    """The handful of numbers quoted in the summary images, formatted once."""
    g, d = summary["runs"]["grpo"], summary["runs"]["dgrpo"]
    diff, s = summary["paired_difference"]["any_correct"], summary["samples"]  # DGRPO − GRPO, paired by step
    return {
        "g_any": f"{g['steps_any_correct']}/{g['n_steps']}", "d_any": f"{d['steps_any_correct']}/{d['n_steps']}",
        "diff": f"{100 * diff['mean']:+.0f} pp",
        "diff_ci": f"{100 * diff['ci95'][0]:+.0f} to {100 * diff['ci95'][1]:+.0f} pp",
        "bonus": f"{d['bonus_per_completion_on_correct_steps']:.3f}",
        "exact": f"{s['exact_match']}/{s['n']}", "lenient": f"{s['last_number_match']}/{s['n']}",
        "soft": g["steps_fired"]["soft_format_reward_func"], "n": g["n_steps"],
        "g_clock": g["wall_clock"], "d_clock": d["wall_clock"],
    }


class Flow:
    """Places text blocks top-down in one column of a figure, measuring each block's height."""

    def __init__(self, fig, x: float, y: float, width_in: float):
        self.fig, self.x, self.y, self.width_in = fig, x, y, width_in  # y = cursor (figure fraction)
        self.renderer = fig.canvas.get_renderer()  # Agg renderer, used to measure text extents

    def _chars(self, size: float) -> int:
        return int(self.width_in * 72 / (0.52 * size))  # ~0.52 em average glyph width (DejaVu Sans)

    def _place(self, text: str, size: float, gap_in: float, **kw):
        artist = self.fig.text(self.x, self.y, text, fontsize=size, va="top", color=kw.pop("color", TEXT), **kw)
        height = artist.get_window_extent(self.renderer).height / self.fig.bbox.height  # fraction of figure
        self.y -= height + gap_in / self.fig.get_figheight()  # move the cursor below the block
        return artist

    def para(self, text: str, size: float, gap_in: float = 0.25, **kw):
        return self._place(textwrap.fill(text, self._chars(size)), size, gap_in, linespacing=1.35, **kw)

    def math(self, formula: str, size: float, gap_in: float = 0.3):
        return self._place(formula, size, gap_in)

    def heading(self, text: str, size: float, gap_in: float = 0.2):
        return self._place(textwrap.fill(text, self._chars(size * 1.1)), size, gap_in,
                           fontweight="bold", color=COLORS["grpo"])

    def bullets(self, items, size: float, gap_in: float = 0.15):
        for item in items:  # hanging bullets: wrap the text, then prefix the first line
            body = textwrap.fill(item, self._chars(size) - 2, subsequent_indent="   ")
            self._place("•  " + body, size, gap_in, linespacing=1.35)

    def axes_rect(self, height_in: float, gap_in: float = 0.3):
        """Reserve a block of the column for plots; returns [left, bottom, width, height] fractions."""
        h = height_in / self.fig.get_figheight()
        rect = [self.x, self.y - h, self.width_in / self.fig.get_figwidth(), h]
        self.y -= h + gap_in / self.fig.get_figheight()
        return rect


def scale_axes_text(ax, title: float, ticks: float, text: float):
    """Resize a reused plots.py panel's title, tick labels, axis labels and annotations."""
    # plots.py titles are left-aligned, which matplotlib stores separately from the centre title;
    # wrap them so long titles stay inside their panel at poster size.
    ax.set_title(textwrap.fill(ax.get_title(loc="left"), 40), loc="left", fontsize=title, color=TEXT)
    ax.tick_params(labelsize=ticks)
    for label in (ax.xaxis.label, ax.yaxis.label, *ax.texts):  # ax.texts includes annotations
        label.set_fontsize(text)


def draw_pipeline(ax, size: float):
    """GRPO/DGRPO training loop as six boxes in a snake: sample -> score -> normalise -> update."""
    ax.set_axis_off()
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 2)
    boxes = [  # (x centre, y centre, label, differs between GRPO and DGRPO?)
        (0.5, 1.5, "GSM8K prompt\n+ format instructions", False),
        (1.5, 1.5, "Policy: Qwen2.5-3B-Instruct\n4-bit + LoRA (Unsloth)", False),
        (2.5, 1.5, "Sample G = 8\ncompletions (vLLM)", False),
        (2.5, 0.5, "Rewards: format +\nexact-match correctness\n+ DGRPO rarity bonus", True),
        (1.5, 0.5, "Group-normalised\nadvantages A_i", False),
        (0.5, 0.5, "Policy-gradient update\n+ KL penalty, β = 0.04\n(TRL GRPOTrainer)", False),
    ]
    for x, y, label, hot in boxes:
        ax.add_patch(FancyBboxPatch((x - 0.45, y - 0.36), 0.9, 0.72, boxstyle="round,pad=0.02",
                                    facecolor="#fde6d8" if hot else "#e3eefb",
                                    edgecolor=COLORS["dgrpo"] if hot else COLORS["grpo"], linewidth=3))
        ax.text(x, y, label, ha="center", va="center", fontsize=size, color=TEXT)
    links = [((0.95, 1.5), (1.05, 1.5)), ((1.95, 1.5), (2.05, 1.5)), ((2.5, 1.14), (2.5, 0.86)),
             ((2.05, 0.5), (1.95, 0.5)), ((1.05, 0.5), (0.95, 0.5)), ((0.5, 0.86), (1.15, 1.14))]
    for start, end in links:
        ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>", mutation_scale=30, color=MUTED, linewidth=2.5))


def save_x_card(summary: dict, path) -> None:
    """1600x900 px summary card for an X/Twitter post."""
    h = headline_numbers(summary)
    fig = plt.figure(figsize=(16, 9), dpi=100)
    fig.text(0.03, 0.95, "DGRPO: paying GRPO for rare correct solutions", fontsize=30, fontweight="bold", va="top", color=TEXT)
    fig.text(0.03, 0.885, f"{AUTHOR.rsplit(' · ', 1)[0]}  ·  {REPO}", fontsize=14, va="top", color=MUTED)

    left = Flow(fig, 0.03, 0.82, 6.6)
    left.heading("Idea", 18)
    left.para("GRPO scores 8 sampled answers per question relative to each other, which tends to reinforce "
              "correct answers the model already finds likely (He et al., 2025). DGRPO adds a bonus for correct "
              "answers the model finds unlikely.", 14)
    left.math(GRPO_ADVANTAGE, 18)
    left.para("Method 1 (implemented): token-probability rarity bonus", 13, gap_in=0.1, fontweight="bold")
    left.math(M1_REWARD, 15)
    left.para("Method 2 (proposed, not yet implemented): rarity from embedding cosine similarity, "
              "mixed with the reward by a weight λ.", 13)
    left.heading("Pilot (50 steps, 1 seed, Qwen2.5-3B, GSM8K)", 16)
    left.bullets([f"No detectable difference: {h['g_any']} (GRPO) vs {h['d_any']} (DGRPO) steps with a correct "
                  f"answer (DGRPO − GRPO {h['diff']}, 95% CI {h['diff_ci']}).",
                  f"The exact-match reward is too strict: {h['exact']} logged answers counted correct, "
                  f"{h['lenient']} by a last-number check.",
                  "Diversity was not measured yet, so the hypothesis is still untested."], 13)

    plots.draw_steps_with_correct(fig.add_axes([0.50, 0.12, 0.22, 0.60]), summary,
                                  "Steps with ≥1 correct answer\n(95% Wilson CI)")
    plots.draw_reward_strictness(fig.add_axes([0.76, 0.12, 0.22, 0.60]), summary,
                                 f"{summary['samples']['n']} logged GRPO answers judged\ncorrect (95% Wilson CI)")
    fig.text(0.03, 0.03, "Work in progress. Numbers generated from the notebook's run logs by "
             "scripts/build_readme_assets.py.", fontsize=11, color=MUTED)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def save_poster(runs: dict, summary: dict, samples: list, pdf_path, png_path) -> None:
    """140 x 90 cm landscape poster, three columns (vector PDF + a downscaled PNG for the README)."""
    h, env = headline_numbers(summary), summary["environment"]
    fig = plt.figure(figsize=POSTER_SIZE)
    width_in = POSTER_SIZE[0]
    body, small, head = 34, 28, 48  # font sizes in points: body text, notes, section headings
    col_w = 0.30 * width_in  # column width in inches; columns start at x = 0.02, 0.35, 0.68
    # Title band.
    fig.patches.append(FancyBboxPatch((0, 0.885), 1, 0.115, boxstyle="square,pad=0", transform=fig.transFigure,
                                      facecolor="#e3eefb", edgecolor="none", zorder=-1))
    fig.text(0.5, 0.978, "Diverse Group Relative Policy Optimization (DGRPO)", fontsize=100, fontweight="bold",
             ha="center", va="top", color=TEXT)
    fig.text(0.5, 0.937, "Upweighting rare, accurate solutions for STEM and art", fontsize=54, ha="center", va="top", color=TEXT)
    fig.text(0.5, 0.905, f"{AUTHOR}   ·   {REPO}   ·   work in progress", fontsize=34, ha="center", va="top", color=MUTED)

    # Column 1: motivation, background and the two methods.
    c1 = Flow(fig, 0.02, 0.86, col_w)
    c1.heading("1  Motivation", head)
    c1.para("Reinforcement learning with verifiable rewards, such as GRPO, raises the chance that one sampled "
            "answer is correct. Later studies report that it also narrows what the model produces: base models "
            "solve more problems than their RL-trained versions when many samples are allowed (large-k pass@k; "
            "Yue et al., 2025), and GRPO reinforces already-likely correct solutions more than rare ones "
            "(He et al., 2025). Discovery in science, mathematics, coding and art needs the rare correct solution too.", body)
    c1.para("Question: can GRPO's advantage be reshaped so the model is also paid for correct solutions it rarely produces?",
            body, fontstyle="italic")
    c1.heading("2  Background: GRPO (Shao et al., 2024)", head)
    c1.para("For each question q, sample G outputs from the current policy, score each with a reward r_i, and "
            "normalise within the group, so no value network is needed:", body)
    c1.math(GRPO_ADVANTAGE, 48)
    c1.para("The general GRPO objective is PPO's clipped surrogate plus a KL penalty to a reference model. The "
            "pinned TRL version takes one gradient step per batch, so the probability ratio is 1 and the clip is inactive.", body)
    c1.heading("3  DGRPO Method 1: token-probability rarity (implemented)", head)
    c1.para("For every correct completion o_i, compute its mean per-token probability p_i under the current policy; "
            "p̄ is the mean of p_i over the group's correct completions. Correct completions less likely than "
            "average get up to α extra reward; incorrect ones are unchanged:", body)
    c1.math(M1_REWARD, 42)
    c1.para("It is one more TRL reward function, so it reaches the policy through GRPO's usual group normalisation.", body)
    c1.heading("4  DGRPO Method 2: embedding rarity (proposed, not implemented)", head)
    c1.para("Embed each solution (v_i), measure its mean cosine similarity to the group, and mix rarity with the "
            "min-max-normalised reward r̂_i using a diversity weight λ ∈ [0, 1]:", body)
    c1.math(M2_RARITY, 42)
    c1.math(M2_SCORE, 42)

    # Column 2: training loop, pilot setup and training curves.
    c2 = Flow(fig, 0.35, 0.86, col_w)
    c2.heading("5  Training loop", head)
    draw_pipeline(fig.add_axes(c2.axes_rect(7.5, gap_in=0.1)), 24)
    c2.para("Orange box: the only component that differs between the GRPO and DGRPO runs.", small, color=MUTED)
    c2.heading("6  Pilot run", head)
    c2.bullets([f"Qwen2.5-3B-Instruct, 4-bit + LoRA r = 64 (Unsloth); {env.get('num_examples', '?')} GSM8K training "
                f"prompts; {h['n']} steps; 8 completions per prompt; learning rate 5e-6; one seed.",
                f"1× {env.get('gpu', 'GPU')}: {h['g_clock']} (GRPO) and {h['d_clock']} (DGRPO) per run; "
                f"TRL GRPOTrainer, vLLM {env.get('vllm', '?')}, Unsloth {env.get('unsloth', '?')}."], body)
    c2.heading("7  Results: training curves", head)
    grid = c2.axes_rect(c2.y * POSTER_SIZE[1] - 1.6)  # fill the rest of the column
    axes = fig.subplots(2, 2, gridspec_kw={"left": grid[0] + 0.02, "right": grid[0] + grid[2],
                                           "bottom": grid[1] + 0.025, "top": grid[1] + grid[3] - 0.04,
                                           "hspace": 0.5, "wspace": 0.42})  # room for 2-line titles and end labels
    plots.draw_training_curves(axes, runs)
    for ax in axes.flat:
        scale_axes_text(ax, 24, 22, 22)
    axes.flat[0].legend(fontsize=20, frameon=False, loc="upper left")

    # Column 3: correctness bars, findings, an example, limitations, references.
    c3 = Flow(fig, 0.68, 0.86, col_w)
    c3.heading("7  Results: correctness", head)
    bars = c3.axes_rect(7.0, gap_in=0.9)
    half = bars[2] / 2
    for i, draw in enumerate([plots.draw_steps_with_correct, plots.draw_reward_strictness]):
        ax = fig.add_axes([bars[0] + 0.025 + i * half, bars[1], half - 0.035, bars[3] - 0.03])
        draw(ax, summary, ["Steps with ≥1 correct answer", "Logged GRPO answers judged correct"][i])
        scale_axes_text(ax, 24, 20, 22)
    c3.bullets([f"No detectable accuracy difference: {h['g_any']} (GRPO) vs {h['d_any']} (DGRPO) steps with a "
                f"correct completion (DGRPO − GRPO {h['diff']}, paired bootstrap 95% CI {h['diff_ci']}).",
                f"The rarity bonus was small: {h['bonus']} extra reward per completion on steps with a correct "
                "answer (a correct answer earns 2.0).",
                f"The exact-match reward is too strict: {h['exact']} logged GRPO answers counted correct; "
                f"{h['lenient']} by a last-number check.",
                f"Two of five reward functions never fired ({h['soft']}/{h['n']} steps): their regexes lack re.DOTALL."], body)
    _, example = summarize.pick_examples(samples)[1]  # a correct answer that exact match rejects
    c3.heading(f"8  Example (step {example['step']})", head)
    c3.para(f"Q: {' '.join(example['question'].split())}", small)
    c3.para(f"Ground truth: {example['answer']}   ·   extracted answer: “{' '.join(example['extracted'].split())}” "
            "→ reward 0 (exact match fails)", small)
    c3.heading("9  Limitations and next steps", head)
    c3.bullets(["50 steps, one seed, training prompts only, no held-out evaluation and no diversity metric: "
                "the core hypothesis is untested.",
                "Next: fix the rewards, implement Method 2, evaluate on GSM8K test with pass@k and "
                "solution-diversity metrics over several seeds, then scale up."], body)
    c3.para("References: Shao et al. 2024 (arXiv:2402.03300) · DeepSeek-AI 2025 (arXiv:2501.12948) · Yue et al. 2025 "
            "(arXiv:2504.13837) · He, Fried & Welleck 2025 (arXiv:2506.02355) · Cobbe et al. 2021, GSM8K "
            "(arXiv:2110.14168). Related diversity methods: DRA-GRPO (arXiv:2505.09655), DARLING (arXiv:2509.02534), "
            "DQO (arXiv:2509.04784).", 24, color=MUTED)
    fig.savefig(pdf_path, metadata=NO_DATE)
    fig.savefig(png_path, dpi=36)  # 1984 x 1275 px: legible in the README, small in git
    plt.close(fig)


def save_summary_images(runs: dict, summary: dict, samples: list, out_dir) -> list:
    """Write the X card and the poster; returns their paths."""
    out_dir.mkdir(parents=True, exist_ok=True)
    x_card, pdf, png = out_dir / "dgrpo_x_summary.png", out_dir / "dgrpo_poster.pdf", out_dir / "dgrpo_poster.png"
    save_x_card(summary, x_card)
    save_poster(runs, summary, samples, pdf, png)
    return [x_card, pdf, png]
