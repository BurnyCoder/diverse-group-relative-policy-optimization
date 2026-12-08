"""Phase 2: turn the parsed pilot logs into summary statistics and README markdown.

Local: per-run descriptive statistics, confidence intervals, a counterfactual check of the format
regexes, and the markdown blocks (highlights, results table, examples, environment) spliced into
README.md.
Global: this is the only place where README numbers are computed; the plots, the X/Twitter image
and the poster all read the dict returned by summarize_runs(), so they cannot disagree.
"""

import csv  # writes the per-step training logs as CSV
import json  # writes summary/examples as JSON
import math  # floor() and sqrt()
import random  # seeded resampling for the bootstrap
import re  # number extraction and the notebook's format regexes
import statistics  # mean, stdev and the normal quantile (NormalDist)
from pathlib import Path  # output paths

# Column that carries the correctness signal in each run. In GRPO it is the plain exact-match
# reward (2.0 per correct completion, averaged over the group); in DGRPO it is exact-match plus the
# Method 1 rarity bonus, so its raw value is NOT comparable across runs.
CORRECTNESS_COLUMN = {"grpo": "rewards/correctness_reward_func", "dgrpo": "rewards/dgrpo_reward_func"}
# Reward functions shared by both runs; their sum is comparable across runs.
FORMAT_COLUMNS = ["rewards/xmlcount_reward_func", "rewards/soft_format_reward_func",
                  "rewards/strict_format_reward_func", "rewards/int_reward_func"]
GROUP_SIZE = 8  # GRPOConfig(num_generations=8) in the notebook (.py:640)
CORRECT_REWARD = 2.0  # reward for an exact-match correct answer (.py:273 and .py:530)
INT_REWARD = 0.5  # int_reward_func pays 0.5 per all-digit answer (.py:280)
Z95 = statistics.NormalDist().inv_cdf(0.975)  # two-sided 95% normal quantile, ~1.95996
# The notebook's format regexes, copied verbatim (.py:286 and .py:293); re.match is called without flags.
STRICT_FORMAT = r"^<reasoning>\n.*?\n</reasoning>\n<answer>\n.*?\n</answer>\n$"
SOFT_FORMAT = r"<reasoning>.*?</reasoning>\s*<answer>.*?</answer>"
# Per-step metrics that mean the same thing in both runs, with their display names.
COMPARABLE = {"any_correct": "Steps with ≥1 exact-match-correct completion (of 8)",
              "correct": "Exact-match-correct completions per step (of 8)",
              "format_reward": "Format reward per step (xmlcount + soft + strict + int)",
              "completion_length": "Completion length (tokens, group mean)",
              "kl": "KL divergence to the reference model"}


def wilson_interval(successes: int, trials: int, z: float = Z95) -> tuple:
    """Wilson score interval for a binomial proportion.

    Wilson (1927), https://doi.org/10.1080/01621459.1927.10502953 ; recommended over the Wald
    interval for small n by Brown, Cai & DasGupta (2001), https://doi.org/10.1214/ss/1009213286
    """
    p = successes / trials  # observed proportion
    denom = 1 + z * z / trials  # shrinkage denominator
    centre = (p + z * z / (2 * trials)) / denom  # interval centre, pulled towards 1/2
    half = z * math.sqrt(p * (1 - p) / trials + z * z / (4 * trials * trials)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)  # clamp float error into [0, 1]


def paired_bootstrap(diffs: list, n_boot: int = 10_000, seed: int = 0) -> tuple:
    """Mean of paired differences and its 95% percentile-bootstrap interval.

    Percentile bootstrap: Efron & Tibshirani (1993), An Introduction to the Bootstrap, ch. 13.
    Resamples training steps with replacement; assumes steps are exchangeable, which ignores the
    autocorrelation of a training run, so the interval is optimistic rather than conservative.
    """
    rng = random.Random(seed)  # fixed seed: identical intervals on every rebuild
    n = len(diffs)
    means = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_boot))  # bootstrap distribution
    return statistics.mean(diffs), (means[int(0.025 * n_boot)], means[int(0.975 * n_boot) - 1])


def correct_completions(run: str, value: float) -> int:
    """Number of exact-match-correct completions (out of GROUP_SIZE) behind one logged step value.

    TRL logs each reward function's mean over the step's completions (pinned source, line 533:
    https://github.com/huggingface/trl/blob/e95f9fb74a3c3647b86f251b7e230ec51c64b72b/trl/trainer/grpo_trainer.py#L533).
    GRPO: value = 2.0*k/8, so k = 4*value exactly.
    DGRPO: value = (2.0*k + 0.5*B)/8 with summed bonus B in [0, k), so 4*value = k + B/4 and
    floor(4*value) = k whenever B < 4 (always true for k <= 4). The 1e-9 absorbs float rounding.
    """
    scaled = value * GROUP_SIZE / CORRECT_REWARD  # = k (+ B/4 for DGRPO)
    return round(scaled) if run == "grpo" else math.floor(scaled + 1e-9)


def digit_answers(row: dict) -> int:
    """All-digit answers at a step, recovered from int_reward_func's group mean (0.5 each)."""
    return round(row["rewards/int_reward_func"] * GROUP_SIZE / INT_REWARD)


def last_number_match(extracted: str, answer: str) -> bool:
    """Lenient check: the last number in the extracted answer equals the ground truth.

    Mirrors the "flexible-extract" idea of EleutherAI lm-evaluation-harness's GSM8K task (take the
    last number in the output): https://github.com/EleutherAI/lm-evaluation-harness/tree/main/lm_eval/tasks/gsm8k
    """
    numbers = re.findall(r"-?\d[\d,]*(?:\.\d+)?", extracted)  # integers, 1,500-style, decimals
    return bool(numbers) and float(numbers[-1].replace(",", "")) == float(answer.replace(",", ""))


def format_regex_counterfactual(samples: list) -> dict:
    """How many logged responses each format regex matches as written vs. with re.DOTALL.

    Python's '.' does not match a newline unless re.DOTALL is set
    (https://docs.python.org/3/library/re.html#re.DOTALL), and the <reasoning> blocks span lines.
    """
    def count(pattern, flags=0):
        return sum(bool(re.match(pattern, s["response"], flags)) for s in samples)
    return {"soft": {"as_written": count(SOFT_FORMAT), "with_dotall": count(SOFT_FORMAT, re.DOTALL)},
            "strict": {"as_written": count(STRICT_FORMAT), "with_dotall": count(STRICT_FORMAT, re.DOTALL)}}


def per_step_metrics(run: str, rows: list) -> dict:
    """{metric: per-step values} for the metrics in COMPARABLE."""
    correct = [correct_completions(run, r[CORRECTNESS_COLUMN[run]]) for r in rows]
    return {"any_correct": [int(c > 0) for c in correct], "correct": correct,
            "format_reward": [sum(r[c] for c in FORMAT_COLUMNS) for r in rows],
            "completion_length": [r["completion_length"] for r in rows],
            "kl": [r["kl"] for r in rows]}


def _mean_sd(values) -> dict:
    # Sample standard deviation (n-1) of per-step values; describes step-to-step spread.
    return {"mean": statistics.mean(values), "sd": statistics.stdev(values)}


def summarize_runs(runs: dict, samples: list = (), environment: dict = None) -> dict:
    """Compute every number the README, figures and summary images use."""
    out = {"runs": {}, "environment": environment or {}}
    metrics = {name: per_step_metrics(name, run["rows"]) for name, run in runs.items()}
    for name, run in runs.items():
        rows, m, column = run["rows"], metrics[name], CORRECTNESS_COLUMN[name]
        n, k_any = len(rows), sum(metrics[name]["any_correct"])
        # Reward the DGRPO bonus added per completion, on steps where at least one was correct.
        bonus = [r[column] - CORRECT_REWARD * c / GROUP_SIZE for r, c in zip(rows, m["correct"]) if c > 0]
        out["runs"][name] = {
            "n_steps": n, "wall_clock": run["wall_clock"],
            "steps_any_correct": k_any, "steps_any_correct_ci95": wilson_interval(k_any, n),
            "correct_completions": sum(m["correct"]), "completions": n * GROUP_SIZE,
            # Consistency check of the inferred counts: a correct GSM8K answer is all digits, so it
            # can never exceed the all-digit answers counted by int_reward_func at the same step.
            "correct_le_digit_answers_all_steps": all(c <= digit_answers(r) for c, r in zip(m["correct"], rows)),
            "total_reward": _mean_sd([r["reward"] for r in rows]),
            "bonus_per_completion_on_correct_steps": statistics.mean(bonus) if bonus else 0.0,
            **{key: _mean_sd(m[key]) for key in COMPARABLE},
            # How many steps each reward function returned a non-zero group mean.
            "steps_fired": {c.split("/", 1)[1]: sum(1 for r in rows if r[c] != 0) for c in FORMAT_COLUMNS + [column]},
        }
    # Paired per-step differences DGRPO - GRPO: same seed, same 50 prompts in the same order.
    out["paired_difference"] = {}
    for key in COMPARABLE:
        mean, ci = paired_bootstrap([d - g for d, g in zip(metrics["dgrpo"][key], metrics["grpo"][key])])
        out["paired_difference"][key] = {"mean": mean, "ci95": ci}
    # Leading steps whose logged metrics are identical in both runs (same prompts, same weights).
    identical = 0
    for a, b in zip(runs["grpo"]["rows"], runs["dgrpo"]["rows"]):
        if a["reward"] != b["reward"] or a["completion_length"] != b["completion_length"]:
            break
        identical += 1
    out["identical_leading_steps"] = identical
    out["samples"] = {"n": len(samples), "exact_match": sum(s["exact_match"] for s in samples),
                      "last_number_match": sum(last_number_match(s["extracted"], s["answer"]) for s in samples),
                      "format_regex": format_regex_counterfactual(samples)}
    return out


def _pct(x: float) -> str:
    return f"{100 * x:.0f}%"  # whole-percent formatting used throughout


def _diff(summary: dict, key: str, fmt: str, scale: float = 1, unit: str = "") -> str:
    """'+0.12 (95% CI −0.20 to +0.44)' for the paired DGRPO − GRPO difference of one metric."""
    d = summary["paired_difference"][key]
    lo, hi = (scale * v for v in d["ci95"])
    return f"{scale * d['mean']:+{fmt}}{unit} (95% CI {lo:+{fmt}} to {hi:+{fmt}}{unit})"


def pilot_table_markdown(summary: dict) -> str:
    """The results table spliced into README.md between the pilot_table markers."""
    g, d = summary["runs"]["grpo"], summary["runs"]["dgrpo"]

    def ms(stat, fmt=".3f"):  # "mean ± sd" cell
        return f"{stat['mean']:{fmt}} ± {stat['sd']:{fmt}}"

    def any_correct(r):  # "20/50 = 40% (Wilson 95% CI 28–54%)" cell
        lo, hi = r["steps_any_correct_ci95"]
        return f"{r['steps_any_correct']}/{r['n_steps']} = {_pct(r['steps_any_correct'] / r['n_steps'])} (95% CI {_pct(lo)}–{_pct(hi)})"

    def fired(r):
        return f"{r['steps_fired']['soft_format_reward_func']}/{r['n_steps']}, {r['steps_fired']['strict_format_reward_func']}/{r['n_steps']}"

    rows = [
        (COMPARABLE["any_correct"], any_correct(g), any_correct(d), _diff(summary, "any_correct", ".0f", 100, " pp")),
        (COMPARABLE["correct"] + ", mean ± SD (total)", f"{ms(g['correct'], '.2f')} ({g['correct_completions']}/{g['completions']})",
         f"{ms(d['correct'], '.2f')} ({d['correct_completions']}/{d['completions']})¹", _diff(summary, "correct", ".2f")),
        (COMPARABLE["format_reward"], ms(g["format_reward"]), ms(d["format_reward"]), _diff(summary, "format_reward", ".3f")),
        (COMPARABLE["completion_length"], ms(g["completion_length"], ".1f"), ms(d["completion_length"], ".1f"),
         _diff(summary, "completion_length", ".1f")),
        (COMPARABLE["kl"], ms(g["kl"], ".4f"), ms(d["kl"], ".4f"), _diff(summary, "kl", ".4f")),
        ("Total reward per step (what each run optimised)", ms(g["total_reward"]), ms(d["total_reward"]),
         "not comparable: DGRPO's includes the bonus"),
        ("Rarity bonus per completion on steps with ≥1 correct", "n/a", f"{d['bonus_per_completion_on_correct_steps']:.3f}", "n/a"),
        ("Steps where `soft_format` / `strict_format` reward was non-zero", fired(g), fired(d), "both never fired"),
        (f"Wall-clock for {g['n_steps']} steps, 1× {summary['environment'].get('gpu', 'GPU')}", g["wall_clock"], d["wall_clock"], ""),
    ]
    check = "passes" if d["correct_le_digit_answers_all_steps"] else "FAILS"
    lines = ["| Metric (mean ± SD over 50 training steps, 1 seed, GSM8K train prompts) | GRPO | DGRPO (Method 1) "
             "| DGRPO − GRPO, paired per step (bootstrap 95% CI) |", "|---|---|---|---|"]
    lines += [f"| {m} | {a} | {b} | {c} |" for m, a, b, c in rows]
    lines += ["", f"¹ DGRPO logs exact-match reward and bonus as one number, so its correct count is inferred as "
              f"⌊4 × logged value⌋ (exact while the summed bonus at a step is below 4). Check: every inferred count is "
              f"≤ the number of all-digit answers that `int_reward_func` logged at that step; this {check} on all "
              f"{d['n_steps']} steps. The first {summary['identical_leading_steps']} steps logged identical metrics "
              f"in both runs, consistent with both runs seeing the same prompts in the same order (the pairing "
              f"assumption behind the last column)."]
    return "\n".join(lines)


def highlights_markdown(summary: dict) -> str:
    """Positive and negative results, each with the numbers that support it."""
    g, d, s = summary["runs"]["grpo"], summary["runs"]["dgrpo"], summary["samples"]
    rx, env = s["format_regex"], summary["environment"]
    return "\n".join([
        f"- ✅ **DGRPO Method 1 trains end to end.** It plugs into TRL's `GRPOTrainer` as one more reward function, "
        f"with no trainer changes. {d['n_steps']} steps took {d['wall_clock']}, against {g['wall_clock']} for GRPO "
        f"(1× {env.get('gpu', 'GPU')}). *Existence result.*",
        f"- ➖ **No detectable accuracy difference in the pilot.** {g['steps_any_correct']}/{g['n_steps']} (GRPO) vs "
        f"{d['steps_any_correct']}/{d['n_steps']} (DGRPO) training steps had at least one correct completion: DGRPO − GRPO = "
        f"{_diff(summary, 'any_correct', '.0f', 100, ' pp')}. With one seed, 50 steps and training prompts only, "
        f"this rules out neither a gain nor a loss.",
        f"- ➖ **The rarity bonus was small.** On steps with a correct answer it added "
        f"{d['bonus_per_completion_on_correct_steps']:.3f} reward per completion on average; a correct answer earns 2.0.",
        f"- ❌ **The correctness reward (shared by both runs) is far too strict.** Exact string match counted "
        f"{s['exact_match']}/{s['n']} of the GRPO run's logged answers as correct. A last-number check counts "
        f"{s['last_number_match']}/{s['n']}. Most \"wrong\" answers were right, but written as a sentence.",
        f"- ❌ **Two of the five reward functions never fired** ({g['steps_fired']['soft_format_reward_func']}/{g['n_steps']} "
        f"steps, both runs). Counterfactual on the logged answers: `soft_format_reward_func`'s regex matches "
        f"{rx['soft']['as_written']}/{s['n']} as written and {rx['soft']['with_dotall']}/{s['n']} with `re.DOTALL`. "
        f"The strict regex still matches only {rx['strict']['with_dotall']}/{s['n']} with `re.DOTALL`, because it "
        f"also demands exact newlines.",
        "- ❔ **The diversity hypothesis is untested.** No diversity metric was measured, Method 2 has no code, and "
        "neither trained adapter was evaluated on held-out problems.",
    ])


def environment_markdown(summary: dict) -> str:
    """Hardware and software of the pilot run, as recorded in the notebook's logs."""
    e = summary["environment"]
    rows = [("Run date (W&B run id)", e.get("run_date")), ("GPU", f"{e.get('gpu')} ({e.get('gpu_memory_gb')} GB visible)"),
            ("Unsloth", e.get("unsloth")), ("TRL", f"{e.get('trl')} (commit `{(e.get('trl_commit') or '')[:7]}`)"),
            ("Transformers", e.get("transformers")), ("vLLM", e.get("vllm")), ("PyTorch", e.get("torch")),
            ("CUDA toolkit", e.get("cuda_toolkit")), ("Weights & Biases", e.get("wandb")),
            ("Weights served by vLLM", f"`{e.get('base_model_vllm')}`"),
            ("Trainable LoRA parameters", e.get("trainable_parameters")), ("Training examples per run", e.get("num_examples"))]
    return "\n".join(["| Item | Value from the run log |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rows])


def _clip(text: str, limit: int = 70) -> str:
    one_line = " ".join(text.split()).replace("|", "\\|")  # single line, escape table pipes
    return one_line if len(one_line) <= limit else one_line[: limit - 1] + "…"


def pick_examples(samples: list) -> list:
    """First exact match, first correct-but-verbose false negative, first wrong answer."""
    def first(pred):
        return next(s for s in samples if pred(s))
    return [("Counted correct (exact match)", first(lambda s: s["exact_match"])),
            ("Correct answer, counted wrong (exact match fails, last number matches)",
             first(lambda s: not s["exact_match"] and last_number_match(s["extracted"], s["answer"])
                   and "\n" not in s["extracted"])),
            ("Wrong answer, counted wrong",
             first(lambda s: not last_number_match(s["extracted"], s["answer"]) and "\n" not in s["extracted"]))]


def examples_markdown(samples: list, summary: dict) -> str:
    """Concrete input/output examples spliced into README.md between the pilot_examples markers."""
    s = summary["samples"]
    parts = [f"At every step the GRPO run printed the first of its 8 completions ({s['n']} samples); the DGRPO run "
             f"printed none. The notebook's exact-match reward counted **{s['exact_match']}/{s['n']}** of them correct. "
             f"A lenient check (the last number in the answer equals the ground truth, the idea behind "
             f"lm-evaluation-harness's GSM8K `flexible-extract`) counts **{s['last_number_match']}/{s['n']}**.", ""]
    for title, ex in pick_examples(samples):
        verdict = "✅ reward 2.0" if ex["exact_match"] else "❌ reward 0.0"
        parts += [f"**{title}** (step {ex['step']})", "",
                  f"- **Question:** {' '.join(ex['question'].split())}",
                  f"- **Ground truth:** `{ex['answer']}`",
                  f"- **Extracted answer:** `{' '.join(ex['extracted'].split())}`, {verdict}", "",
                  "<details><summary>Full model response</summary>", "", "```text",
                  ex["response"].strip(), "```", "", "</details>", ""]
    parts += ["<details><summary>All logged samples</summary>", "",
              "| Step | Ground truth | Extracted answer (truncated) | Exact match | Last-number match |",
              "|---|---|---|---|---|"]
    parts += [f"| {x['step']} | {x['answer']} | {_clip(x['extracted'])} | {'✅' if x['exact_match'] else '❌'} | "
              f"{'✅' if last_number_match(x['extracted'], x['answer']) else '❌'} |" for x in samples]
    parts += ["", "</details>"]
    return "\n".join(parts)


def readme_blocks(samples: list, summary: dict) -> dict:
    """{marker name: generated markdown} for readme_splice."""
    return {"highlights": highlights_markdown(summary), "pilot_table": pilot_table_markdown(summary),
            "pilot_examples": examples_markdown(samples, summary), "environment": environment_markdown(summary)}


def write_results(runs: dict, samples: list, summary: dict, out_dir: Path) -> None:
    """Write raw per-step logs and derived summaries to results/pilot_50_steps/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, run in runs.items():
        with open(out_dir / f"{name}_training_log.csv", "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(run["rows"][0]))  # header from first row
            writer.writeheader()
            writer.writerows(run["rows"])
    dump = {"indent": 2, "ensure_ascii": False}  # readable, UTF-8 (answers contain € etc.)
    (out_dir / "summary.json").write_text(json.dumps(summary, **dump) + "\n", encoding="utf-8")
    (out_dir / "examples.json").write_text(json.dumps(samples, **dump) + "\n", encoding="utf-8")
    for name, block in readme_blocks(samples, summary).items():  # the same markdown README.md receives
        (out_dir / f"{name}.md").write_text(block + "\n", encoding="utf-8")
