"""Tests for the README asset builder (scripts/readme_assets).

Local: checks the notebook parser, the statistics helpers and the README splicer.
Global: every number in README.md is produced by these modules from the saved outputs of
`Diverse_Group_Relative_Policy_Optimization_(DGRPO).ipynb`, so a parsing or statistics bug here
would silently corrupt the README. Run: `uv run --with pytest --with matplotlib pytest tests -q`.
"""

import csv  # stdlib reader for the committed per-step training logs
import json  # stdlib reader for the committed summary.json

import pytest  # pytest provides fixtures, approx() and raises()

from conftest import REPO_ROOT  # absolute repo root, defined once in conftest.py
from readme_assets import parse_notebook, readme_splice, summarize  # modules under test

# The notebook whose saved cell outputs hold the 50-step GRPO vs DGRPO pilot run.
NOTEBOOK = REPO_ROOT / "Diverse_Group_Relative_Policy_Optimization_(DGRPO).ipynb"


@pytest.fixture(scope="module")
def notebook():
    """Load the notebook JSON once for all tests in this module (it is ~0.5 MB)."""
    return parse_notebook.load_notebook(NOTEBOOK)


@pytest.fixture(scope="module")
def runs(notebook):
    """Parsed per-step training logs keyed by run name ("grpo", "dgrpo")."""
    return parse_notebook.parse_training_runs(notebook)


def test_both_runs_parse_to_50_steps(runs):
    # The pilot used max_steps=50 (test_training_args), so each TRL table must have 50 rows.
    assert set(runs) == {"grpo", "dgrpo"}
    for run in runs.values():
        assert [row["step"] for row in run["rows"]] == list(range(1, 51))


def test_columns_are_normalised(runs):
    # TRL prints "rewards / <func>"; the DGRPO lambda prints as a blank name, which the
    # parser must rename so the correctness(+bonus) signal is addressable in both runs.
    expected_common = {"step", "training_loss", "reward", "reward_std", "completion_length", "kl",
                       "rewards/xmlcount_reward_func", "rewards/soft_format_reward_func",
                       "rewards/strict_format_reward_func", "rewards/int_reward_func"}
    assert expected_common | {"rewards/correctness_reward_func"} == set(runs["grpo"]["rows"][0])
    assert expected_common | {"rewards/dgrpo_reward_func"} == set(runs["dgrpo"]["rows"][0])


def test_wall_clock_is_parsed(runs):
    # The TRL progress header reads "[50/50 mm:ss, Epoch 1/1]"; both runs took several minutes.
    for run in runs.values():
        minutes, seconds = run["wall_clock"].split(":")
        assert 1 <= int(minutes) <= 59 and 0 <= int(seconds) <= 59


def test_samples_are_parsed_with_ground_truth(notebook):
    # correctness_reward_func prints one Question/Answer/Response/Extracted block per step
    # (GRPO run only); every block must have a non-empty question, answer and response.
    samples = parse_notebook.parse_samples(notebook)
    assert len(samples) >= 10
    for sample in samples:
        assert sample["question"] and sample["answer"] and sample["response"]
        # exact_match must reproduce the notebook's own rule: extracted answer == ground truth.
        assert sample["exact_match"] == (sample["extracted"] == sample["answer"])


def test_environment_is_parsed(notebook):
    # The Unsloth banner in the run log records the hardware and library versions.
    env = parse_notebook.parse_environment(notebook)
    assert env["gpu"].startswith("NVIDIA")
    for key in ("unsloth", "transformers", "vllm", "torch", "wandb", "run_date"):
        assert env[key]


def test_wilson_interval_matches_known_value():
    # Textbook check: Wilson 95% interval for 5/10 is (0.2366, 0.7634).
    low, high = summarize.wilson_interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)


def test_wilson_interval_edges():
    # The Wilson interval stays inside [0, 1] even at 0/n and n/n, unlike the Wald interval.
    assert summarize.wilson_interval(0, 50)[0] == pytest.approx(0.0, abs=1e-12)
    assert summarize.wilson_interval(50, 50)[1] == pytest.approx(1.0, abs=1e-12)


def test_paired_bootstrap_is_deterministic_and_brackets_mean():
    # Same seed -> same interval (byte-identical rebuilds); the interval must contain the mean.
    diffs = [0, 1, -1, 2, 0, 1, 0, -2, 1, 1]
    mean, (low, high) = summarize.paired_bootstrap(diffs)
    assert summarize.paired_bootstrap(diffs) == (mean, (low, high))
    assert low <= mean <= high
    # A constant difference has a zero-width interval at that constant.
    assert summarize.paired_bootstrap([0.5] * 20) == (0.5, (0.5, 0.5))


def test_inferred_correct_counts_are_consistent(runs):
    # A correct GSM8K answer is all digits, so the inferred correct count at a step can never exceed
    # the all-digit answers int_reward_func counted at that step (a falsifiable check of the inference).
    for name, run in runs.items():
        column = summarize.CORRECTNESS_COLUMN[name]
        for row in run["rows"]:
            assert summarize.correct_completions(name, row[column]) <= summarize.digit_answers(row)


def test_format_regexes_fail_without_dotall(notebook):
    # The notebook's format rewards never fired; the counterfactual must show the soft regex
    # matches nothing as written but most responses once '.' may cross newlines.
    check = summarize.format_regex_counterfactual(parse_notebook.parse_samples(notebook))
    assert check["soft"]["as_written"] == 0 and check["strict"]["as_written"] == 0
    assert check["soft"]["with_dotall"] > check["soft"]["as_written"]


def test_summary_counts_match_rows(runs):
    # steps_any_correct must equal the number of steps whose correctness column is positive.
    summary = summarize.summarize_runs(runs)
    for name, run in runs.items():
        column = summarize.CORRECTNESS_COLUMN[name]
        expected = sum(1 for row in run["rows"] if row[column] > 0)
        assert summary["runs"][name]["steps_any_correct"] == expected
        assert summary["runs"][name]["n_steps"] == 50


def test_committed_csvs_match_committed_summary():
    # The committed CSVs and summary.json must agree, so a stale results/ folder fails the tests.
    results = REPO_ROOT / "results" / "pilot_50_steps"
    summary = json.loads((results / "summary.json").read_text(encoding="utf-8"))
    for name, column in summarize.CORRECTNESS_COLUMN.items():
        with open(results / f"{name}_training_log.csv", newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))  # one dict per training step, values as strings
        assert len(rows) == summary["runs"][name]["n_steps"] == 50
        assert sum(float(row[column]) > 0 for row in rows) == summary["runs"][name]["steps_any_correct"]


def test_splice_only_touches_marked_block():
    text = "intro\n<!-- BEGIN:demo -->\nold\n<!-- END:demo -->\noutro\n"
    out = readme_splice.splice(text, "demo", "new line")
    assert out == "intro\n<!-- BEGIN:demo -->\nnew line\n<!-- END:demo -->\noutro\n"
    # Splicing the same content again is a no-op (idempotent builds give an empty git diff).
    assert readme_splice.splice(out, "demo", "new line") == out


def test_splice_requires_markers():
    with pytest.raises(ValueError):
        readme_splice.splice("no markers here", "demo", "x")
