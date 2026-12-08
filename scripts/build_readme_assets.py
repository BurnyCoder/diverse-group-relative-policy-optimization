# /// script
# requires-python = ">=3.11"
# dependencies = ["matplotlib>=3.9"]
# ///
"""Regenerate every README number, table, figure and summary image from the notebook outputs.

Usage:  uv run scripts/build_readme_assets.py
(uv reads the inline dependency block above, PEP 723: https://docs.astral.sh/uv/guides/scripts/)

Data flow:
  notebook .ipynb (saved outputs of the March 2025 pilot run)
    -> parse_notebook   per-step TRL logs, logged samples, environment banner
    -> summarize        results/pilot_50_steps/*.csv|json|md
    -> plots            assets/pilot_training_curves.png, assets/pilot_correctness.png
    -> summary_images   assets/dgrpo_x_summary.png, assets/dgrpo_poster.{pdf,png}
    -> readme_splice    README.md blocks between <!-- BEGIN:... --> / <!-- END:... --> markers
"""

from pathlib import Path  # OS-independent paths

from readme_assets import parse_notebook, plots, readme_splice, summarize, summary_images

ROOT = Path(__file__).resolve().parent.parent  # repository root (this file lives in scripts/)
NOTEBOOK = ROOT / "Diverse_Group_Relative_Policy_Optimization_(DGRPO).ipynb"
RESULTS = ROOT / "results" / "pilot_50_steps"  # raw + derived pilot results
ASSETS = ROOT / "assets"  # images embedded in README.md


def main() -> None:
    notebook = parse_notebook.load_notebook(NOTEBOOK)  # phase 1: raw logs
    runs = parse_notebook.parse_training_runs(notebook)
    samples = parse_notebook.parse_samples(notebook)
    environment = parse_notebook.parse_environment(notebook)

    summary = summarize.summarize_runs(runs, samples, environment)  # phase 2: statistics
    summarize.write_results(runs, samples, summary, RESULTS)

    written = plots.save_figures(runs, summary, ASSETS)  # phase 3: result figures
    written += summary_images.save_summary_images(runs, summary, samples, ASSETS)  # phase 4: X image + poster

    # Phase 5: refresh the generated README blocks (highlights, results table, examples, environment).
    readme_splice.splice_file(ROOT / "README.md", summarize.readme_blocks(samples, summary))
    for path in written:
        print(f"wrote {path.relative_to(ROOT)}")
    print(f"wrote {RESULTS.relative_to(ROOT)}/ and refreshed README.md blocks")


if __name__ == "__main__":
    main()
