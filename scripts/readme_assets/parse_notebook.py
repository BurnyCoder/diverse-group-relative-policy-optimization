"""Phase 1: read the pilot run's raw logs out of the notebook's saved cell outputs.

Local: parses the TRL training tables (HTML), the printed reward-function samples (stdout),
the Unsloth/W&B banners (environment) and the progress-bar wall-clock.
Global: the notebook was run once on Colab (March 2025) and its outputs are the only record of
the GRPO vs DGRPO pilot, so they are the raw data that every README number is derived from.
Notebook format reference: https://nbformat.readthedocs.io/en/latest/format_description.html
"""

import json  # .ipynb files are JSON documents
import re  # regular expressions for the banner lines and sample blocks
from html.parser import HTMLParser  # stdlib HTML tokenizer, enough for TRL's simple <table>
from pathlib import Path  # path type accepted by load_notebook

# Which training function each run's cell calls; used to label tables by cell source, not index.
RUN_MARKERS = {"grpo": "train_grpo()", "dgrpo": "train_dgrpo()"}
# TRL names a reward column f"rewards/{reward_func.__name__}" (pinned source, line 538:
# https://github.com/huggingface/trl/blob/e95f9fb74a3c3647b86f251b7e230ec51c64b72b/trl/trainer/grpo_trainer.py#L538).
# A lambda's __name__ is "<lambda>", which the notebook's HTML table writes unescaped, so an HTML
# parser reads it as a tag and the header text is just "rewards /". In the DGRPO run that lambda
# wraps dgrpo_reward_func.
BLANK_REWARD_COLUMN = {"grpo": "rewards/correctness_reward_func", "dgrpo": "rewards/dgrpo_reward_func"}


class _TableParser(HTMLParser):
    """Collect the text of every <td>/<th> cell, row by row, from one HTML table."""

    def __init__(self):
        super().__init__()  # initialise HTMLParser's internal buffers
        self.rows = []  # finished rows, each a list of cell strings
        self._row = None  # cells of the row being read, None outside a <tr>
        self._cell = None  # text of the cell being read, None outside a <td>/<th>

    def handle_starttag(self, tag, attrs):
        if tag == "tr":  # a new table row starts
            self._row = []
        elif tag in ("td", "th"):  # a new cell starts; accumulate its text
            self._cell = ""

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._row is not None:  # close the cell into the row
            self._row.append(self._cell.strip())
            self._cell = None
        elif tag == "tr" and self._row is not None:  # close the row into the table
            self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:  # only keep text that sits inside a cell
            self._cell += data


def load_notebook(path: Path) -> dict:
    """Return the notebook as a dict (nbformat v4: {"cells": [...], ...})."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _cell_source(cell: dict) -> str:
    # nbformat stores source as a list of lines (or one string); join to one string.
    return "".join(cell.get("source", ""))


def _run_cell(notebook: dict, run: str) -> dict:
    """Find the code cell that trains `run` by the training call in its source."""
    for cell in notebook["cells"]:
        source = _cell_source(cell)
        # The function definitions also contain the names, so require an output-bearing call cell.
        if cell["cell_type"] == "code" and RUN_MARKERS[run] in source and cell.get("outputs"):
            if f"def {RUN_MARKERS[run][:-2]}" not in source:  # skip the cell defining the function
                return cell
    raise ValueError(f"no executed cell calls {RUN_MARKERS[run]}")


def _html_outputs(cell: dict):
    # Rich outputs keep HTML under data["text/html"]; TRL's live table is one of them.
    for output in cell["outputs"]:
        html = output.get("data", {}).get("text/html")
        if html:
            yield "".join(html)


def _stdout(cell: dict) -> str:
    # Concatenate all stdout stream chunks in order; stderr (progress bars, warnings) is skipped.
    return "".join("".join(o["text"]) for o in cell["outputs"]
                   if o.get("output_type") == "stream" and o.get("name") == "stdout")


def _normalise_column(header: str, run: str) -> str:
    """Map TRL's display headers to stable snake_case keys."""
    if header.startswith("rewards /"):  # per-reward-function columns
        name = header[len("rewards /"):].strip()
        return f"rewards/{name}" if name else BLANK_REWARD_COLUMN[run]
    return header.strip().lower().replace(" ", "_")  # "Training Loss" -> "training_loss"


def parse_training_runs(notebook: dict) -> dict:
    """Return {run: {"rows": [ {column: value} per step ], "wall_clock": "mm:ss"}}."""
    runs = {}
    for run in RUN_MARKERS:
        cell = _run_cell(notebook, run)
        # The TRL table is the HTML output whose header row contains "Training Loss".
        html = next(h for h in _html_outputs(cell) if "Training Loss" in h)
        parser = _TableParser()
        parser.feed(html)  # tokenise the HTML into rows of cell strings
        header, *body = parser.rows
        columns = [_normalise_column(h, run) for h in header]
        rows = []
        for cells in body:
            if cells and cells[0].isdigit():  # data rows start with the integer step
                row = {c: float(v) for c, v in zip(columns, cells)}
                row["step"] = int(row["step"])  # steps are integers, keep them exact
                rows.append(row)
        # Progress header "[50/50 08:36, Epoch 1/1]" -> elapsed time "08:36".
        wall_clock = re.search(r"\[\d+/\d+ ([\d:]+)", html).group(1)
        runs[run] = {"rows": rows, "wall_clock": wall_clock}
    return runs


def extract_xml_answer(text: str) -> str:
    """Copy of the notebook's answer extractor (.py:263): text between <answer> and </answer>."""
    answer = text.split("<answer>")[-1]
    answer = answer.split("</answer>")[0]
    return answer.strip()


# correctness_reward_func (.py:272) prints:
#   print('-'*20, f"Question:\n{q}", f"\nAnswer:\n{a}", f"\nResponse:\n{r}", f"\nExtracted:\n{e}")
# print() joins its arguments with single spaces, hence the " \n" before each label.
_SAMPLE = re.compile(r"-{20} Question:\n(?P<question>.*?) \nAnswer:\n(?P<answer>.*?) \n"
                     r"Response:\n(?P<response>.*?) \nExtracted:\n", re.DOTALL)


def parse_samples(notebook: dict) -> list:
    """Return the logged (question, ground truth, first completion) samples of the GRPO run."""
    samples = []
    for match in _SAMPLE.finditer(_stdout(_run_cell(notebook, "grpo"))):
        response = match["response"]
        # Recompute the extracted answer from the response (the printed "Extracted:" block is
        # followed by unrelated log lines, so re-deriving it is more reliable than slicing).
        extracted = extract_xml_answer(response)
        samples.append({"step": len(samples) + 1, "question": match["question"].strip(),
                        "answer": match["answer"].strip(), "response": response,
                        "extracted": extracted,
                        # The notebook's reward: 2.0 iff extracted == answer (exact string match).
                        "exact_match": extracted == match["answer"].strip()})
    return samples


def parse_environment(notebook: dict) -> dict:
    """Hardware, library versions and run metadata from the GRPO run's log banners."""
    cell = _run_cell(notebook, "grpo")
    # Search every stream (stdout + stderr banners) and the W&B HTML widgets of that cell.
    log = "".join("".join(o["text"]) for o in cell["outputs"] if o.get("output_type") == "stream")
    log += "".join(_html_outputs(cell))

    def find(pattern):  # first capture group of `pattern` in the log, or None
        match = re.search(pattern, log)
        return match.group(1) if match else None

    return {
        "gpu": find(r"(NVIDIA [\w-]+)\. Num GPUs"),
        "gpu_memory_gb": find(r"Max memory: ([\d.]+) GB"),
        "unsloth": find(r"Unsloth (\d[\d.]*): Fast"),
        "transformers": find(r"Transformers: ([\d.]+)\."),
        "vllm": find(r"vLLM: ([\d.]+)\."),
        "torch": find(r"Torch: ([\w.+]+)\."),
        "cuda_toolkit": find(r"CUDA Toolkit: ([\d.]+)\."),
        "wandb": find(r"wandb version ([\d.]+)"),
        "base_model_vllm": find(r"vLLM loading ([\w./-]+) with"),
        "trainable_parameters": find(r"Trainable parameters = ([\d,]+)/"),
        "num_examples": find(r"Num examples = (\d+)"),
        # W&B run directory "run-20250323_232806-..." encodes the start date.
        "run_date": "{}-{}-{}".format(*re.search(r"run-(\d{4})(\d{2})(\d{2})_", log).groups()),
        # The pip-install cell's log shows which TRL commit and version were actually installed.
        **_installed_trl(notebook),
    }


def _installed_trl(notebook: dict) -> dict:
    log = json.dumps(notebook)  # search every cell's outputs at once
    commit = re.search(r"huggingface/trl\.git to commit (\w+)", log)
    version = re.search(r"trl==([\w.]+)\)", log)
    return {"trl_commit": commit.group(1) if commit else None, "trl": version.group(1) if version else None}
