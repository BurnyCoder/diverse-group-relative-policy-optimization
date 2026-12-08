"""Phase 5: replace generated blocks inside README.md.

Local: swaps the text between `<!-- BEGIN:name -->` and `<!-- END:name -->` for new content.
Global: lets the hand-written README carry script-generated tables and examples, so rerunning
`uv run scripts/build_readme_assets.py` refreshes every number without touching the prose.
"""

import re  # locate the marker pair
from pathlib import Path  # README path


def splice(text: str, name: str, content: str) -> str:
    """Return `text` with the block named `name` replaced by `content` (markers kept)."""
    begin, end = f"<!-- BEGIN:{name} -->", f"<!-- END:{name} -->"
    pattern = re.compile(re.escape(begin) + r".*?" + re.escape(end), re.DOTALL)  # non-greedy block
    if not pattern.search(text):
        raise ValueError(f"README is missing the {begin} ... {end} markers")
    # A function replacement keeps backslashes in `content` literal (re would expand them).
    return pattern.sub(lambda _: f"{begin}\n{content.strip()}\n{end}", text, count=1)


def splice_file(path: Path, blocks: dict) -> None:
    """Apply splice() for every {name: content} pair and write the file only if it changed."""
    old = path.read_text(encoding="utf-8")
    new = old
    for name, content in blocks.items():
        new = splice(new, name, content)
    if new != old:  # skip the write so file mtimes stay put on no-op rebuilds
        path.write_text(new, encoding="utf-8")
