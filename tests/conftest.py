"""Pytest setup for the README asset builder tests.

Local: puts `scripts/` on `sys.path` so `import readme_assets` works without packaging.
Global: the builder is a plain script folder (run with `uv run scripts/build_readme_assets.py`),
not an installed package, so the tests import it the same way the wrapper script does.
"""

import sys  # sys.path is the module search list Python consults on `import`
from pathlib import Path  # Path gives OS-independent path joins

# Repository root = parent of this tests/ folder; resolve() makes it absolute.
REPO_ROOT = Path(__file__).resolve().parent.parent
# Prepend scripts/ so `readme_assets` resolves to scripts/readme_assets/ before any site package.
sys.path.insert(0, str(REPO_ROOT / "scripts"))
