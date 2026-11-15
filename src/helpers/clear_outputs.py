"""Remove outputs and execution counts from notebooks, leaving every cell's source as it is.

Run before committing a notebook, so no data shown in its outputs ends up in git.

Run: uv run python -m src.helpers.clear_outputs src/build/clean_evidence.ipynb [more.ipynb ...]
"""

import argparse
import json
from pathlib import Path


def clear_notebook(path: Path) -> int:
    """Clear one notebook in place; returns how many cells had outputs."""
    nb = json.loads(path.read_text())
    n_cleared = 0
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        n_cleared += bool(cell.get("outputs"))
        cell["outputs"] = []
        cell["execution_count"] = None
    path.write_text(json.dumps(nb, indent=1, ensure_ascii=False))
    return n_cleared


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("notebooks", nargs="+", type=Path)
    args = parser.parse_args(argv)
    for path in args.notebooks:
        print(f"{path}: cleared {clear_notebook(path)} cells")


if __name__ == "__main__":
    main()
