"""Helpers for generating the stage notebooks (nbformat)."""

from __future__ import annotations

import json
import textwrap
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[2]  # project root: holds the six stage folders and core/

SETUP = '''
# --- Project setup (shared by every stage notebook) -------------------------
import os, sys, warnings
from pathlib import Path

# Find the project root (the folder that holds the six stage folders and core/), wherever Jupyter was started.
ROOT = Path.cwd().resolve()
while not (ROOT / "core" / "configs" / "project_config.json").is_file():
    if ROOT.parent == ROOT:
        raise FileNotFoundError("Open this notebook from inside the project folder (it must contain core/).")
    ROOT = ROOT.parent
os.environ["DAAF_PROJECT_ROOT"] = str(ROOT)
if str(ROOT / "core" / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "core" / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

import json
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display, Markdown

from daaf.config import CLASS_NAMES, get_paths, load_config, set_seed
from daaf.utils import save_json, load_json, environment_info

PROJECT = load_config("project")
SEED = PROJECT["random_seed"]
set_seed(SEED)
PATHS = get_paths()
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight"})
pd.set_option("display.max_colwidth", 120)
CLASS_PALETTE = {"Negative": "#ec4647", "Neutral": "#9a9a9a", "Positive": "#257de0"}
print("Project root:", ROOT.name, "| seed:", SEED)
'''


def md(text: str):
    return new_markdown_cell(textwrap.dedent(text).strip())


def code(text: str):
    return new_code_cell(textwrap.dedent(text).strip())


def write_notebook(name: str, cells: list) -> Path:
    """Write a stage notebook into its stage folder as ``<stage folder>/<stage folder>.ipynb``.

    ``name`` starts with ``DAAF_Stage_<n>_``; only the stage number is used. Inside the stage's own markdown,
    paths into its own folder are shortened to ``results/...``.
    """
    stage = int(name.split("_")[2])
    folder = json.loads((ROOT / "core" / "configs" / "project_config.json").read_text(encoding="utf-8"))["stage_folders"][str(stage)]
    for cell in cells:
        if cell.cell_type == "markdown":
            cell.source = cell.source.replace(f"{folder}/", "")
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (DAAF)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    path = ROOT / folder / f"{folder}.ipynb"
    nbformat.write(nb, path)
    return path
