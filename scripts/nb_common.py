"""Helpers for generating the stage notebooks (nbformat)."""

from __future__ import annotations

import textwrap
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
NB_DIR = ROOT / "notebooks"

SETUP = '''
# --- Project setup (shared by every stage notebook) -------------------------
import os, sys, warnings
from pathlib import Path

ROOT = Path.cwd().resolve()
if not (ROOT / "configs" / "project_config.json").is_file():
    ROOT = ROOT.parent
os.environ["DAAF_PROJECT_ROOT"] = str(ROOT)
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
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
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3 (DAAF)", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python", "version": "3.11"}
    NB_DIR.mkdir(exist_ok=True)
    path = NB_DIR / name
    nbformat.write(nb, path)
    return path
