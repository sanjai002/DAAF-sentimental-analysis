"""Sentiment Analysis Using DAAF (Dynamic Adaptive Aggregation Fusion).

Reusable package shared by the six stage notebooks, the tests and the
Streamlit frontend. Heavy dependencies (torch, transformers) are imported
lazily inside the modules that need them.
"""

from daaf.config import CLASS_NAMES, LABEL_TO_ID, ID_TO_LABEL, BRANCHES, get_project_root

__version__ = "1.0.0"

__all__ = ["CLASS_NAMES", "LABEL_TO_ID", "ID_TO_LABEL", "BRANCHES", "get_project_root", "__version__"]
