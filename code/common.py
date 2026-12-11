"""Shared constants. Seed 42 everywhere (paper reproducibility statement)."""
SEED = 42
BASE = None  # set by run_all.py

import os
def paths():
    here = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(here)
    return {
        "root": root,
        "results": os.path.join(root, "results"),
        "figures": os.path.join(root, "figures"),
        "data": os.path.join(root, "data"),
    }
