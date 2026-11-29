"""Approach 1 Option C (optional): learned clause / edit-type deductions (custom-weighted AST edits).

Model logic lives in approach1_models.py and sql_ast.py; fitted parameters are loaded from
weights/approach1_option3.json (produced offline by train_approach1.py on training data only).
SQL parse failures fall back to a token-level edit model (see approach1_models.py).
"""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from approach1_models import Approach1Model  # noqa: E402


def load_model(weights_dir, config, assets):
    return Approach1Model.load(Path(weights_dir) / "approach1_option3.json")
