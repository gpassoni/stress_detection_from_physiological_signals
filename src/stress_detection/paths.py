"""Filesystem layout of the project, resolved relative to the repository root."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
FEATURES_DIR = DATA_DIR / "csvs"
PREPROCESSED_DIR = DATA_DIR / "pre_processed"
QUEST_FEATURES_FILE = DATA_DIR / "quest_features.csv"

RESULTS_DIR = ROOT / "results"
RUNS_DIR = RESULTS_DIR / "runs"
GLOBAL_RESULTS_FILE = RESULTS_DIR / "global_results.csv"


def run_dir(name: str) -> Path:
    """Return (and create) the output directory for a model's artefacts."""
    path = RUNS_DIR / name
    path.mkdir(parents=True, exist_ok=True)
    return path
