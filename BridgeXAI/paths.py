"""Project-root path helpers so scripts work from any working directory."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent

DATASETS_DIR = ROOT / "datasets"
PREPROCESSED_DIR = ROOT / "preprocessed"
MODELS_DIR = ROOT / "Models"
RESULTS_DIR = ROOT / "results"
PLOTS_DIR = ROOT / "plots"


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path
