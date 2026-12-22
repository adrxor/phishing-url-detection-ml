from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class ExperimentConfig:
    random_state: int = 42
    test_size: float = 0.20
    knn_train_cap: int = 12_000
    knn_neighbors: int = 5
    random_forest_estimators: int = 30
    random_forest_max_depth: int = 14
    random_forest_min_samples_leaf: int = 3
    random_forest_max_samples: float = 0.50
    svm_max_iter: int = 5_000
    save_models: bool = False
    save_predictions: bool = False

    def to_dict(self) -> dict:
        return asdict(self)


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "PhiUSIIL_Phishing_URL_Dataset.csv"
DEFAULT_RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_FIGURES_DIR = PROJECT_ROOT / "figures"
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"

UCI_DATASET_ID = 967
UCI_DATASET_ZIP_URL = (
    "https://archive.ics.uci.edu/static/public/967/"
    "phiusiil+phishing+url+dataset.zip"
)
DATASET_FILENAME = "PhiUSIIL_Phishing_URL_Dataset.csv"
TARGET_COLUMN = "label"

# In the original UCI data: label=0 means phishing and label=1 means legitimate.
# The project converts this to the conventional positive class: phishing=1.
