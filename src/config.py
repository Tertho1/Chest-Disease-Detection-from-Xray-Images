"""Project-wide constants and paths."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]

RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
DATA_DIR = PROJECT_ROOT / "data" / "chest_xray_split"
ARTIFACT_DIR = PROJECT_ROOT / "artifacts"
RESULTS_DIR = PROJECT_ROOT / "results"
DEFAULT_MODEL_PATH = ARTIFACT_DIR / "chest_xray_cnn.keras"

IMG_SIZE = (128, 128)
BATCH_SIZE = 32
SEED = 42
EPOCHS = 20

# Folder names in the Kaggle release are alphabetical and include a typo.
FOLDER_CLASS_NAMES = ["COVID19", "NORMAL", "PNEUMONIA", "TURBERCULOSIS"]

DISPLAY_NAMES = {
    "COVID19": "COVID-19",
    "NORMAL": "Normal",
    "PNEUMONIA": "Pneumonia",
    "TURBERCULOSIS": "Tuberculosis",
    "TUBERCULOSIS": "Tuberculosis",
}


def display_name(class_name: str) -> str:
    """Return a human-readable class label."""
    return DISPLAY_NAMES.get(class_name, class_name.title())
