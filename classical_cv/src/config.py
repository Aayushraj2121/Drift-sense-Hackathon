from pathlib import Path
import cv2

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATASET_DIR = (
    PROJECT_ROOT
    / "dataset_generation"
    / "bishal_roy_dram_dataset"
    / "dataset"
)

REFERENCE_DIR = DATASET_DIR / "reference"
SEARCH_DIR = DATASET_DIR / "search"
LABELS_DIR = DATASET_DIR / "labels"
LABELS_CSV = LABELS_DIR / "labels.csv"

OUTPUT_DIR = PROJECT_ROOT / "classical_cv" / "outputs"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Image Parameters
# ==========================================================

REFERENCE_SIZE = 1000
SEARCH_SIZE = 1000

# Reference is 10× larger physically than the search image.
SCALE_FACTOR = 10

# Resize reference to match search scale.
RESIZED_TEMPLATE_SIZE = (
    REFERENCE_SIZE // SCALE_FACTOR,
    REFERENCE_SIZE // SCALE_FACTOR,
)

# ==========================================================
# Template Matching
# ==========================================================

MATCH_METHOD = cv2.TM_CCOEFF_NORMED

# Number of strongest matches to keep later
TOP_K_MATCHES = 5