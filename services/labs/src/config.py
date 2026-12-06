"""Central configuration. Everything machine-specific comes from env vars."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset folders (only needed for notebook experiments, not for the API).
# Default: a `data/` folder inside the project.
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
TRAIN_DIR = DATA_DIR / "Train"
TEST_DIR = DATA_DIR / "Test"
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", BASE_DIR / "outputs"))

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

# OCR settings
OCR_LANGUAGES = os.getenv("OCR_LANGUAGES", "eng+ara")
OCR_PSM = int(os.getenv("OCR_PSM", "6"))
OCR_VARIANT = os.getenv("OCR_VARIANT", "enhanced")  # gray | denoised | enhanced | binary

# Only set this on Windows/mac if tesseract is not on PATH.
# On Linux/Docker leave it unset.
TESSERACT_CMD = os.getenv("TESSERACT_CMD")
