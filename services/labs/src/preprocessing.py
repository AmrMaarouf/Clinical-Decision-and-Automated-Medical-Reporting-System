"""
MICA - Lab Reports OCR (Task 5)
File 1/3 (preprocessing.py): configuration, image loading and image preprocessing.

Pipeline position:  [preprocessing.py]  ->  ocr_pipeline.py  ->  evaluation.py
"""

import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt


# =====================================================================
# 1. CONFIGURATION
# =====================================================================
# Dataset folders (Mendeley "Clinical Laboratory Test Reports").
# Change them here, or set the TRAIN_DIR / TEST_DIR environment variables.
TRAIN_DIR = os.environ.get(
    "TRAIN_DIR",
    r"C:\Users\Seif Tamer\Downloads\bygfmk4rx9-2\bygfmk4rx9-2\Train",
)
TEST_DIR = os.environ.get(
    "TEST_DIR",
    r"C:\Users\Seif Tamer\Downloads\bygfmk4rx9-2\bygfmk4rx9-2\Test",
)

OUTPUT_DIR = "outputs"
PROCESSED_DIR = Path(OUTPUT_DIR) / "processed_images"

SUPPORTED_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff")

OCR_LANGUAGES = "eng+ara"

# Expected number of reports in the dataset (used by the integrity check).
EXPECTED_COUNTS = {"train": 138, "test": 122}

# Machine-specific Tesseract path (Windows). Used only if the file exists,
# otherwise pytesseract falls back to the system PATH.
TESSERACT_CMD = os.environ.get(
    "TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


# =====================================================================
# 2. IMAGE LOADING
# =====================================================================
def get_images(folder_path):
    """Recursively list all supported image files inside a folder."""
    folder = Path(folder_path)

    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")

    return [
        file
        for file in folder.rglob("*")
        if file.suffix.lower() in SUPPORTED_EXTENSIONS
    ]


# =====================================================================
# 3. IMAGE PREPROCESSING
# =====================================================================
def preprocess_image(image_path):
    """
    Read one report and return the preprocessing stages as a dict:
    gray -> denoised -> enhanced (CLAHE) -> binary (adaptive threshold).
    """
    image = cv2.imread(str(image_path))

    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    # 1) Grayscale
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # 2) Upscaling (small text reads better near 300 DPI)
    height, _ = gray.shape
    if height < 1500:
        scale = 1500 / height
        gray = cv2.resize(
            gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC
        )

    # 3) Noise reduction (salt-and-pepper)
    denoised = cv2.medianBlur(gray, 3)

    # 4) Local contrast enhancement (CLAHE)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)

    # 5) Adaptive thresholding (handles shadows)
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )

    return {
        "gray": gray,
        "denoised": denoised,
        "enhanced": enhanced,
        "binary": binary,
    }


# =====================================================================
# 4. SAVE PREPROCESSED IMAGES
# =====================================================================
def save_processed_images(image_list, dataset_name):
    """
    Save the denoised and CLAHE versions of every image to
    outputs/processed_images/<dataset_name>/{denoising,clahe}.
    Returns (saved, failed).
    """
    denoising_dir = PROCESSED_DIR / dataset_name / "denoising"
    clahe_dir = PROCESSED_DIR / dataset_name / "clahe"
    denoising_dir.mkdir(parents=True, exist_ok=True)
    clahe_dir.mkdir(parents=True, exist_ok=True)

    saved = 0
    failed = 0

    for index, image_path in enumerate(image_list, 1):
        try:
            processed = preprocess_image(image_path)

            ok1 = cv2.imwrite(str(denoising_dir / image_path.name), processed["denoised"])
            ok2 = cv2.imwrite(str(clahe_dir / image_path.name), processed["enhanced"])

            if ok1 and ok2:
                saved += 1
            else:
                failed += 1

        except Exception as error:
            failed += 1
            print(f"Error: {image_path.name} - {error}")

        if index % 20 == 0 or index == len(image_list):
            print(f"{dataset_name}: {index}/{len(image_list)}")

    print(f"\n{dataset_name.upper()} RESULTS")
    print("Saved:", saved)
    print("Failed:", failed)

    return saved, failed


# =====================================================================
# 5. INTEGRITY CHECKS ON THE SAVED IMAGES
# =====================================================================
def check_saved_images(train_images, test_images):
    """
    (a) Re-read every saved file and count valid / corrupted ones.
    (b) Compare file names with the originals (missing / extra).
    """
    originals = {"train": train_images, "test": test_images}

    for dataset, expected in EXPECTED_COUNTS.items():
        print(f"\n{dataset.upper()}")
        original_names = {Path(p).name for p in originals[dataset]}

        for method in ["denoising", "clahe"]:
            folder = PROCESSED_DIR / dataset / method
            files = list(folder.glob("*"))

            valid = sum(
                cv2.imread(str(f), cv2.IMREAD_GRAYSCALE) is not None for f in files
            )
            processed_names = {f.name for f in files}

            print(f"{method}:")
            print("  Total:    ", len(files), f"(expected {expected})")
            print("  Valid:    ", valid)
            print("  Corrupted:", len(files) - valid)
            print("  Missing:  ", len(original_names - processed_names))
            print("  Extra:    ", len(processed_names - original_names))


# =====================================================================
# 6. VISUAL CHECKS
# =====================================================================
def show_preprocessing_steps(image_path):
    """Original vs. denoised vs. CLAHE vs. adaptive threshold for one report."""
    processed = preprocess_image(image_path)
    original = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2RGB)

    panels = [
        ("Original", original, None),
        ("Denoising", processed["denoised"], "gray"),
        ("CLAHE Enhanced", processed["enhanced"], "gray"),
        ("Adaptive Threshold", processed["binary"], "gray"),
    ]

    fig, axes = plt.subplots(1, len(panels), figsize=(22, 6))
    for ax, (title, img, cmap) in zip(axes, panels):
        ax.imshow(img, cmap=cmap)
        ax.set_title(title)
        ax.axis("off")
    plt.tight_layout()
    plt.show()


def contrast_stats_on_table(image_path):
    """
    Mean brightness and standard deviation (a simple contrast measure) of the
    central region that holds the results table (15%-75% of the height).
    """
    processed = preprocess_image(image_path)
    original_gray = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2GRAY)

    versions = {
        "Original": original_gray,
        "Denoising": processed["denoised"],
        "CLAHE": processed["enhanced"],
    }

    for name, img in versions.items():
        h, w = img.shape
        crop = img[int(h * 0.15):int(h * 0.75), int(w * 0.02):int(w * 0.98)]
        print(f"{name}:")
        print("  Crop shape:        ", crop.shape)
        print("  Mean brightness:   ", crop.mean())
        print("  Standard deviation:", crop.std())


# =====================================================================
if __name__ == "__main__":
    train_images = get_images(TRAIN_DIR)
    test_images = get_images(TEST_DIR)
    print("Train images:", len(train_images))
    print("Test images:", len(test_images))

    save_processed_images(train_images, "train")
    save_processed_images(test_images, "test")
    check_saved_images(train_images, test_images)
