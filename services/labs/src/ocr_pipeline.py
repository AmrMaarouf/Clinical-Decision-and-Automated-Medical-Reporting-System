"""
MICA - Lab Reports OCR (Task 5)
File 2/3 (ocr_pipeline.py): Tesseract OCR, batch processing, saving results
and the preprocessing-method comparison experiment.

Pipeline position:  preprocessing.py  ->  [ocr_pipeline.py]  ->  evaluation.py
"""

import json
import os
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytesseract
from pytesseract import Output

from .config import (
    OCR_LANGUAGES,
    OUTPUT_DIR,
    TESSERACT_CMD,
    TEST_DIR,
    TRAIN_DIR,
)
from .preprocessing import (
    get_images,
    preprocess_image,
)

# Point pytesseract to the Windows install only when that file exists.
if os.path.exists(TESSERACT_CMD):
    pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD


def check_tesseract():
    """Print the Tesseract version and installed language packs (need eng + ara)."""
    print("Tesseract version:", pytesseract.get_tesseract_version())
    print("Languages:", pytesseract.get_languages(config=""))


# =====================================================================
# 4. OCR EXTRACTION
# =====================================================================
def _data_to_words(data):
    """Convert pytesseract's image_to_data dict into a list of word dicts."""
    words = []
    for i, word in enumerate(data["text"]):
        word = word.strip()
        if not word:
            continue
        try:
            confidence = float(data["conf"][i])
        except (ValueError, TypeError):
            confidence = -1
        words.append({
            "text": word,
            "confidence": confidence,
            "left": data["left"][i],
            "top": data["top"][i],
            "width": data["width"][i],
            "height": data["height"][i],
        })
    return words


def extract_text(image, psm=6, lang=None):
    """Run Tesseract once; return (full_text, words with confidence + boxes)."""
    config = f"--oem 3 --psm {psm}"
    lang = lang or OCR_LANGUAGES

    text = pytesseract.image_to_string(image, lang=lang, config=config)
    data = pytesseract.image_to_data(
        image, lang=lang, config=config, output_type=Output.DICT
    )
    return text, _data_to_words(data)


# =====================================================================
# 5. PROCESS ONE IMAGE
# =====================================================================
def process_image(image_path, dataset_name):
    """Preprocess + OCR one report. Never raises: failures return status='failed'."""
    print(f"Processing: {image_path.name}")

    try:
        processed = preprocess_image(image_path)
        text, words = extract_text(processed["enhanced"])   # OCR on the CLAHE image

        valid = [w["confidence"] for w in words if w["confidence"] >= 0]
        average_confidence = sum(valid) / len(valid) if valid else 0

        return {
            "image_name": image_path.name,
            "dataset": dataset_name,
            "extracted_text": text,
            "average_confidence": round(average_confidence, 2),
            "words": words,
            "status": "success",
        }

    except Exception as error:
        print(f"Error: {error}")
        return {
            "image_name": image_path.name,
            "dataset": dataset_name,
            "extracted_text": "",
            "average_confidence": 0,
            "words": [],
            "status": "failed",
            "error": str(error),
        }


# =====================================================================
# 6. PROCESS A WHOLE DATASET
# =====================================================================
def process_dataset(folder_path, dataset_name):
    images = get_images(folder_path)

    print("\n" + "=" * 50)
    print(f"{dataset_name} DATASET")
    print(f"Number of images: {len(images)}")
    print("=" * 50)

    results = []
    for index, image_path in enumerate(images, start=1):
        print(f"\nImage {index}/{len(images)}")
        results.append(process_image(image_path, dataset_name))
    return results


# =====================================================================
# 7. SAVE RESULTS
# =====================================================================
def save_results(results, filename):
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    output_path = os.path.join(OUTPUT_DIR, filename)

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(results, file, ensure_ascii=False, indent=4)

    print(f"\nResults saved to: {output_path}")


# =====================================================================
# 8. PREPROCESSING-METHOD COMPARISON EXPERIMENT
# =====================================================================
def calculate_ocr_metrics(data):
    """Number of detected words and their average Tesseract confidence."""
    confidences = []
    for conf, word in zip(data["conf"], data["text"]):
        if not word.strip():
            continue
        try:
            conf = float(conf)
        except ValueError:
            continue
        if conf >= 0:
            confidences.append(conf)

    return {
        "detected_words": len(confidences),
        "average_confidence": (
            sum(confidences) / len(confidences) if confidences else 0
        ),
    }


def evaluate_image_methods(image_path):
    """
    Run OCR on 6 variants of one image (Original, Grayscale, Denoising,
    CLAHE, Adaptive Threshold, Otsu Threshold) and return one row per method.
    Note: unlike preprocess_image(), this comparison does not upscale.
    """
    image = cv2.imread(str(image_path))
    if image is None:
        return []

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 3)
    enhanced = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(denoised)

    adaptive = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    _, otsu = cv2.threshold(enhanced, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    methods = {
        "Original": image,
        "Grayscale": gray,
        "Denoising": denoised,
        "CLAHE": enhanced,
        "Adaptive Threshold": adaptive,
        "Otsu Threshold": otsu,
    }

    results = []
    for method_name, img in methods.items():
        data = pytesseract.image_to_data(
            img, lang=OCR_LANGUAGES, config="--oem 3 --psm 6", output_type=Output.DICT
        )
        results.append({
            "Image": str(image_path),
            "Method": method_name,
            **calculate_ocr_metrics(data),
        })
    return results


def run_method_comparison(images, n=20, plot=True):
    """Evaluate every method on n evenly spaced images; return (summary, raw rows)."""
    indices = np.linspace(0, len(images) - 1, n, dtype=int)
    selected = [images[i] for i in indices]

    rows = []
    for i, image_path in enumerate(selected, 1):
        print(f"Evaluating image {i}/{n}")
        rows.extend(evaluate_image_methods(image_path))

    results_df = pd.DataFrame(rows)
    print("\nEvaluation completed! Total evaluations:", len(results_df))

    summary = (
        results_df.groupby("Method")
        .agg(
            Average_Detected_Words=("detected_words", "mean"),
            Average_Confidence=("average_confidence", "mean"),
        )
        .round(2)
        .sort_values(by="Average_Confidence", ascending=False)
    )
    print(summary)

    if plot:
        summary["Average_Confidence"].plot(kind="bar", figsize=(10, 5))
        plt.title(f"Average OCR Confidence - {n} Images")
        plt.xlabel("Preprocessing Method")
        plt.ylabel("Average Confidence (%)")
        plt.xticks(rotation=30)
        plt.tight_layout()
        plt.show()

    return summary, results_df


def compare_ocr_before_after(image_path):
    """Print OCR text of the plain grayscale image vs. the CLAHE image."""
    processed = preprocess_image(image_path)
    original_gray = cv2.cvtColor(cv2.imread(str(image_path)), cv2.COLOR_BGR2GRAY)

    original_text, _ = extract_text(original_gray)
    enhanced_text, _ = extract_text(processed["enhanced"])

    print("===== ORIGINAL OCR =====")
    print(original_text)
    print("\n===== ENHANCED OCR =====")
    print(enhanced_text)


# =====================================================================
# 9. MAIN
# =====================================================================
def main():
    print("MICA - Medical Image Processing Pipeline")
    check_tesseract()

    train_results = process_dataset(TRAIN_DIR, "train")
    save_results(train_results, "train_ocr_results.json")

    test_results = process_dataset(TEST_DIR, "test")
    save_results(test_results, "test_ocr_results.json")

    print("\nProcessing completed successfully!")
    print(f"Train images: {len(train_results)}")
    print(f"Test images: {len(test_results)}")


if __name__ == "__main__":
    main()
