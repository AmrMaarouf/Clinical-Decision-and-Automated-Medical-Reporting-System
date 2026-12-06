"""Image loading and preprocessing (grayscale, upscale, denoise, CLAHE, threshold)."""
from pathlib import Path

import cv2
import numpy as np

from .config import SUPPORTED_EXTENSIONS


def get_images(folder_path):
    """Recursively list supported image files in a folder."""
    folder = Path(folder_path)
    if not folder.exists():
        raise FileNotFoundError(f"Folder does not exist: {folder_path}")
    return [f for f in folder.rglob("*") if f.suffix.lower() in SUPPORTED_EXTENSIONS]


def decode_image(data: bytes) -> np.ndarray:
    """Decode uploaded file bytes into a BGR image."""
    arr = np.frombuffer(data, dtype=np.uint8)
    image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Could not decode image (unsupported or corrupted file)")
    return image


def preprocess_array(image: np.ndarray) -> dict:
    """Run the preprocessing pipeline on a BGR image array."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    height = gray.shape[0]
    if height < 1500:
        scale = 1500 / height
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    denoised = cv2.medianBlur(gray, 3)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(denoised)
    binary = cv2.adaptiveThreshold(
        enhanced, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )
    return {"gray": gray, "denoised": denoised, "enhanced": enhanced, "binary": binary}


def preprocess_image(image_path) -> dict:
    """Same as preprocess_array but reads from a file path."""
    image = cv2.imread(str(image_path))
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")
    return preprocess_array(image)
