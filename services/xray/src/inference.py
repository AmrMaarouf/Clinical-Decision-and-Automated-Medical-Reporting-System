"""MICA X-ray service: inference logic (Task 6).

Heavy deps (torch, torchxrayvision, pytorch-grad-cam, pydicom) are imported lazily so the
pure logic (calibration, label decision, schema records, image loading) can be unit-tested
without a GPU.

Model = TorchXRayVision DenseNet121 ("densenet121-res224-all") + a 1-logit head, fine-tuned on
Kaggle pediatric pneumonia, then Platt-calibrated on the validation split. Output is an assistive
note, not a diagnosis.
"""
from __future__ import annotations

import io
import json
import logging
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from mica_schemas.xray import ModelInfo, Prediction, Xray

log = logging.getLogger("xray")

WEIGHTS = "densenet121-res224-all"
MODEL_NAME = "xrv-densenet121-finetuned-kaggle"
BORDER_FRAC = 0.10      # outer 10% of the heatmap counts as "border"
BORDER_WARN = 0.5       # more than half of the heat on the border -> warning


def _logit(p: float) -> float:
    p = min(max(float(p), 1e-7), 1 - 1e-7)
    return float(np.log(p / (1 - p)))


def _expit(z: float) -> float:
    return float(1.0 / (1.0 + np.exp(-z)))


@dataclass(frozen=True)
class Calibration:
    a: float
    b: float
    threshold_cal: float
    margin_logit: float
    model_version: str = "1.1-cal"

    @classmethod
    def from_file(cls, path) -> "Calibration":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        if d.get("band_space") != "logit":
            raise ValueError("calibration.json must have band_space='logit' "
                             "(re-run the notebook cell that writes it)")
        return cls(float(d["a"]), float(d["b"]), float(d["threshold_cal"]),
                   float(d["margin_logit"]), str(d.get("model_version", "1.1-cal")))

    def prob(self, z: float) -> float:
        """raw logit -> calibrated P(pneumonia)."""
        return _expit(self.a * z + self.b)

    def decide(self, p: float) -> tuple[str, float]:
        """calibrated p -> (label, probability of that label). The uncertain band is symmetric
        around the operating threshold in log-odds space. If a case would be 'normal' while
        P(pneumonia) >= 0.5, return 'uncertain' so the label never contradicts the probability."""
        z, zt = _logit(p), _logit(self.threshold_cal)
        if abs(z - zt) < self.margin_logit:
            return "uncertain", max(p, 1 - p)
        label, conf = ("pneumonia", p) if z > zt else ("normal", 1 - p)
        if label == "normal" and p >= 0.5:
            return "uncertain", max(p, 1 - p)
        return label, conf


# ---------------------------------------------------------------- image loading / quality
def _dicom_to_uint8(data: bytes):
    import pydicom
    try:
        from pydicom.pixels import apply_voi_lut          # pydicom >= 3
    except ImportError:
        from pydicom.pixel_data_handlers.util import apply_voi_lut
    ds = pydicom.dcmread(io.BytesIO(data))
    arr = ds.pixel_array.astype(np.float32)
    if arr.ndim == 3:
        arr = arr[0]
    try:
        arr = apply_voi_lut(arr, ds).astype(np.float32)
    except Exception:
        pass
    if str(getattr(ds, "PhotometricInterpretation", "")) == "MONOCHROME1":
        arr = arr.max() - arr
    lo, hi = np.percentile(arr, [0.5, 99.5])
    arr = np.clip((arr - lo) / (hi - lo + 1e-6), 0, 1)
    view = str(getattr(ds, "ViewPosition", "")).upper()
    view = view if view in ("AP", "PA") else "unknown"
    return (arr * 255).astype(np.uint8), view             # no other DICOM tag leaves this function


def load_image_bytes(data: bytes):
    """PNG/JPEG/DICOM bytes -> (2-D uint8 array, view). Raises on unreadable input."""
    if data[128:132] == b"DICM":
        return _dicom_to_uint8(data)
    return np.array(Image.open(io.BytesIO(data)).convert("L")), "unknown"


def quality_warnings(img: np.ndarray) -> list[str]:
    """Cheap heuristics only; a real 'is this a chest X-ray?' gate is still to do."""
    w, (h, wd) = [], img.shape
    if min(h, wd) < 256: w.append("low_resolution")
    if img.std() < 20: w.append("low_contrast")
    if img.mean() < 30 or img.mean() > 225: w.append("unusual_brightness")
    if not 0.6 <= h / wd <= 1.6: w.append("unusual_aspect_ratio")
    return w


# ---------------------------------------------------------------- schema records
def make_record(case_id: str, view: str, p: float, label: str, conf: float,
                warnings: list[str], model_version: str, has_gradcam: bool = True,
                threshold: Optional[float] = None) -> Xray:
    return Xray(
        case_id=case_id,
        image_file="image.png",
        view=view,
        model=ModelInfo(name=MODEL_NAME, version=model_version),
        prediction=Prediction(label=label, probability=round(min(max(conf, 0.0), 1.0), 4),
                              decision_threshold=threshold),
        probabilities={"normal": round(1 - p, 4), "pneumonia": round(p, 4)},
        gradcam_file="gradcam.png" if has_gradcam else None,
        quality_warnings=warnings,
    )


def apply_ood_policy(label: str, ood_flag: bool) -> str:
    """If the image looks like it is not a chest X-ray, never show a diagnosis-like label: 'uncertain'."""
    return "uncertain" if ood_flag else label


def fake_record(case_id: str) -> Xray:
    """Same content as fixtures/v1/xray.json, for XRAY_FAKE=1 (backend can integrate early)."""
    return Xray(
        case_id=case_id, image_file="cxr_placeholder.png", view="PA",
        model=ModelInfo(name="placeholder", version="0"),
        prediction=Prediction(label="pneumonia", probability=0.81),
        probabilities={"normal": 0.19, "pneumonia": 0.81},
        gradcam_file="cxr_placeholder_gradcam.png",
    )


# ---------------------------------------------------------------- "is this a chest X-ray?" gate
@dataclass(frozen=True)
class OodGate:
    """Mahalanobis distance of the model's 1024-d feature vector to the training features.
    A WARNING signal only: it also fires on genuine chest X-rays from a different scanner / population."""
    mean: np.ndarray
    prec: np.ndarray
    threshold: float

    @classmethod
    def from_file(cls, path) -> "OodGate":
        d = np.load(str(path))
        return cls(d["mean"].astype(np.float64), d["prec"].astype(np.float64), float(d["threshold"]))

    def score(self, feat) -> float:
        d = np.asarray(feat, dtype=np.float64).reshape(-1) - self.mean
        return float(np.sqrt(max(float(d @ self.prec @ d), 0.0)))

    def is_ood(self, score: float) -> bool:
        return score > self.threshold


# ---------------------------------------------------------------- real model
@dataclass
class Analysis:
    p: float
    label: str
    conf: float
    overlay: Optional[np.ndarray]       # uint8 RGB, or None if Grad-CAM failed
    border_mass: Optional[float]
    ood_score: Optional[float] = None
    ood_flag: bool = False


def compute_gradcam(model, x: np.ndarray, device: str, target_layer=None) -> tuple[np.ndarray, float]:
    """Grad-CAM++ on denseblock4 (falls back to plain Grad-CAM if Grad-CAM++ fails).

    Uses second-order gradients instead of plain Grad-CAM's global-average weights.
    Localization has NOT been validated on real chest X-rays yet."""
    import torch
    from pytorch_grad_cam import GradCAM, GradCAMPlusPlus
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    class _CamWrap(torch.nn.Module):            # Grad-CAM wants (N, 1) outputs
        def __init__(self, m):
            super().__init__()
            self.m = m

        def forward(self, inp):
            return self.m(inp).unsqueeze(1)

    t = torch.from_numpy(x)[None].to(device)
    wrapped = _CamWrap(model).eval()
    layer = target_layer if target_layer is not None else model.backbone.features.denseblock4
    try:
        with GradCAMPlusPlus(model=wrapped, target_layers=[layer]) as cam:
            heat = cam(input_tensor=t, targets=[ClassifierOutputTarget(0)])[0]
    except Exception:
        log.exception("grad-cam++ failed, falling back to plain Grad-CAM")
        with GradCAM(model=wrapped, target_layers=[layer]) as cam:
            heat = cam(input_tensor=t, targets=[ClassifierOutputTarget(0)])[0]
    base = np.clip((x[0] + 1024) / 2048, 0, 1)
    overlay = show_cam_on_image(np.stack([base] * 3, -1).astype(np.float32), heat, use_rgb=True)
    b = int(BORDER_FRAC * heat.shape[0])
    border = 1 - heat[b:-b, b:-b].sum() / (heat.sum() + 1e-9)
    return overlay, float(border)


class Engine:
    def __init__(self, ckpt_path, cal_path, device: Optional[str] = None, ood_path=None):
        import torch
        import torch.nn as nn
        import torchvision.transforms as T
        import torchxrayvision as xrv

        self.torch, self.xrv = torch, xrv
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.cal = Calibration.from_file(cal_path)

        class FT(nn.Module):                      # must match the training notebook
            def __init__(s, backbone):
                super().__init__(); s.backbone = backbone; s.head = nn.Linear(1024, 1)
            def forward(s, x): return s.head(s.backbone.features2(x)).squeeze(1)

        class CamWrap(nn.Module):                 # Grad-CAM wants (N, 1) outputs
            def __init__(s, m): super().__init__(); s.m = m
            def forward(s, x): return s.m(x).unsqueeze(1)

        self._CamWrap = CamWrap
        self.ft = FT(xrv.models.DenseNet(weights=WEIGHTS)).to(self.device)   # downloads weights once
        self.ft.load_state_dict(torch.load(str(ckpt_path), map_location=self.device))
        self.ft.eval()
        self._xform = T.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
        self.gate = OodGate.from_file(ood_path) if ood_path and Path(ood_path).exists() else None
        self._lock = threading.Lock()             # Grad-CAM hooks are not thread-safe

    def preprocess(self, img_u8: np.ndarray) -> np.ndarray:
        x = self.xrv.datasets.normalize(img_u8, 255)[None, ...]
        return self._xform(x).astype(np.float32)

    def _gradcam(self, x: np.ndarray):
        """Grad-CAM++ on denseblock4 (falls back to plain Grad-CAM if Grad-CAM++ fails).
        Localization has NOT been validated on real chest X-rays yet."""
        return compute_gradcam(self.ft, x, self.device, self.ft.backbone.features.denseblock4)

    def analyze(self, img_u8: np.ndarray) -> Analysis:
        with self._lock:
            x = self.preprocess(img_u8)
            with self.torch.no_grad():
                feat = self.ft.backbone.features2(self.torch.from_numpy(x)[None].to(self.device))
                z = self.ft.head(feat).squeeze(1).item()
            ood = self.gate.score(feat.cpu().numpy()) if self.gate else None
            p = self.cal.prob(z)
            label, conf = self.cal.decide(p)
            try:
                overlay, border = self._gradcam(x)
            except Exception:                      # never lose the prediction because of the heatmap
                log.exception("grad-cam failed")
                overlay, border = None, None
        return Analysis(p, label, conf, overlay, border, ood,
                        bool(self.gate.is_ood(ood)) if ood is not None else False)
