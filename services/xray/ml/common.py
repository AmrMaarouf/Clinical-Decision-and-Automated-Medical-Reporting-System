"""Shared torch code for the training / evaluation scripts.
Preprocessing and model definition are the SAME as in src/inference.py (the service)."""
from __future__ import annotations

import json
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torchvision.transforms as T
import torchvision.transforms.v2 as T2
import torchxrayvision as xrv
from PIL import Image
from torch.utils.data import DataLoader, Dataset

WEIGHTS = "densenet121-res224-all"
SEED = 42

_xform = T.Compose([xrv.datasets.XRayCenterCrop(), xrv.datasets.XRayResizer(224)])
_aug = T2.RandomAffine(degrees=10, scale=(0.9, 1.1))        # rotation +-10 deg + zoom. NEVER a horizontal flip.


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(_):
    s = torch.initial_seed() % 2 ** 32
    np.random.seed(s); random.seed(s)


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def default_workers() -> int:
    return 0 if os.name == "nt" else 2                       # Windows: worker processes cause trouble


def load_gray(path) -> np.ndarray:
    return np.array(Image.open(path).convert("L"))


def preprocess(img_u8: np.ndarray) -> np.ndarray:
    """2-D uint8 (H, W) -> float32 (1, 224, 224) in [-1024, 1024]."""
    x = xrv.datasets.normalize(img_u8, 255)[None, ...]
    return _xform(x).astype(np.float32)


class FT(nn.Module):
    """DenseNet121 backbone + one-logit head (logit of pneumonia). Must match src/inference.py."""
    def __init__(self, backbone):
        super().__init__(); self.backbone = backbone; self.head = nn.Linear(1024, 1)

    def forward(self, x):
        return self.head(self.backbone.features2(x)).squeeze(1)


def build_ft(device: str) -> FT:
    return FT(xrv.models.DenseNet(weights=WEIGHTS)).to(device)


def load_ft(ckpt, device: str) -> FT:
    m = build_ft(device)
    m.load_state_dict(torch.load(str(ckpt), map_location=device))
    return m.eval()


class CXR(Dataset):
    def __init__(self, df: pd.DataFrame, train: bool):
        self.p, self.y, self.train = df["path"].tolist(), df["y"].astype("float32").tolist(), train

    def __len__(self):
        return len(self.p)

    def __getitem__(self, i):
        x = torch.from_numpy(preprocess(load_gray(self.p[i])))
        if self.train:
            x = (_aug(x) * random.uniform(0.9, 1.1)).clamp(-1024, 1024)      # small affine + contrast change
        return x, torch.tensor(self.y[i])


def make_loader(df: pd.DataFrame, train: bool, batch: int, seed: int = SEED, workers: int | None = None):
    w = default_workers() if workers is None else workers
    g = torch.Generator().manual_seed(seed)
    return DataLoader(CXR(df, train), batch_size=batch, shuffle=train, num_workers=w,
                      worker_init_fn=seed_worker if w else None, generator=g)


def load_data(data_dir, root=None) -> dict:
    """Read data/manifest.csv (+ meta.json for the image root) -> {'train','val','test'} DataFrames with a `path` column."""
    d = Path(data_dir)
    df = pd.read_csv(d / "manifest.csv")
    root = Path(root or json.loads((d / "meta.json").read_text())["root"])
    df["path"] = [str(root / r) for r in df["rel"]]
    missing = [p for p in df["path"].head(20) if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"images not found, e.g. {missing[0]}  (pass --root with the dataset folder)")
    return {k: df[df["split"] == k].reset_index(drop=True) for k in ("train", "val", "test")}


@torch.no_grad()
def get_logits(model, loader, device: str) -> np.ndarray:
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x, _ in loader]).numpy()


@torch.no_grad()
def zero_shot_scores(df: pd.DataFrame, device: str, bs: int = 32) -> np.ndarray:
    """Baseline: the pretrained 18-output model, 'Pneumonia' output, no training."""
    m = xrv.models.DenseNet(weights=WEIGHTS).to(device).eval()
    idx = m.pathologies.index("Pneumonia")
    out = []
    for x, _ in make_loader(df, False, bs, workers=0):
        o = m(x.to(device))
        if o.min() < 0 or o.max() > 1:
            o = torch.sigmoid(o)
        out.append(o[:, idx].cpu())
    return torch.cat(out).numpy()


@torch.no_grad()
def get_features(model: FT, loader, device: str) -> np.ndarray:
    model.eval()
    return torch.cat([model.backbone.features2(x.to(device)).cpu() for x, _ in loader]).numpy()
