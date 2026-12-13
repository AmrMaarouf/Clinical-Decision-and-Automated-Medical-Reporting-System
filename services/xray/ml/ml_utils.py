"""Pure helpers (numpy / pandas / scikit-learn / scipy only; no torch).

Data split by patient, metrics, calibration, patient-level bootstrap, OOD statistics.
Everything here is unit-tested in tests/test_ml_utils.py.
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

LABELS = ("NORMAL", "PNEUMONIA")


# ------------------------------------------------------------------ data
def patient_id(label: str, name: str) -> str:
    """Kaggle file names: PNEUMONIA 'person12_bacteria_34.jpeg', NORMAL 'IM-0115-0001.jpeg'.
    Unknown pattern -> every image is its own patient."""
    m = re.match(r"(person\d+)_", name) if label == "PNEUMONIA" else re.search(r"(IM-\d+)", name)
    return m.group(1) if m else name


def build_manifest(root) -> pd.DataFrame:
    root = Path(root)
    rows = []
    for p in sorted(root.rglob("*")):                          # sorted -> reproducible order
        if p.suffix.lower() not in (".jpeg", ".jpg", ".png") or "__MACOSX" in p.parts:
            continue
        if p.parent.name not in LABELS:
            continue
        rows.append({"rel": p.relative_to(root).as_posix(), "name": p.name, "label": p.parent.name})
    df = pd.DataFrame(rows).drop_duplicates(subset=["name", "label"]).reset_index(drop=True)
    df["patient"] = [patient_id(l, n) for l, n in zip(df["label"], df["name"])]
    df["y"] = (df["label"] == "PNEUMONIA").astype(int)
    return df


def _assert_no_leak(parts: dict) -> None:
    ks = list(parts)
    for i in range(len(ks)):
        for j in range(i + 1, len(ks)):
            shared = set(parts[ks[i]]["patient"]) & set(parts[ks[j]]["patient"])
            assert not shared, f"patient leakage between {ks[i]} and {ks[j]}: {sorted(shared)[:5]}"


def patient_split(df: pd.DataFrame, seed: int = 42, val_frac: float = 0.10, test_frac: float = 0.10) -> dict:
    """Group split: one patient never appears in two sets."""
    from sklearn.model_selection import GroupShuffleSplit
    tr, rest = next(GroupShuffleSplit(1, test_size=val_frac + test_frac, random_state=seed)
                    .split(df, groups=df["patient"]))
    rest_df = df.iloc[rest]
    va, te = next(GroupShuffleSplit(1, test_size=test_frac / (val_frac + test_frac), random_state=seed)
                  .split(rest_df, groups=rest_df["patient"]))
    parts = {"train": df.iloc[tr], "val": rest_df.iloc[va], "test": rest_df.iloc[te]}
    _assert_no_leak(parts)
    return parts


def split_from_names(df: pd.DataFrame, splits: dict) -> dict:
    """Re-use an existing splits.json ({'train': [names], 'val': [...], 'test': [...]})."""
    parts = {k: df[df["name"].isin(set(splits[k]))] for k in ("train", "val", "test")}
    missing = sum(len(splits[k]) for k in parts) - sum(len(v) for v in parts.values())
    if missing:
        print(f"WARNING: {missing} names from splits.json were not found in the manifest")
    _assert_no_leak(parts)
    return parts


# ------------------------------------------------------------------ metrics
def pick_threshold(y, score, sens_target: float = 0.90) -> float:
    """Highest threshold that reaches the target sensitivity (chosen on validation only)."""
    _, tpr, thr = roc_curve(y, score)
    return float(thr[np.argmax(tpr >= sens_target)])


def binary_metrics(y, pred) -> dict:
    if len(y) == 0:                                            # e.g. every image was 'uncertain'
        nan = float("nan")
        return {"sensitivity": nan, "specificity": nan, "precision": nan, "F1": nan, "tn": 0, "fp": 0, "fn": 0, "tp": 0}
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    div = lambda a, b: float(a / b) if b else float("nan")
    prec, sens = div(tp, tp + fp), div(tp, tp + fn)
    return {"sensitivity": sens, "specificity": div(tn, tn + fp), "precision": prec,
            "F1": div(2 * prec * sens, prec + sens) if prec == prec and sens == sens else float("nan"),
            "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)}


def bootstrap_ci(y, z, thr: float, groups=None, n: int = 1000, seed: int = 0) -> dict:
    """95% CI for AUC / sensitivity / specificity at a FIXED threshold. Resamples whole patients
    when `groups` is given (images of one patient are not independent)."""
    y, z = np.asarray(y), np.asarray(z)
    groups = np.arange(len(y)) if groups is None else np.asarray(groups)
    idx_by_g = {}
    for i, g in enumerate(groups):
        idx_by_g.setdefault(g, []).append(i)
    keys, rng = list(idx_by_g), np.random.RandomState(seed)
    out = {"AUC": [], "sensitivity": [], "specificity": []}
    for _ in range(n):
        pick = rng.randint(0, len(keys), len(keys))
        idx = np.concatenate([idx_by_g[keys[k]] for k in pick])
        yy, zz = y[idx], z[idx]
        if yy.min() == yy.max():
            continue
        m = binary_metrics(yy, (zz >= thr).astype(int))
        out["AUC"].append(roc_auc_score(yy, zz)); out["sensitivity"].append(m["sensitivity"])
        out["specificity"].append(m["specificity"])
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in out.items()}


# ------------------------------------------------------------------ calibration
def expit(x):
    return 1.0 / (1.0 + np.exp(-np.asarray(x, dtype=float)))


def apply_cal(z, a: float, b: float):
    return expit(a * np.asarray(z, dtype=float) + b)


def decide_labels(zc, zt: float, margin_logit: float) -> np.ndarray:
    """Vectorized version of Calibration.decide: log-odds band around zt, and never emit
    'normal' when calibrated P(pneumonia) >= 0.5."""
    zc = np.asarray(zc, dtype=float)
    p = expit(zc)
    in_band = np.abs(zc - zt) < margin_logit
    decision = np.where(in_band, "uncertain", np.where(zc > zt, "pneumonia", "normal"))
    return np.where((decision == "normal") & (p >= 0.5), "uncertain", decision)


def fit_platt(z, y, mode: str = "platt") -> tuple[float, float]:
    """Fit p = sigmoid(a*z + b) by minimising log-loss. mode='temp' fixes b=0 (temperature scaling)."""
    from scipy.optimize import minimize
    z, y = np.asarray(z, dtype=float), np.asarray(y, dtype=float)

    def nll(w):
        a, b = np.exp(w[0]), (w[1] if mode == "platt" else 0.0)
        p = np.clip(apply_cal(z, a, b), 1e-7, 1 - 1e-7)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    w = minimize(nll, [0.0, 0.0], method="Nelder-Mead").x
    return float(np.exp(w[0])), float(w[1] if mode == "platt" else 0.0)


def ece(p, y, bins: int = 10) -> float:
    p, y = np.asarray(p, dtype=float), np.asarray(y, dtype=float)
    edges, e = np.linspace(0, 1, bins + 1), 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (p >= lo) & ((p < hi) if hi < 1 else (p <= hi))
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def band_table(zc, y, zt: float, margins=(0, .25, .5, .75, 1, 1.5, 2)) -> pd.DataFrame:
    """'Uncertain' band, symmetric around the threshold in log-odds space.
    coverage = share that gets a label; *_deferred = share sent to the doctor without a label."""
    zc, y = np.asarray(zc, dtype=float), np.asarray(y)
    rows = []
    for m in margins:
        conf = np.abs(zc - zt) >= m
        pr, yy = (zc[conf] >= zt).astype(int), y[conf]
        d = lambda a, b: float(a / b) if b else float("nan")
        rows.append({"margin_logit": m, "coverage": float(conf.mean()),
                     "sens_conf": d(((pr == 1) & (yy == 1)).sum(), (yy == 1).sum()),
                     "spec_conf": d(((pr == 0) & (yy == 0)).sum(), (yy == 0).sum()),
                     "pos_deferred": d(((~conf) & (y == 1)).sum(), (y == 1).sum()),
                     "neg_deferred": d(((~conf) & (y == 0)).sum(), (y == 0).sum())})
    return pd.DataFrame(rows).round(3)


# ------------------------------------------------------------------ OOD ("not a chest X-ray") statistics
def fit_gaussian(feats):
    """Mean and shrinkage-regularised precision matrix of feature vectors (N, D)."""
    from sklearn.covariance import LedoitWolf
    lw = LedoitWolf().fit(np.asarray(feats, dtype=np.float64))
    return lw.location_.astype(np.float32), lw.precision_.astype(np.float32)


def mahalanobis(feats, mean, prec):
    d = np.asarray(feats, dtype=np.float64) - mean
    return np.sqrt(np.maximum(np.einsum("ij,jk,ik->i", d, prec, d), 0.0))


# ------------------------------------------------------------------ robustness helper
def mask_border(x, frac: float):
    """x: (1, H, W) array. Fill the outer `frac` of every edge with the median of the inner region
    (border-ablation test: does the model rely on corners / frame / markers?)."""
    x = np.array(x, copy=True)
    b = int(frac * x.shape[-1])
    if b == 0:
        return x
    fill = np.median(x[:, b:-b, b:-b])
    x[:, :b, :] = fill; x[:, -b:, :] = fill; x[:, :, :b] = fill; x[:, :, -b:] = fill
    return x
