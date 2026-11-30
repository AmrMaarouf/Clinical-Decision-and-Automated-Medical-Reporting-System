"""Tests for the pure ML helpers (no torch / GPU needed)."""
import numpy as np
import pandas as pd
import pytest

from ml import ml_utils as U


def _fake_manifest():
    rows = []
    for i in range(120):                                     # 120 pneumonia patients, 2-3 images each
        for k in range(2 + i % 2):
            rows.append({"name": f"person{i}_bacteria_{k}.jpeg", "label": "PNEUMONIA"})
    for i in range(60):
        for k in range(2):
            rows.append({"name": f"IM-{1000+i:04d}-{k:04d}.jpeg", "label": "NORMAL"})
    rows.append({"name": "NORMAL2-IM-1005-0003.jpeg", "label": "NORMAL"})      # same patient as IM-1005
    df = pd.DataFrame(rows)
    df["patient"] = [U.patient_id(l, n) for l, n in zip(df.label, df.name)]
    df["y"] = (df.label == "PNEUMONIA").astype(int)
    return df


def test_patient_id_patterns():
    assert U.patient_id("PNEUMONIA", "person1_bacteria_1.jpeg") == "person1"
    assert U.patient_id("NORMAL", "IM-0115-0001.jpeg") == "IM-0115"
    assert U.patient_id("NORMAL", "NORMAL2-IM-1427-0001.jpeg") == "IM-1427"
    assert U.patient_id("NORMAL", "weird.jpeg") == "weird.jpeg"


def test_patient_split_has_no_leakage_and_is_reproducible():
    df = _fake_manifest()
    a, b = U.patient_split(df, seed=7), U.patient_split(df, seed=7)
    assert sum(len(v) for v in a.values()) == len(df)
    assert list(a["test"]["name"]) == list(b["test"]["name"])
    sets = [set(v["patient"]) for v in a.values()]
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])


def test_split_from_names_roundtrip():
    df = _fake_manifest()
    parts = U.patient_split(df, seed=1)
    again = U.split_from_names(df, {k: v["name"].tolist() for k, v in parts.items()})
    assert all(len(again[k]) == len(parts[k]) for k in parts)


def test_split_from_names_detects_leakage():
    df = _fake_manifest()
    p = df["patient"].iloc[0]
    names = df[df.patient == p]["name"].tolist()
    other = df[df.patient != p]["name"].tolist()
    with pytest.raises(AssertionError):
        U.split_from_names(df, {"train": names + other[:50], "val": names[:1], "test": other[50:60]})


def test_threshold_and_metrics():
    rng = np.random.RandomState(0)
    y = np.r_[np.zeros(200), np.ones(300)].astype(int)
    z = np.r_[rng.normal(-2, 1, 200), rng.normal(2, 1, 300)]
    t = U.pick_threshold(y, z, 0.90)
    m = U.binary_metrics(y, (z >= t).astype(int))
    assert m["sensitivity"] >= 0.90 and m["specificity"] > 0.9
    assert m["tp"] + m["fn"] == 300 and m["tn"] + m["fp"] == 200


def test_platt_fixes_bias_and_lowers_ece():
    rng = np.random.RandomState(1)
    z = rng.normal(0, 2, 4000)
    y = (rng.rand(4000) < U.expit(0.8 * z - 1.0)).astype(int)        # true calibration: a=0.8, b=-1
    a, b = U.fit_platt(z, y, "platt")
    assert a == pytest.approx(0.8, abs=0.15) and b == pytest.approx(-1.0, abs=0.25)
    assert U.ece(U.apply_cal(z, a, b), y) < U.ece(U.expit(z), y)
    a_t, b_t = U.fit_platt(z, y, "temp")
    assert b_t == 0.0


def test_band_table_symmetric_in_logit():
    rng = np.random.RandomState(2)
    y = np.r_[np.zeros(300), np.ones(300)].astype(int)
    z = np.r_[rng.normal(-1.5, 1.2, 300), rng.normal(1.5, 1.2, 300)] + 1.7     # threshold far from 0
    t = band_t = 1.7
    tab = U.band_table(z, y, t)
    assert tab.loc[0, "coverage"] == 1.0
    assert (np.diff(tab["coverage"]) <= 1e-9).all()
    assert tab["pos_deferred"].iloc[-1] > 0 and tab["neg_deferred"].iloc[-1] > 0     # both classes reachable


def test_bootstrap_ci_contains_point_estimate_and_resamples_patients():
    rng = np.random.RandomState(3)
    y = np.r_[np.zeros(150), np.ones(250)].astype(int)
    z = np.r_[rng.normal(-1, 1, 150), rng.normal(1, 1, 250)]
    groups = np.arange(400) // 2                                       # 2 images per patient
    ci = U.bootstrap_ci(y, z, 0.0, groups=groups, n=200, seed=1)
    auc = U.roc_auc_score(y, z)
    assert ci["AUC"][0] <= auc <= ci["AUC"][1]
    assert ci["sensitivity"][0] < ci["sensitivity"][1]


def test_ood_gaussian_flags_outliers():
    rng = np.random.RandomState(4)
    X = rng.normal(0, 1, (1500, 32))
    mean, prec = U.fit_gaussian(X)
    d_in = U.mahalanobis(rng.normal(0, 1, (300, 32)), mean, prec)
    d_out = U.mahalanobis(rng.normal(4, 1, (300, 32)), mean, prec)
    thr = np.percentile(U.mahalanobis(X, mean, prec), 99)
    assert (d_in > thr).mean() < 0.05 and (d_out > thr).mean() > 0.95
