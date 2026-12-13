"""End-to-end smoke tests of ml.evaluate and ml.external_eval with a FAKE model (no torch / GPU / dataset).
They check the file formats, the calibration.json <-> service compatibility, and the privacy of the outputs."""
import importlib
import io
import json
import sys
import types

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from src import inference as inf


def _frame(n, seed):
    rng = np.random.RandomState(seed)
    y = (rng.rand(n) < 0.7).astype(int)
    z = np.where(y == 1, rng.normal(2.0, 1.5, n), rng.normal(-2.0, 1.5, n))
    return pd.DataFrame({"name": [f"f{seed}_{i}.jpeg" for i in range(n)],
                         "label": np.where(y == 1, "PNEUMONIA", "NORMAL"),
                         "patient": [f"p{seed}_{i // 2}" for i in range(n)], "y": y, "path": "x", "fake_z": z})


def _fresh(monkeypatch, name, fake=None):
    if fake is not None:
        monkeypatch.setitem(sys.modules, "ml.common", fake)
    sys.modules.pop(name, None)
    return importlib.import_module(name)


def test_evaluate_writes_service_compatible_files(tmp_path, monkeypatch):
    val, te = _frame(300, 1), _frame(400, 2)
    fake = types.SimpleNamespace(
        WEIGHTS="densenet121-res224-all",     # read by _track_eval for the MLflow params
        SEED=42,
        get_device=lambda: "cpu",
        load_data=lambda d, r=None: {"train": val, "val": val, "test": te},
        make_loader=lambda df, train, bs, seed=42, workers=None: df,
        zero_shot_scores=lambda df, dev, bs=32: 1 / (1 + np.exp(-0.4 * df["fake_z"].values)),
        load_ft=lambda *a, **k: object(),
        get_logits=lambda m, dl, dev: dl["fake_z"].values)
    ev = _fresh(monkeypatch, "ml.evaluate", fake)
    run = tmp_path / "run"; run.mkdir()
    monkeypatch.setattr(sys, "argv", ["evaluate", "--run", str(run), "--boot", "50"])
    ev.main()
    for f in ("calibration.json", "metrics_final.json", "results.md", "test_predictions.csv",
              "band_val.csv", "band_test.csv", "reliability_test.png"):
        assert (run / f).exists(), f
    cal = inf.Calibration.from_file(run / "calibration.json")          # the SERVICE can load what evaluate writes
    assert cal.margin_logit == 1.0 and 0 < cal.threshold_cal < 1
    m = json.loads((run / "metrics_final.json").read_text())
    assert m["fine_tuned"]["test_AUC"] > 0.9 and m["n"]["test"] == 400
    pred = pd.read_csv(run / "test_predictions.csv")
    assert set(pred["decision"]) <= {"pneumonia", "normal", "uncertain"}
    # the CSV decision must equal the service's own decision rule
    for _, r in pred.head(40).iterrows():
        p = 1 / (1 + np.exp(-r["zc"]))
        assert cal.decide(p)[0] == r["decision"]


@pytest.mark.parametrize("spread", [True, False])      # False = every image lands in the 'uncertain' band
def test_external_eval_outputs_are_private_and_complete(tmp_path, monkeypatch, spread):
    imgs = tmp_path / "imgs"; imgs.mkdir()
    rows = []
    for i in range(12):
        level = (0.05 + 0.9 * (i % 2) if spread else 0.5)          # image brightness encodes the fake probability
        Image.fromarray(np.full((64, 64), int(level * 255), np.uint8)).save(imgs / f"Mohamed_Ali_{i}.png")
        rows.append({"file": f"Mohamed_Ali_{i}.png", "label": "pneumonia" if i % 2 else "normal"})
    pd.DataFrame(rows).to_csv(tmp_path / "labels.csv", index=False)

    cal = inf.Calibration(a=1.0, b=0.0, threshold_cal=0.5, margin_logit=1.0)

    class FakeEngine:
        def __init__(self, *a, **k): self.cal = cal
        def analyze(self, img):
            p = float(np.clip(img.mean() / 255 + 0.0, 0.01, 0.99)); label, conf = cal.decide(p)
            return inf.Analysis(p, label, conf, None, None, None, False)

    run = tmp_path / "run"; run.mkdir()
    ex = _fresh(monkeypatch, "ml.external_eval")
    monkeypatch.setattr(ex.inf, "Engine", FakeEngine)
    out = tmp_path / "out"
    monkeypatch.setattr(sys, "argv", ["x", "--run", str(run), "--images", str(imgs),
                                      "--labels", str(tmp_path / "labels.csv"), "--out", str(out), "--save-cases"])
    ex.main()
    pub = (out / "external_predictions.csv").read_text()
    assert "Mohamed" not in pub and "file" not in pub.splitlines()[0]          # no real file names in the shareable CSV
    assert "Mohamed" in (out / "id_map.csv").read_text()                       # the mapping exists, separately
    assert (out / "external_results.md").exists() and (out / "cases" / "case_001" / "xray.json").exists()
    from mica_schemas.xray import Xray
    Xray.model_validate_json((out / "cases" / "case_001" / "xray.json").read_text(encoding="utf-8"))
    assert "Small sample" in (out / "external_results.md").read_text()


def test_mask_border_keeps_shape_and_inner_region():
    from ml import ml_utils as U
    x = np.random.RandomState(0).rand(1, 100, 100)
    y = U.mask_border(x, 0.1)
    assert y.shape == x.shape and np.allclose(y[:, 10:-10, 10:-10], x[:, 10:-10, 10:-10])
    assert np.unique(y[:, :10, :]).size == 1
