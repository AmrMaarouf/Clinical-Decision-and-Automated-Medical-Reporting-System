"""Pure-logic tests: no torch, no GPU, no fastapi."""
import io
import json

import numpy as np
import pytest
from PIL import Image

from src import inference as inf
from mica_schemas.xray import Xray

CAL = inf.Calibration(a=1.123, b=1.376, threshold_cal=0.854, margin_logit=1.0)


def test_decide_bands():
    assert CAL.decide(0.999)[0] == "pneumonia"
    assert CAL.decide(0.01)[0] == "normal"
    assert CAL.decide(0.854)[0] == "uncertain"           # exactly at the threshold
    assert CAL.decide(0.90)[0] == "uncertain"            # inside +/-1 log-odds of 0.854
    label, conf = CAL.decide(0.01)
    assert label == "normal" and conf == pytest.approx(0.99)


def test_uncertain_band_is_symmetric_in_logit_not_probability():
    # regression test for the +/-0.15 probability-band bug: positives must remain reachable
    assert CAL.decide(0.99)[0] == "pneumonia"
    assert CAL.decide(0.97)[0] == "pneumonia"


def test_calibration_file_guard(tmp_path):
    f = tmp_path / "cal.json"
    f.write_text(json.dumps({"a": 1, "b": 0, "threshold_cal": 0.5, "margin": 0.1}))   # old format
    with pytest.raises(ValueError):
        inf.Calibration.from_file(f)
    f.write_text(json.dumps({"a": 1.1, "b": 1.3, "threshold_cal": 0.85,
                             "margin_logit": 1.0, "band_space": "logit"}))
    assert inf.Calibration.from_file(f).margin_logit == 1.0


@pytest.mark.parametrize("p", [0.0, 0.01, 0.5, 0.854, 0.99, 1.0])
def test_make_record_always_valid(p):
    label, conf = CAL.decide(p)
    rec = inf.make_record("case_1", "PA", p, label, conf, [], "1.1-cal")
    Xray.model_validate_json(rec.model_dump_json())


def test_make_record_without_gradcam():
    rec = inf.make_record("case_1", "unknown", 0.7, "uncertain", 0.7, ["gradcam_failed"], "1.1-cal",
                          has_gradcam=False)
    assert rec.gradcam_file is None


def test_make_record_keeps_pneumonia_probability_separate_from_label_confidence():
    # calibrated cut (the shipped calibration.json): p(pneumonia)=0.76 is >= 0.5 and below
    # threshold_cal=0.91, so the safety rule returns "uncertain" instead of "normal".
    real = inf.Calibration(a=1.0509358827621211, b=1.4805457172463197,
                           threshold_cal=0.91, margin_logit=1.0)
    assert real.decide(0.76) == ("uncertain", pytest.approx(0.76))
    assert real.decide(0.24) == ("normal", pytest.approx(0.76))
    assert real.decide(0.99) == ("pneumonia", pytest.approx(0.99))

    label, conf = real.decide(0.76)
    rec = inf.make_record("case_1", "PA", 0.76, label, conf, ["near_decision_threshold"],
                          "1.1-cal", threshold=0.91)
    assert rec.prediction.label == "uncertain"
    assert rec.prediction.probability == pytest.approx(0.76)
    assert rec.probabilities["pneumonia"] == pytest.approx(0.76)
    assert rec.prediction.decision_threshold == pytest.approx(0.91)
    Xray.model_validate_json(rec.model_dump_json())


def test_fake_record_matches_contract():
    Xray.model_validate_json(inf.fake_record("abc").model_dump_json())


def _png_bytes(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, format="PNG"); return b.getvalue()


def test_load_png_and_quality():
    img, view = inf.load_image_bytes(_png_bytes((np.random.rand(300, 300) * 255).astype(np.uint8)))
    assert img.shape == (300, 300) and view == "unknown"
    assert "low_contrast" in inf.quality_warnings(np.full((300, 300), 128, np.uint8))
    assert "low_resolution" in inf.quality_warnings(np.zeros((100, 100), np.uint8))


def test_load_garbage_raises():
    with pytest.raises(Exception):
        inf.load_image_bytes(b"not an image at all")


def test_ood_gate_roundtrip_and_flags(tmp_path):
    rng = np.random.RandomState(0)
    mean = np.zeros(8); prec = np.eye(8)
    f = tmp_path / "g.npz"
    np.savez(f, mean=mean, prec=prec, threshold=np.float64(4.0))
    gate = inf.OodGate.from_file(f)
    inlier, outlier = rng.normal(0, 0.5, (1, 8)), np.full((1, 8), 5.0)
    assert not gate.is_ood(gate.score(inlier))
    assert gate.is_ood(gate.score(outlier))


def test_ood_policy_forces_uncertain():
    from src.inference import apply_ood_policy
    assert apply_ood_policy("pneumonia", True) == "uncertain"
    assert apply_ood_policy("normal", True) == "uncertain"
    assert apply_ood_policy("pneumonia", False) == "pneumonia"


def test_demo_report_is_valid_and_honest(tmp_path):
    from src.demo_report import build_demo_report
    x = inf.fake_record("c1")
    r = build_demo_report(x, "وجع في الصدر")
    assert r.sections.chief_complaint.sources == ["demo_input"]
    assert r.sections.assessment.requires_review and "مقترح للمراجعة" in r.sections.assessment.text
    assert r.sections.hpi.text == "غير مذكور في الجلسة" and r.sections.plan.sources == []
    assert "ليست تشخيصًا" in r.sections.investigations.text
    assert "احتمال الالتهاب الرئوي 0.81" in r.sections.investigations.text
    r2 = build_demo_report(x, "   ")
    assert r2.sections.chief_complaint.text == "غير مذكور في الجلسة"


def test_demo_report_pdf(tmp_path):
    import shutil
    pytest.importorskip("docx")
    if not (shutil.which("soffice") or shutil.which("libreoffice")):
        pytest.skip("LibreOffice not installed")
    from report_export import export_report
    from src.demo_report import build_demo_report
    out = export_report(build_demo_report(inf.fake_record("c2"), "x"), tmp_path, "pdf")["pdf"]
    assert out.read_bytes().startswith(b"%PDF")
