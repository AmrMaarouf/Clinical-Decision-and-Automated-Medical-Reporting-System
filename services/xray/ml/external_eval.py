"""Step 5: evaluate on images from ANOTHER source (e.g. de-identified Egyptian images) with the FROZEN model.
Nothing is re-fitted: same checkpoint, same calibration, same threshold and band as the service.

    python -m ml.external_eval --run runs/xray_v1 --images D:/egypt_cxr --labels D:/egypt_cxr/labels.csv
labels.csv columns: file,label[,patient]   (label = normal | pneumonia; 'patient' optional)
Without --labels it only runs the model and writes predictions + heat-maps.
Privacy: outputs use case_001, case_002 ... ; the mapping to file names stays in id_map.csv (do NOT commit it).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from ml import ml_utils as U
from src import inference as inf

EXTS = {".png", ".jpg", ".jpeg", ".dcm", ".dicom"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xray_v1"); ap.add_argument("--images", required=True)
    ap.add_argument("--labels"); ap.add_argument("--out", default="external_out")
    ap.add_argument("--save-cases", action="store_true", help="also write xray.json + heat-map per case")
    a = ap.parse_args()
    run, root, out = Path(a.run), Path(a.images), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    eng = inf.Engine(run / "ckpt_stage2.pt", run / "calibration.json", ood_path=run / "ood_gate.npz")
    if a.labels:
        lab = pd.read_csv(a.labels)
        lab["label"] = lab["label"].str.strip().str.lower()
        assert set(lab["label"]) <= {"normal", "pneumonia"}, "label must be normal or pneumonia"
        files = lab["file"].tolist()
    else:
        lab = None
        files = sorted(str(p.relative_to(root)) for p in root.rglob("*") if p.suffix.lower() in EXTS)
    print(f"{len(files)} images")

    rows = []
    for i, f in enumerate(files, 1):
        cid = f"case_{i:03d}"
        img, view = inf.load_image_bytes((root / f).read_bytes())
        r = eng.analyze(img)
        warns = inf.quality_warnings(img)
        if r.ood_flag: warns.append("possibly_not_chest_xray")
        if r.border_mass is not None and r.border_mass > inf.BORDER_WARN: warns.append("gradcam_focus_on_border")
        if r.label == "uncertain" and 0.5 <= r.p < eng.cal.threshold_cal: warns.append("near_decision_threshold")
        z = float(np.log(max(r.p, 1e-7) / max(1 - r.p, 1e-7)))
        rows.append({"id": cid, "file": f, "view": view, "p": r.p, "z": z, "decision": r.label, "conf": r.conf,
                     "border_mass": r.border_mass, "ood_score": r.ood_score, "warnings": ";".join(warns)})
        if a.save_cases:
            from PIL import Image
            d = out / "cases" / cid; d.mkdir(parents=True, exist_ok=True)
            Image.fromarray(img).save(d / "image.png")
            if r.overlay is not None: Image.fromarray(r.overlay).save(d / "gradcam.png")
            rec = inf.make_record(cid, view, r.p, r.label, r.conf, warns, eng.cal.model_version, r.overlay is not None)
            (d / "xray.json").write_text(rec.model_dump_json(indent=2), encoding="utf-8")
    df = pd.DataFrame(rows)
    df[["id", "file"]].to_csv(out / "id_map.csv", index=False)                 # keep private
    pub = df.drop(columns=["file"]); md = [f"# External evaluation ({len(df)} images)\n"]

    md.append(f"Uncertain: {(df.decision=='uncertain').mean():.1%} | flagged possibly-not-CXR: {df.warnings.str.contains('possibly_not').mean():.1%} "
              f"| heat mostly on border: {df.warnings.str.contains('border').mean():.1%}\n")
    if lab is not None:
        df["y"] = (lab["label"] == "pneumonia").astype(int).values
        pub["y"] = df["y"]
        y, conf = df["y"].values, (df["decision"] != "uncertain").values
        zt = float(np.log(eng.cal.threshold_cal / (1 - eng.cal.threshold_cal)))
        pred = (df["z"].values >= zt).astype(int)
        groups = lab["patient"].values if "patient" in lab.columns else None
        md.append(f"Classes: {int(y.sum())} pneumonia / {int((1-y).sum())} normal. "
                  f"{'**Small sample: intervals are wide.** ' if len(y) < 100 else ''}\n")
        if y.min() != y.max():
            auc = float(U.roc_auc_score(y, df["z"])); ci = U.bootstrap_ci(y, df["z"], zt, groups=groups, n=1000)
            m_all, m_conf = U.binary_metrics(y, pred), U.binary_metrics(y[conf], pred[conf])
            md.append(f"AUC {auc:.3f} (95% CI {ci['AUC'][0]:.3f}-{ci['AUC'][1]:.3f}). "
                      f"All images: sensitivity {m_all['sensitivity']:.3f} (CI {ci['sensitivity'][0]:.3f}-{ci['sensitivity'][1]:.3f}), "
                      f"specificity {m_all['specificity']:.3f} (CI {ci['specificity'][0]:.3f}-{ci['specificity'][1]:.3f}).\n")
            md.append(f"Confident only ({conf.mean():.1%} coverage): sensitivity {m_conf['sensitivity']:.3f}, specificity {m_conf['specificity']:.3f}.\n")
            mf = run / "metrics_final.json"
            if mf.exists():
                k = json.loads(mf.read_text())["fine_tuned"]
                md.append(f"For comparison, Kaggle test: AUC {k['test_AUC']:.3f}, sensitivity {k['sensitivity']:.3f}, specificity {k['specificity']:.3f}.\n")
        else:
            md.append("Only one class present: AUC / specificity cannot be computed.\n")
    md.append("\nFrozen model: no re-fitting of threshold or calibration on these images. Report the gap to Kaggle as it is.\n")
    pub.to_csv(out / "external_predictions.csv", index=False)
    (out / "external_results.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md)); print(f"\nwrote {out}/external_results.md, external_predictions.csv, id_map.csv (private)")


if __name__ == "__main__":
    main()
