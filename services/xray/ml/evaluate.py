"""Step 3: evaluate on the fixed test set, calibrate on validation, choose the 'uncertain' band.

    python -m ml.evaluate --run runs/xray_v1 --data data [--margin 1.0] [--cal-mode platt]
Writes into the run folder: calibration.json (-> the service), metrics_final.json, results.md,
test_predictions.csv, band_val.csv, band_test.csv, reliability_test.png.
The threshold and the calibration are fitted on VALIDATION only; test is used once, at the end.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from ml import common as C
from ml import ml_utils as U


def _md_table(df):
    cols = list(df.columns)
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    rows += ["| " + " | ".join(str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    return "\n".join(rows)


def _gradcam_artifact(run: Path, test_df, model, device: str) -> Path | None:
    """One Grad-CAM for the first test image. Best-effort; never touches metrics or thresholds."""
    try:
        import torch
        from PIL import Image
        from pytorch_grad_cam import GradCAM
        from pytorch_grad_cam.utils.image import show_cam_on_image
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

        class CamWrap(torch.nn.Module):                  # Grad-CAM wants (N, 1) outputs
            def __init__(self, m):
                super().__init__(); self.m = m
            def forward(self, x):
                return self.m(x).unsqueeze(1)

        x = C.preprocess(C.load_gray(test_df["path"].iloc[0]))
        with GradCAM(model=CamWrap(model).eval(),
                     target_layers=[model.backbone.features.denseblock4]) as cam:
            heat = cam(input_tensor=torch.from_numpy(x)[None].to(device),
                       targets=[ClassifierOutputTarget(0)])[0]
        base = np.clip((x[0] + 1024) / 2048, 0, 1)
        overlay = show_cam_on_image(np.stack([base] * 3, -1).astype(np.float32), heat, use_rgb=True)
        out = run / "gradcam_test.png"
        Image.fromarray(overlay).save(out)
        return out
    except Exception as exc:
        print(f"  [warn] Grad-CAM artifact skipped: {type(exc).__name__}: {exc}")
        return None


def _track_eval(run: Path, va, te, model, device: str, a, base: dict, ft: dict, band: dict,
                ece_tab: dict, A: float, B: float, thr_cal: float) -> None:
    """Log one MLflow run for this evaluation (no-op when tracking is not configured)."""
    from ml import tracking as T

    with T.track_run("mica-xray", run_name=f"xray-eval-{a.version}",
                     tags={"service": "xray", "source": "eval"}) as tracker:
        if not tracker.active:
            return

        params = {
            "model": C.WEIGHTS,
            "model_name": "xrv-densenet121-finetuned-kaggle",
            "cal_mode": a.cal_mode,
            "sens_target": a.sens_target,
            "margin_logit": a.margin,
            "model_version": a.version,
            "bootstrap_samples": a.boot,
            "seed": C.SEED,
            "n_val": len(va),
            "n_test": len(te),
        }
        info_path = run / "run_info.json"
        if info_path.exists():
            try:
                info = json.loads(info_path.read_text())
                for key, value in (info.get("args") or {}).items():
                    params[f"train_{key}"] = value
                for key in ("weights", "n_train", "pos_weight"):
                    if key in info:
                        params[f"train_{key}"] = info[key]
            except Exception as exc:
                print(f"  [warn] could not read run_info.json for tracking: {exc}")

        metrics = {}
        for prefix, values in (("baseline", base), ("fine_tuned", ft)):
            for key, value in values.items():
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    metrics[f"{prefix}_{key}"] = value
        for mode, values in ece_tab.items():
            for split, value in values.items():
                metrics[f"ece_{mode}_{split}"] = value
        metrics["calibration_a"] = A
        metrics["calibration_b"] = B
        metrics["threshold_cal"] = thr_cal
        for key, value in band.items():
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                metrics[f"band_{key}"] = value

        tracker.log_params(params)
        tracker.log_metrics(metrics)

        for name in ("calibration.json", "metrics_final.json", "results.md",
                     "test_predictions.csv", "band_val.csv", "band_test.csv",
                     "reliability_test.png", "train_log.json", "run_info.json"):
            tracker.log_artifact(run / name)
        tracker.log_artifact(run / "ckpt_stage2.pt")     # the model itself

        gradcam = _gradcam_artifact(run, te, model, device)
        if gradcam is not None:
            tracker.log_artifact(gradcam)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/xray_v1"); ap.add_argument("--data", default="data"); ap.add_argument("--root")
    ap.add_argument("--margin", type=float, default=1.0, help="uncertain band half-width in log-odds")
    ap.add_argument("--cal-mode", choices=["platt", "temp"], default="platt")
    ap.add_argument("--sens-target", type=float, default=0.90)
    ap.add_argument("--version", default="1.1-cal")
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()

    run, dev = Path(a.run), C.get_device()
    sp = C.load_data(a.data, a.root)
    va, te = sp["val"], sp["test"]
    y_val, y_te = va["y"].values, te["y"].values

    # ---- baseline (pretrained, no training)
    s0_val, s0_te = C.zero_shot_scores(va, dev), C.zero_shot_scores(te, dev)
    t0 = U.pick_threshold(y_val, s0_val, a.sens_target)
    base = {"threshold": t0, "test_AUC": float(U.roc_auc_score(y_te, s0_te)),
            **U.binary_metrics(y_te, (s0_te >= t0).astype(int))}

    # ---- fine-tuned model
    model = C.load_ft(run / "ckpt_stage2.pt", dev)
    z_val = C.get_logits(model, C.make_loader(va, False, 64, workers=0), dev)
    z_te = C.get_logits(model, C.make_loader(te, False, 64, workers=0), dev)
    tz = U.pick_threshold(y_val, z_val, a.sens_target)                 # threshold in logit space, from val
    ft = {"threshold_logit": tz, "val_AUC": float(U.roc_auc_score(y_val, z_val)),
          "test_AUC": float(U.roc_auc_score(y_te, z_te)), **U.binary_metrics(y_te, (z_te >= tz).astype(int))}
    ft["CI95_by_patient"] = U.bootstrap_ci(y_te, z_te, tz, groups=te["patient"].values, n=a.boot)

    # ---- calibration (fit on val)
    cals = {"raw": (1.0, 0.0), "temp": U.fit_platt(z_val, y_val, "temp"), "platt": U.fit_platt(z_val, y_val, "platt")}
    ece_tab = {k: {"val_ECE": U.ece(U.apply_cal(z_val, *v), y_val), "test_ECE": U.ece(U.apply_cal(z_te, *v), y_te)}
               for k, v in cals.items()}
    A, B = cals[a.cal_mode]
    zt = A * tz + B                                                    # threshold after calibration (log-odds)
    thr_cal = float(U.expit(zt))
    zc_val, zc_te = A * z_val + B, A * z_te + B
    tab_val, tab_te = U.band_table(zc_val, y_val, zt), U.band_table(zc_te, y_te, zt)

    # ---- effect of the band on test
    conf = np.abs(zc_te - zt) >= a.margin
    pred = (zc_te >= zt).astype(int)
    band = {"margin_logit": a.margin, "coverage": float(conf.mean()),
            "fn_without_band": ft["fn"], "fp_without_band": ft["fp"],
            "fn_with_band": int(((pred == 0) & (y_te == 1) & conf).sum()),
            "fp_with_band": int(((pred == 1) & (y_te == 0) & conf).sum()),
            "positives_deferred": int(((~conf) & (y_te == 1)).sum()),
            "negatives_deferred": int(((~conf) & (y_te == 0)).sum())}

    # ---- write everything
    (run / "calibration.json").write_text(json.dumps({
        "mode": a.cal_mode, "a": A, "b": B, "threshold_cal": thr_cal, "margin_logit": a.margin,
        "band_space": "logit", "fit_on": "val", "model_version": a.version,
        "note": "calibrated to Kaggle prevalence, not clinical prevalence"}, indent=2))
    (run / "metrics_final.json").write_text(json.dumps({
        "n": {"val": len(va), "test": len(te), "test_pos": int(y_te.sum()), "test_neg": int((1 - y_te).sum())},
        "baseline": base, "fine_tuned": ft, "calibration": {"params": {k: list(v) for k, v in cals.items()},
        "ECE": ece_tab, "used": a.cal_mode}, "band": band}, indent=2))
    tab_val.to_csv(run / "band_val.csv", index=False); tab_te.to_csv(run / "band_test.csv", index=False)
    te.assign(z=z_te, zc=zc_te, p_cal=U.expit(zc_te), decision=np.where(
        ~conf, "uncertain", np.where(pred == 1, "pneumonia", "normal")))[
        ["name", "label", "patient", "z", "zc", "p_cal", "decision"]].to_csv(run / "test_predictions.csv", index=False)

    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.calibration import calibration_curve
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    for name, (aa, bb) in (("raw", cals["raw"]), (a.cal_mode, (A, B))):
        fr, mp = calibration_curve(y_te, U.apply_cal(z_te, aa, bb), n_bins=8, strategy="quantile")
        ax.plot(mp, fr, "o-", label=f"{name} (test ECE={U.ece(U.apply_cal(z_te, aa, bb), y_te):.3f})")
    ax.plot([0, 1], [0, 1], "k--", label="perfect"); ax.set_xlabel("predicted"); ax.set_ylabel("observed"); ax.legend()
    fig.savefig(run / "reliability_test.png", dpi=120, bbox_inches="tight")

    ci = ft["CI95_by_patient"]
    (run / "results.md").write_text(f"""# Results (auto-generated by ml.evaluate)
Test set: {len(te)} images ({int(y_te.sum())} pneumonia / {int((1-y_te).sum())} normal). Threshold and calibration fitted on validation only.

| | AUC | Sensitivity | Specificity | Precision | F1 | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| Baseline (no training) | {base['test_AUC']:.3f} | {base['sensitivity']:.3f} | {base['specificity']:.3f} | {base['precision']:.3f} | {base['F1']:.3f} | {base['tn']} / {base['fp']} / {base['fn']} / {base['tp']} |
| Fine-tuned | {ft['test_AUC']:.3f} | {ft['sensitivity']:.3f} | {ft['specificity']:.3f} | {ft['precision']:.3f} | {ft['F1']:.3f} | {ft['tn']} / {ft['fp']} / {ft['fn']} / {ft['tp']} |

95% CI (bootstrap over patients, fine-tuned): AUC {ci['AUC'][0]:.3f}-{ci['AUC'][1]:.3f} | sensitivity {ci['sensitivity'][0]:.3f}-{ci['sensitivity'][1]:.3f} | specificity {ci['specificity'][0]:.3f}-{ci['specificity'][1]:.3f}

Calibration ({a.cal_mode}): a={A:.3f}, b={B:.3f}. ECE test: raw {ece_tab['raw']['test_ECE']:.3f} -> {ece_tab[a.cal_mode]['test_ECE']:.3f}.

## 'Uncertain' band (margin {a.margin} in log-odds)
Coverage {band['coverage']:.3f}. Missed pneumonia (FN): {band['fn_without_band']} -> {band['fn_with_band']} (+{band['positives_deferred']} positives sent to the doctor).
False alarms (FP): {band['fp_without_band']} -> {band['fp_with_band']} (+{band['negatives_deferred']} normals sent to the doctor).

### Band table, validation
{_md_table(tab_val)}

### Band table, test
{_md_table(tab_te)}
""", encoding="utf-8")
    print((run / "results.md").read_text(encoding="utf-8"))
    print(f"\nwrote calibration.json (-> copy to /models/xray/), metrics_final.json, results.md, test_predictions.csv, reliability_test.png in {run}")

    _track_eval(run, va, te, model, dev, a, base, ft, band, ece_tab, A, B, thr_cal)


if __name__ == "__main__":
    main()
