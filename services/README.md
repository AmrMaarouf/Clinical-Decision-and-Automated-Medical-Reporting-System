# X-ray service (xray): chest X-ray classification + Grad-CAM

> **Automated assistive note, not a diagnosis. It needs review by a radiologist.**
> The service outputs a label, probabilities and a heatmap. The medical decision belongs to the doctor only.

## What it does
Chest X-ray image (PNG, JPEG or DICOM) → `xray.json` compatible with `mica_schemas.Xray` + a Grad-CAM image.

- **Model:** TorchXRayVision DenseNet121 (`densenet121-res224-all`) + a single-output head, fine-tuned on Kaggle Chest X-Ray (Pneumonia), then Platt calibration on validation.
- **Labels:** `normal` / `pneumonia` / `uncertain`. "Uncertain" appears when the case is close to the decision boundary (±1.0 in log-odds).
- **Scope:** frontal X-rays (PA/AP) only. Lateral views and non-chest X-rays are out of scope.

## Running
| Variable | Meaning | Default |
|---|---|---|
| `XRAY_FAKE` | `1` returns the fixture instead of the model (for backend integration) | `1` |
| `XRAY_CKPT` | path to the checkpoint | `/models/xray/ckpt_stage2.pt` |
| `XRAY_CAL` | path to `calibration.json` | `/models/xray/calibration.json` |
| `XRAY_OOD` | path to `ood_gate.npz` (optional: "possibly not a chest X-ray" warning) | `/models/xray/ood_gate.npz` |
| `XRAY_OUT_DIR` | where images and heatmaps are saved | `/tmp/xray_out` |

- `POST /run` (multipart: `file` + `case_id`) returns `xray.json`. `case_id` allows letters, digits and `_-` only (max 64).
- `GET /files/{case_id}/{image.png|gradcam.png|xray.json}`
- `GET /health`
- `GET /demo`: demo page (upload an image → result + Grad-CAM). It calls the same service's `POST /run`. With `XRAY_FAKE=1` the result is fake and there are no images.
- File size limit is 20MB.
- Model files (`ckpt_stage2.pt` and `calibration.json`) are not in the repo. They go in the volume `/models/xray/`. The first run downloads the TorchXRayVision weights (internet needed once).
- If Grad-CAM fails, the prediction is still returned with `gradcam_failed` in `quality_warnings`.

Possible `quality_warnings`: `low_resolution`, `low_contrast`, `unusual_brightness`, `unusual_aspect_ratio`, `gradcam_focus_on_border`, `gradcam_failed`, `possibly_not_chest_xray`.

`possibly_not_chest_xray` is **a warning, not a block**: it is computed from the Mahalanobis distance between the image's features and the training images. It may fire on real chest X-rays from a different device or age group. The threshold was tuned on Kaggle, so it must be re-reviewed on external images.

## Results (current checkpoint, fixed test set)
> These numbers come from `runs/xray_v1/results.md` (generated automatically by `python -m ml.evaluate`). If you retrain or change any setting, update them from that file.

Data: Kaggle Chest X-Ray (Pneumonia), 5,856 images from 2,790 patients. 80/10/10 split **at patient level** (seed 42, recorded in `splits.json`):
train 4,693 · val 592 · test 571 (399 pneumonia / 172 normal).
The threshold was chosen on val (target: sensitivity ≥ 90%) and applied once on test.

| | AUC | Sensitivity | Specificity | Precision | F1 | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| Baseline (pretrained model, no training) | 0.831 | 0.892 | 0.494 | 0.804 | 0.846 | 85 / 87 / 43 / 356 |
| Fine-tuned | **0.990** | **0.872** | **0.988** | 0.994 | 0.929 | 170 / 2 / 51 / 348 |

**95% confidence intervals (patient-level bootstrap, fine-tuned):** AUC 0.984–0.996 · sensitivity 0.833–0.904 · specificity 0.970–1.000.

**Calibration (Platt, on val):** a=1.051, b=1.481. ECE on test dropped from 0.075 (raw) to 0.021.

**"Uncertain" threshold (`margin_logit = 1.0`):** on test the model gives a verdict for 90.0% of cases.
- On confident cases: sensitivity 0.914 and specificity 1.000.
- About 13% of positive cases (52 cases) and about 3% of normal cases (5 cases) are turned into "uncertain" for the doctor.
- Missed positive cases (FN) dropped from 51 to 30, and false alarms (FP) from 2 to 0.
- On val the coverage is 89.2%.

**Edge-cropping test (shows dependence on the corners):** *(Updated with the numbers in `metrics_ablation.json` from the current checkpoint after running `ml.robustness`. The old numbers were for a different checkpoint.)*

Files: `metrics_baseline.json`, `metrics_compare.json`, `metrics_ablation.json`, `calibration.json`, `reliability_test.png`. The numbers vary slightly between training runs (for example sensitivity from 0.90 to 0.87 between two runs), and this table refers to the checkpoint saved in `runs/xray_v1`.

## Scripts (`services/xray/ml/`)
The full step-by-step explanation is in `ml/HOW_TO_RUN.md`, and for running on Colab see `ml/run_in_colab.ipynb`. All of them run from `services/xray`.

| Command | Purpose |
|---|---|
| `python -m ml.prepare_data` | download Kaggle, split by patient (no leakage), `splits.json` |
| `python -m ml.train` | two-stage fine-tuning, fixed seeds, `run_info.json` with versions |
| `python -m ml.evaluate` | baseline vs fine-tuned, confidence intervals (patient-level bootstrap), calibration, "uncertain" threshold, `calibration.json`, `results.md` |
| `python -m ml.robustness` | check that the service = training, edge-cropping test, 20 Grad-CAMs for review |
| `python -m ml.fit_ood_gate` | "possibly not a chest X-ray" warning |
| `python -m ml.external_eval` | evaluation on images from another source with the same frozen model (no re-tuning) |

Tests: `XRAY_FAKE=1 python -m pytest tests -q` (run without GPU or data, and exercise the scripts with a fake model).

## Limitations (must be read before any use)
1. **Pediatric data from a single hospital.** The Kaggle images are of children roughly 1–5 years old. Performance on adults or on other devices and hospitals is **unknown**. The pretrained model itself was very weak (specificity 0.49) on this data, which means the differences between populations and devices really matter.
2. **No external evaluation so far.** All the numbers above are from the same dataset. This test is in-distribution and must not be read as expected performance on Egyptian images. *(To be updated when an external test becomes available with consent.)*
3. **NIH and RSNA are not truly external.** The original TorchXRayVision weights were trained on "as many available datasets as possible" (per the paper), and NIH and RSNA are likely among them. Using them as an external test would give an optimistic result.
4. **Calibration is on the Kaggle ratio.** About 73% of Kaggle images are pneumonia, which is much higher than reality. So the displayed probability is a "model score", not a real clinical probability. It is shown in the interface with a note.
5. **Sensitivity on test (0.872) is below the 0.90 target set on val (0.902).** The gap between val and test and the wide confidence interval (0.833–0.904) mean this number is not stable. This threshold is a medical policy: if the priority is not to miss any patient, raise the sensitivity target on val (`--sens-target 0.95`) at the cost of specificity.
6. **The test sample is small:** only 172 normal images, so any ratio (specificity, for example) has a clear margin of error. Also, some images from the same patient are treated as one patient based on the file name.
7. **Kaggle labels** were made with expert review but are not 100% guaranteed (known label noise).
8. **Grad-CAM is not evidence that the decision is correct.** Its resolution is low (7×7), and it shows regions that influenced the score, not necessarily diseased regions. Manual review of 20 images: for confident positive cases (p≈0.98–1.00) the heat is on the chest; for cases the model missed (true=PNEU and p between 0.14 and 0.49) the heat is often on the corners, abdomen or top of the image (border 0.5–1.0); and for a few positives with p≈0.8 the heat is on the upper chest/neck. Doctor review is required.
9. **The "not a chest X-ray" filter is only a warning.** It has heuristics (resolution, contrast, brightness and aspect ratio) + the `possibly_not_chest_xray` warning from feature distance. Neither is guaranteed: a non-X-ray image may pass, and a real X-ray from another device may be flagged. The service **returns a label in all cases**, and the interface must display the warning.
10. **Lateral X-rays, medical devices in the image, and pneumonia cases with other diseases** are untested.

## Security and privacy
- There is no real patient data in the repo. Images fed to the service must be de-identified.
- DICOM: only the pixel data and the `ViewPosition` field are taken, and it is saved as PNG with no metadata. Any personal tags are ignored.
- `case_id` must not be a name or a national ID number.
- The checkpoint and `calibration.json` are not put in git.
- The service does not send any image to an external service.

## What is still missing
- External evaluation (de-identified Egyptian images with consent).
- Review of the OOD gate threshold (on Kaggle: test flag_rate 1.6%, and 100% of synthetic non-X-ray images) on external images and on real non-X-ray images (not only synthetic ones).
- Re-calibration on data closer to clinical reality, if available.
