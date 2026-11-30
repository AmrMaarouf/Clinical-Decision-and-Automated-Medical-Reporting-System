# How to run the X-ray part (step by step)

> Summary: **VS Code is just an editor.** The code itself runs with the command `python -m ml.<file_name>` from the terminal.
> **Training must be done on Colab (it has a GPU)**, and the rest (tests and editing) you can do on your own machine.

## 0) What you need once on your machine (Windows)
1. **Python 3.11** from python.org (during installation, tick **Add Python to PATH**).
2. **VS Code** + the **Python** extension (from the Extensions tab). Optional: the **Jupyter** extension.
3. Open the repo folder: `File → Open Folder` and choose the main folder `Clinical-Decision-...`.
4. Open the terminal: `Ctrl + ` ` (the backtick key). It opens inside `services/xray` automatically (from the `.vscode` settings).
5. Prepare the environment:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # if a permissions error appears:  Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements-ml.txt
pip install -e ..\..\schemas
```
6. Choose the interpreter: `Ctrl+Shift+P` → **Python: Select Interpreter** → pick the one with `.venv`.

## 1) Make sure everything is fine (no GPU or data needed)
```powershell
$env:XRAY_FAKE="1"; python -m pytest tests -q
```
You should see `passed` for all tests. This exercises the API, the logic and the evaluation scripts with a fake model.
(In VS Code you can also open the **Testing** icon and press Run.)

## 2) Running the real pipeline
It is best to run it on **Colab** (open `ml/run_in_colab.ipynb` and run the cells in order). The commands below are the ones inside it, and if you have a GPU on your machine you can run them from the terminal:

| # | Command | What it does | What it produces |
|---|---|---|---|
| 1 | `python -m ml.prepare_data --out data` | downloads Kaggle and splits **by patient** | `data/manifest.csv`, `splits.json` |
| 2 | `python -m ml.train --data data --out runs/xray_v1` | two-stage training | `ckpt_stage2.pt`, `train_log.json`, `run_info.json` |
| 3 | `python -m ml.evaluate --run runs/xray_v1 --data data` | evaluation + calibration + "uncertain" threshold + confidence intervals | `calibration.json`, `results.md`, `metrics_final.json`, `reliability_test.png` |
| 4 | `python -m ml.robustness --run runs/xray_v1 --data data` | check that the service = training, edge-cropping test, and 20 heatmaps | `gradcam_review.png`, `metrics_ablation.json` |
| 5 | `python -m ml.fit_ood_gate --run runs/xray_v1 --data data` | "possibly not a chest X-ray" warning | `ood_gate.npz`, `ood_report.json` |
| 6 | `python -m ml.external_eval --run runs/xray_v1 --images <folder> --labels <csv>` | test on Egyptian images with the same frozen model | `external_results.md` |

**Fast path (no retraining):** if you want to stay with the notebook's checkpoint, put it in `runs/xray_v1/ckpt_stage2.pt` (from Drive: `mica_xray/ckpt_stage2.pt`) and start from step 1 only, with `--reuse-splits splits.json` (the same old split), then 3, 4 and 5. After that, skip step 2.

If you change anything in step 2 (new training), the numbers will change slightly. **What gets written in the report is exactly what is in `results.md`.**

### Running with a click (F5) in VS Code
Open the **Run and Debug** tab and choose `1) prepare_data` … `6) external_eval` from the list. (The `.vscode/launch.json` file is ready. If you have an old `.vscode`, merge it.)
The ▶ button at the top right of the file **does not work** with these files because they take arguments. Use the terminal or F5.

## 3) The `labels.csv` file for Egyptian images
```
file,label,patient
img_001.png,pneumonia,P01
img_002.png,normal,P02
```
`label` = `normal` or `pneumonia`, and `patient` is optional (if there is more than one image for the same patient). **Do not write patient names in file names.** Images must be de-identified and used with consent. The output uses `case_001...` and a private `id_map.csv` file (**must not be pushed to git**).

## 4) If an error happens
| Error | Fix |
|---|---|
| `No module named 'ml'` or `'src'` | You are not inside `services/xray`. Run `cd services\xray` |
| `No module named 'mica_schemas'` | `pip install -e ..\..\schemas` |
| `CUDA out of memory` | `--batch 16` in `ml.train` |
| Kaggle asks for login | In Python: `import kagglehub; kagglehub.login()` or download the data manually and use `--root` |
| `images not found` | Use `--root` and point to the data folder |
| Training is very slow | That is normal without a GPU. Use Colab |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass` |

## 5) What goes in Docker
Only two files from `runs/xray_v1/`: `ckpt_stage2.pt` and `calibration.json` (+ `ood_gate.npz` optional) → in the volume `/models/xray/`. **They are not put in git.**
