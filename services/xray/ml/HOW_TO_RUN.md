# إزاي تشغّلي جزء الأشعة (خطوة خطوة)

> الخلاصة: **VS Code مجرد محرر.** الكود نفسه بيتشغّل بأمر `python -m ml.اسم_الملف` من الـ terminal.
> **التدريب لازم على Colab (فيه GPU)**، والباقي (الاختبارات والتعديل) تقدري تعمليه على جهازك.

## 0) اللي بتحتاجيه مرة واحدة على جهازك (Windows)
1. **Python 3.11** من python.org (وقت التثبيت علّمي على **Add Python to PATH**).
2. **VS Code** + إضافة **Python** (من تبويب Extensions). اختياري: إضافة **Jupyter**.
3. افتحي مجلد الـ repo: `File → Open Folder` واختاري المجلد الرئيسي `Clinical-Decision-...`.
4. افتحي الـ terminal: `Ctrl + ` ` (علامة الـ backtick). هيفتح جوه `services/xray` تلقائيًا (من إعدادات `.vscode`).
5. جهّزي البيئة:
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # لو طلع خطأ صلاحيات:  Set-ExecutionPolicy -Scope Process Bypass
pip install -r requirements-ml.txt
pip install -e ..\..\schemas
```
6. اختاري الـ interpreter: `Ctrl+Shift+P` ← **Python: Select Interpreter** ← اختاري اللي فيه `.venv`.

## 1) تأكدي إن كل حاجة سليمة (من غير GPU ولا داتا)
```powershell
$env:XRAY_FAKE="1"; python -m pytest tests -q
```
المفروض يظهر `passed` لكل الاختبارات. ده بيجرّب الـ API والمنطق وسكربتات التقييم بموديل وهمي.
(في VS Code تقدري كمان تفتحي أيقونة الـ **Testing** وتدوسي Run.)

## 2) تشغيل الـ pipeline الحقيقي
الأحسن تشغّليه على **Colab** (افتحي `ml/run_in_colab.ipynb` وشغّلي الخلايا بالترتيب). والأوامر دي هي اللي جواه، ولو عندك GPU على جهازك تقدري تشغّليها من الـ terminal:

| # | الأمر | بيعمل إيه | بيطلّع إيه |
|---|---|---|---|
| 1 | `python -m ml.prepare_data --out data` | ينزّل Kaggle ويقسّم **بالمريض** | `data/manifest.csv`, `splits.json` |
| 2 | `python -m ml.train --data data --out runs/xray_v1` | تدريب مرحلتين | `ckpt_stage2.pt`, `train_log.json`, `run_info.json` |
| 3 | `python -m ml.evaluate --run runs/xray_v1 --data data` | تقييم + معايرة + حد "غير مؤكد" + فترات الثقة | `calibration.json`, `results.md`, `metrics_final.json`, `reliability_test.png` |
| 4 | `python -m ml.robustness --run runs/xray_v1 --data data` | فحص إن الخدمة = التدريب، واختبار قطع الحواف، و20 heatmap | `gradcam_review.png`, `metrics_ablation.json` |
| 5 | `python -m ml.fit_ood_gate --run runs/xray_v1 --data data` | تحذير "ممكن مش أشعة صدر" | `ood_gate.npz`, `ood_report.json` |
| 6 | `python -m ml.external_eval --run runs/xray_v1 --images <فولدر> --labels <csv>` | اختبار على صور مصرية بنفس الموديل المجمّد | `external_results.md` |

**مسار سريع (من غير إعادة تدريب):** لو عايزة تفضلي على الـ checkpoint بتاع الـ notebook، حطّيه في `runs/xray_v1/ckpt_stage2.pt` (من Drive: `mica_xray/ckpt_stage2.pt`) وابدأي من الخطوة 1 بس مع `--reuse-splits splits.json` (نفس الـ split القديم)، وبعدين 3 و4 و5. اللي بعد كده من غير الخطوة 2.

لو غيّرتي أي حاجة في الخطوة 2 (تدريب جديد)، الأرقام هتتغيّر شوية. **اللي يتكتب في التقرير هو اللي في `results.md` بالظبط.**

### تشغيل بالضغط (F5) في VS Code
افتحي تبويب **Run and Debug** واختاري `1) prepare_data` … `6) external_eval` من القائمة. (ملف `.vscode/launch.json` جاهز. لو عندك `.vscode` قديم ادمجيه.)
زرار ▶ فوق يمين الملف **ما بيشتغلش** مع الملفات دي لأنها بتاخد arguments. استخدمي الـ terminal أو F5.

## 3) ملف `labels.csv` للصور المصرية
```
file,label,patient
img_001.png,pneumonia,P01
img_002.png,normal,P02
```
`label` = `normal` أو `pneumonia`، و`patient` اختياري (لو فيه أكتر من صورة لنفس المريض). **ما تكتبيش أسماء مرضى في أسماء الملفات.** الصور لازم تكون مخفية الهوية وبموافقة. الإخراج بيستخدم `case_001...` وملف `id_map.csv` الخاص (**ما يترفعش على git**).

## 4) لو حصل خطأ
| الخطأ | الحل |
|---|---|
| `No module named 'ml'` أو `'src'` | إنتي مش جوه `services/xray`. اعملي `cd services\xray` |
| `No module named 'mica_schemas'` | `pip install -e ..\..\schemas` |
| `CUDA out of memory` | `--batch 16` في `ml.train` |
| Kaggle بيطلب تسجيل دخول | في Python: `import kagglehub; kagglehub.login()` أو نزّلي الداتا يدويًا واستخدمي `--root` |
| `images not found` | استخدمي `--root` وحطّي فولدر الداتا |
| التدريب بطيء جدًا | ده طبيعي من غير GPU. استخدمي Colab |
| `Activate.ps1 cannot be loaded` | `Set-ExecutionPolicy -Scope Process Bypass` |

## 5) إيه اللي يتحط في الـ Docker
ملفين بس من `runs/xray_v1/`: `ckpt_stage2.pt` و`calibration.json` (+ `ood_gate.npz` اختياري) ← في volume `/models/xray/`. **ما بيتحطوش في git.**
