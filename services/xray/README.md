# خدمة الأشعة (xray): تصنيف أشعة الصدر + Grad-CAM

> **ملاحظة مساعدة آلية، مش تشخيص، ومحتاجة مراجعة أخصائي أشعة.**
> الخدمة بتطلّع label واحتمالات وخريطة حرارة. القرار الطبي للدكتور بس.

## بتعمل إيه
صورة أشعة صدر (PNG أو JPEG أو DICOM) ← `xray.json` متوافق مع `mica_schemas.Xray` + صورة Grad-CAM.

- **الموديل:** TorchXRayVision DenseNet121 (`densenet121-res224-all`) + head بخرج واحد، اتعمله fine-tuning على Kaggle Chest X-Ray (Pneumonia)، وبعدها معايرة Platt على validation.
- **الـ labels:** `normal` / `pneumonia` / `uncertain`. "غير مؤكد" بتظهر لما الحالة قريبة من حد القرار (±1.0 في log-odds) أو لما احتمال الالتهاب الرئوي يكون `>= 0.5` وأقل من حد القرار المعاير (`near_decision_threshold`). عتبة القرار عالية (`~0.91`) لأن المعايرة اتعملت على نسبة انتشار Kaggle (~73% التهاب رئوي) واتظبطت على هدف sensitivity في validation، فبدون قاعدة الأمان دي كان ممكن `normal` يظهر مع احتمال التهاب رئوي أعلى من 50%. `prediction.probability` هو ثقة الـ label، و`probabilities.pneumonia` هو احتمال الالتهاب الفعلي — **اللي يتعرض للمستخدم هو `probabilities.pneumonia` مع `prediction.decision_threshold`**، مش ثقة الـ label.
- **النطاق:** أشعة أمامية (PA/AP) بس. الجانبية والأشعة غير الصدرية خارج النطاق.

## التشغيل
| متغير | معناه | الافتراضي |
|---|---|---|
| `XRAY_FAKE` | `1` يرجّع الـ fixture بدل الموديل (للتكامل مع الباك إند) | `1` |
| `XRAY_CKPT` | مسار الـ checkpoint | `/models/xray/ckpt_stage2.pt` |
| `XRAY_CAL` | مسار `calibration.json` | `/models/xray/calibration.json` |
| `XRAY_OOD` | مسار `ood_gate.npz` (اختياري: تحذير "ممكن مش أشعة صدر") | `/models/xray/ood_gate.npz` |
| `XRAY_OUT_DIR` | مكان حفظ الصور والـ heatmaps | `/tmp/xray_out` |

- `POST /run` (multipart: `file` + `case_id`) يرجّع `xray.json`. الـ `case_id` حروف وأرقام و`_-` بس (حد أقصى 64).
- `GET /files/{case_id}/{image.png|gradcam.png|xray.json}`
- `GET /health`
- `POST /demo/report` (form: `case_id`, `complaint` اختياري): بيطلّع **PDF تقرير عربي** من نتيجة الأشعة (للـ demo). محتاج `pip install python-docx` + `apt install libreoffice-writer fonts-hosny-amiri`. من غيرهم بيرجّع 501 ورسالة واضحة. التقرير مسودة: الأشعة بس، والباقي "غير مذكور في الجلسة"، وفيه الشكوى لو اتكتبت. الكود في `report_export/` (README جواه).
- `GET /demo`: صفحة عرض (ارفع صورة ← النتيجة + Grad-CAM). بتكلم `POST /run` بتاع نفس الخدمة. في وضع `XRAY_FAKE=1` النتيجة وهمية ومفيش صور.
- حد حجم الملف 20MB.
- ملفات الموديل (`ckpt_stage2.pt` و`calibration.json` و`ood_gate.npz` الاختياري) مش في الـ repo؛ بتتنزّل من صفحة **Releases** (tag `xray-v2.0` → `xray_v2_bundle.zip`) وتتنسخ جوا volume `/models/xray/` بأمر:
  ```powershell
  docker compose --profile cpu cp "PATH\ckpt_stage2.pt" xray-cpu:/models/xray/ckpt_stage2.pt
  docker compose --profile cpu cp "PATH\calibration.json" xray-cpu:/models/xray/calibration.json
  # اختياري (ممكن يعلّم صور حقيقية من أجهزة مختلفة كـ uncertain):
  # docker compose --profile cpu cp "PATH\ood_gate.npz" xray-cpu:/models/xray/ood_gate.npz
  docker compose --profile cpu restart xray-cpu
  ```
  أول تشغيل بينزّل أوزان TorchXRayVision (محتاج إنترنت مرة).
- لو الـ Grad-CAM فشل، الـ prediction بيرجع برضو مع `gradcam_failed` في `quality_warnings`.

`quality_warnings` الممكنة: `low_resolution`, `low_contrast`, `unusual_brightness`, `unusual_aspect_ratio`, `gradcam_focus_on_border`, `gradcam_failed`, `possibly_not_chest_xray`, `near_decision_threshold`.

`possibly_not_chest_xray` **تحذير، والـ label بيتحوّل تلقائيًا لـ `uncertain`**: بيتحسب من مسافة Mahalanobis بين الـ features بتاعة الصورة وصور التدريب. ممكن يطلع على أشعة صدر حقيقية من جهاز أو فئة عمرية مختلفة. الـ threshold اتظبط على Kaggle، فلازم يتراجع على الصور الخارجية.

## النتائج (الإصدار الحالي `xray-v2.0` — RSNA بالغين)
> الأرقام دي من `runs/xray_v2/results.md` (متولّدة أوتوماتيك من `python -m ml.evaluate` على Kaggle GPU).
الداتا: عيّنة متوازنة من **RSNA Pneumonia Detection Challenge** (بالغين)، 6,000 صورة مقسّمة 80/10/10 على مستوى المريض (`seed 42`):
train 4,800 (2,382 التهاب / 2,418 سليم) · val 600 · test 600 (315 التهاب / 285 سليم).

| | AUC | Sensitivity | Specificity | Precision | F1 | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| Baseline (موديل جاهز بدون تدريب) | 0.849 | 0.898 | 0.509 | 0.669 | 0.767 | 145 / 140 / 32 / 283 |
| Fine-tuned (`xray-v2.0`) | **0.895** | **0.921** | **0.684** | 0.763 | **0.835** | 195 / 90 / 25 / 290 |

**فترات الثقة 95% (bootstrap على المرضى):** AUC 0.870–0.919 · sensitivity 0.890–0.949 · specificity 0.629–0.738.
**المعايرة (Platt، على val):** `a=0.995, b=-0.014` (`ECE` على test = `0.032`).
**Parity بين التدريب والخدمة:** `max |p_training - p_service| = 0.00e+00 OK`.
**اختبار قطع الحواف (test AUC):** 0.00 → `0.895` · 0.08 → `0.896` · 0.12 → `0.889` · 0.18 → `0.874`.
**Grad-CAM++ (20 صورة من `ml.robustness`):** نسبة الصور التي فيها >50% من الحرارة على الحواف: **0%** (في الصحيح والغلط).
**حد "غير مؤكد" (`margin_logit = 1.0`):** coverage `0.752` (FN نزلت من 25 → 11، وFP نزلت من 90 → 47).
**توزيع `p_cal` على test:** السليم (median `0.161`, mean `0.268`) مقابل الالتهاب الرئوي (median `0.788`, mean `0.728`).

> **ملاحظة domain shift:** على صورتين خارجيتين من Radiopaedia (PA)، طلعت الدرجات منخفضة (`4%` للسليمة و`9%` لحالة التهاب رئوي) لأن صور RSNA أغلبها AP بتباين مختلف — وكان `ood_gate.npz` قد علّمها كـ `uncertain`. يُستخدم الموديل كأداة مساعدة فقط مع مراجعة أخصائي أشعة.

---

## النتائج السابقة (`xray_v1` — Kaggle أطفال، checkpoint ثابت)
> الأرقام دي من `runs/xray_v1/results.md` (متولّدة أوتوماتيك من `python -m ml.evaluate`). لو أعدتي التدريب أو غيّرتي أي إعداد، حدّثيها من الملف ده.
الداتا: Kaggle Chest X-Ray (Pneumonia)، 5,856 صورة من 2,790 مريض. التقسيم 80/10/10 **على مستوى المريض** (seed 42، موثّق في `splits.json`):
train 4,693 · val 592 · test 571 (399 التهاب / 172 سليم).
الـ threshold اتحدد على val (هدف: sensitivity ≥ 90%) واتطبق مرة واحدة على test.

| | AUC | Sensitivity | Specificity | Precision | F1 | TN / FP / FN / TP |
|---|---|---|---|---|---|---|
| Baseline (موديل جاهز بدون تدريب) | 0.831 | 0.892 | 0.494 | 0.804 | 0.846 | 85 / 87 / 43 / 356 |
| Fine-tuned | **0.990** | **0.872** | **0.988** | 0.994 | 0.929 | 170 / 2 / 51 / 348 |

**فترات الثقة 95% (bootstrap على المرضى، fine-tuned):** AUC 0.984–0.996 · sensitivity 0.833–0.904 · specificity 0.970–1.000.

**المعايرة (Platt، على val):** a=1.051, b=1.481. الـ ECE على test نزل من 0.075 (خام) لـ 0.021.

**حد "غير مؤكد" (`margin_logit = 1.0`):** على test الموديل بيدّي حكم لـ 90.0% من الحالات.
- على الحالات المؤكدة: sensitivity 0.914 وspecificity 1.000.
- حوالي 13% من الحالات الموجبة (52 حالة) وحوالي 3% من السليمة (5 حالات) بتتحول لـ "غير مؤكد" للدكتور.
- الحالات الموجبة اللي اتفوّتت (FN) نزلت من 51 لـ 30، والإنذارات الكاذبة (FP) من 2 لـ 0.
- على val الـ coverage 89.2%.

**اختبار قطع الحواف (من `metrics_ablation.json`، الـ checkpoint الحالي):** بنغطّي نسبة من حواف الصورة بالأسود ونقيس الـ AUC على test. من غير تغطية 0.990، وتغطية 8% → 0.987، و12% → 0.982، و18% → 0.958. يعني الأداء بيقل شوية مع قطع الحواف (مش بيهوي)، فالموديل مش معتمد على الأركان وحدها، لكن فيه اعتماد جزئي عليها.

الملفات: `metrics_baseline.json`, `metrics_compare.json`, `metrics_ablation.json`, `calibration.json`, `reliability_test.png`. الأرقام بتتغيّر شوية بين مرات التدريب (مثلًا sensitivity من 0.90 لـ 0.87 بين تدريبين)، والجدول ده يخص الـ checkpoint المحفوظ في `runs/xray_v1`.

## السكربتات (`services/xray/ml/`)
الشرح الكامل خطوة بخطوة في `ml/HOW_TO_RUN.md`، وللتشغيل على Colab `ml/run_in_colab.ipynb`. كلها بتتشغّل من `services/xray`.

| الأمر | الغرض |
|---|---|
| `python -m ml.prepare_data` | تنزيل Kaggle، تقسيم بالمريض (من غير تسريب)، `splits.json` |
| `python -m ml.train` | fine-tuning مرحلتين، seeds ثابتة، `run_info.json` بالإصدارات |
| `python -m ml.evaluate` | baseline vs fine-tuned، فترات ثقة (bootstrap بالمريض)، معايرة، حد "غير مؤكد"، `calibration.json`، `results.md` |
| `python -m ml.robustness` | تأكيد إن الخدمة = التدريب، اختبار قطع الحواف، 20 Grad-CAM للمراجعة |
| `python -m ml.fit_ood_gate` | تحذير "ممكن مش أشعة صدر" |
| `python -m ml.external_eval` | تقييم على صور من مصدر تاني بنفس الموديل المجمّد (من غير إعادة ظبط) |

اختبارات: `XRAY_FAKE=1 python -m pytest tests -q` (بتشتغل من غير GPU ولا داتا، وبتجرّب السكربتات بموديل وهمي).

## المحدودية (لازم تتقرا قبل أي استخدام)
1. **داتا أطفال من مستشفى واحد.** الصور في Kaggle لأطفال عمرهم 1–5 سنين تقريبًا. الأداء على بالغين أو أجهزة ومستشفيات تانية **غير معروف**. الموديل الجاهز نفسه كان ضعيف جدًا (specificity 0.49) على الداتا دي، يعني الفرق بين الفئات والأجهزة مؤثر فعلًا.
2. **مفيش تقييم خارجي لحد دلوقتي.** كل الأرقام فوق من نفس الداتاسيت. الـ test ده in-distribution، ومينفعش يتقري على إنه أداء متوقع على صور مصرية. *(يتحدّث لما يتوفر external test بموافقة.)*
3. **NIH وRSNA مش external حقيقي.** أوزان TorchXRayVision الأصلية مدرّبة على "أكبر عدد من الداتاسيتس المتاحة" (حسب الـ paper)، والمرجّح إن NIH وRSNA من ضمنها. فاستخدامهم كاختبار خارجي هيدّي نتيجة متفائلة.
4. **المعايرة على نسبة Kaggle.** حوالي 73% من صور Kaggle التهاب رئوي، وده أعلى بكتير من الواقع. فالاحتمال المعروض هو "درجة الموديل" مش احتمال إكلينيكي حقيقي. يتعرض في الواجهة بالتنويه.
5. **الـ sensitivity على test (0.872) أقل من هدف 0.90 اللي اتحدد على val (0.902).** الفرق بين val وtest وفترة الثقة العريضة (0.833–0.904) معناهم إن الرقم ده مش مستقر. الحد ده سياسة طبية: لو الأولوية ما نفوّتش مريض، نرفع هدف الـ sensitivity على val (`--sens-target 0.95`) على حساب specificity.
6. **عينة الاختبار صغيرة:** 172 صورة سليمة فقط، فأي نسبة (specificity مثلًا) فيها هامش خطأ واضح. وبعض الصور من نفس المريض بتتعامل كمريض واحد اعتمادًا على اسم الملف.
7. **تصنيفات Kaggle** اتعملت بمراجعة خبراء، لكن مش مضمونة 100% (فيها label noise معروف).
8. **Grad-CAM مش دليل على صحة القرار.** الخريطة دلوقتي بتتحسب بـ Grad-CAM++ على `denseblock4` (بدل Grad-CAM العادي)، لكن التحقق من التمركز على أشعة صدر حقيقية **لسه ما اتعملش**. الدقة المكانية محدودة (feature map 7×7)، وهي بتوضح مناطق أثّرت على الدرجة مش بالضرورة مناطق مرضية. **من الطريقة السابقة (Grad-CAM العادي):** مراجعة يدوية لـ 20 صورة: الحالات الموجبة المؤكدة (p≈0.98–1.00) الحرارة فيها على الصدر؛ أما الحالات اللي الموديل فوّتها (true=PNEU وp بين 0.14 و0.49) فالحرارة فيها غالبًا على أركان أو بطن أو أعلى الصورة (border 0.5–1.0)؛ وكام موجبة p≈0.8 الحرارة فيها على أعلى الصدر/الرقبة. وفي سكربت `ml.robustness` (20 صورة: 10 غلط و10 صح) نسبة الصور اللي أكتر من نص الحرارة فيها على الحواف بالطريقة السابقة: 70% في الغلط و60% في الصح، يعني الحرارة على الحواف شائعة حتى في الحالات الصح. **لازم إعادة تشغيل `python -m ml.robustness` وإعادة مراجعة الـ 20 خريطة بعد الانتقال لـ Grad-CAM++.** ملاحظة وصفية (n=2، مش مقياس، قبل الانتقال لـ Grad-CAM++): على أشعة صدر سليمة لبالغ الحرارة كانت على القلب/الـ mediastinum (`P(pneumonia)=0.76`)؛ وعلى أشعة لبالغ بتكثف في الفص السفلي الأيمن التصنيف كان `pneumonia` (`0.99`) لكن الحرارة كانت على الـ right hilum/الجزء الأوسط مش على التكثف نفسه. لازم مراجعة دكتور.
9. **فلتر "مش أشعة صدر" تحذير بس.** فيه heuristics (دقة وتباين وسطوع ونسبة أبعاد) + تحذير `possibly_not_chest_xray` من مسافة الـ features. الاتنين مش مضمونين: صورة مش أشعة ممكن تعدّي، وأشعة حقيقية من جهاز تاني ممكن تتعلّم. الخدمة **بترجّع label في كل الأحوال** والواجهة لازم تعرض التحذير.
10. **الأشعة الجانبية، والأجهزة الطبية في الصورة، وحالات الالتهاب مع أمراض تانية** غير مختبرة.
11. **الملف الأصلي المرفوع (بما فيه أي DICOM tags)** يفضل محفوظ في upload volume بتاعة خدمة `api` لحد ما يمسحه نظام الـ retention (`UPLOAD_RETENTION_HOURS`).

## الأمان والخصوصية
- مفيش داتا مريض حقيقية في الـ repo. الصور اللي بتدخل الخدمة لازم تكون مخفية الهوية.
- DICOM: بيتاخد منه pixel data وحقل `ViewPosition` بس، وبيتحفظ PNG من غير metadata. أي tags شخصية بتتجاهل.
- الـ `case_id` ما يكونش اسم أو رقم قومي.
- الـ checkpoint و`calibration.json` مش بيتحطوا في git.
- الخدمة مش بتتبعت أي صورة لخدمة خارجية.

## اللي لسه ناقص
- إعادة توليد `results.md` وجداول الـ coverage والـ band بتشغيل `python -m ml.evaluate` بعد تعديل قاعدة القرار (`p >= 0.5` → `uncertain`).
- تقييم خارجي (صور مصرية مخفية الهوية بموافقة).
- مراجعة threshold الـ OOD gate (على Kaggle: flag_rate test 1.6%، والصور الاصطناعية اللي مش أشعة 100%) على صور خارجية وصور مش أشعة حقيقية (مش بس الاصطناعية).
- إعادة المعايرة على داتا أقرب للواقع الإكلينيكي لو اتوفرت.
