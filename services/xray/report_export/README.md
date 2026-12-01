# report_export: تحويل report.json لـ PDF وWord (عربي RTL)

بياخد `report.json` (متوافق مع `mica_schemas.Report`) ويطلّع ملف **DOCX** و**PDF** عربي من اليمين لليسار.
المسار حسب الـ guide (Task 4): `python-docx` (مع RTL وخط عربي) ثم LibreOffice للتحويل لـ PDF.

## التشغيل
```bash
# من فولدر services/report_export (والـ schemas متسطبة: pip install /schemas)
pip install -r requirements.txt
python -m report_export tests/data/report_demo.json --out out --fmt both     # pdf | docx | both
```

من الكود (مثلًا في الـ API):
```python
from report_export import export_report
paths = export_report(report_dict_or_Report, "/tmp/exports", fmt="pdf")   # {"pdf": Path(...)}
```
مثال endpoint للباك إند (`GET /cases/{id}/export?fmt=docx|pdf`):
```python
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool
paths = await run_in_threadpool(export_report, report, out_dir, fmt)
return FileResponse(paths[fmt])
```
التحويل بياخد ثواني، فشغّليه في threadpool أو في worker مش في الـ event loop مباشرة.

## اللي بيظهر في الملف
- عنوان، رقم الحالة، **حالة التقرير** (مسودة / تمت المراجعة / موقّع) وجملة تنبيه لو لسه مسودة.
- الـ 7 أقسام بالترتيب الثابت. القسم الفاضي بيظهر "غير مذكور في الجلسة" بخط رمادي مائل، من غير تأليف.
- تحت كل قسم: علامة "صيغ بواسطة الذكاء الاصطناعي" و"يحتاج مراجعة الدكتور" (لو موجودة) + **المصادر**.
- قسم "ملاحظات الفحص الآلي" لو فيه `unsupported_claims`.
- نسخة الموديل والـ prompt لو موجودة، وتذييل "ملاحظة مساعدة آلية، ليست تشخيصًا" + رقم الصفحة.
- التقرير بيتحقق من الـ schema قبل التصدير، فتقرير غير صالح (مثلًا التقييم من غير `requires_review`) بيترفض.

## متطلبات النظام (Docker)
`libreoffice-writer` و`fontconfig` وخط عربي (`fonts-hosny-amiri` أو `fonts-noto-core`). مكتوبين في `Dockerfile.snippet`، وبيتحطوا قبل `USER app`.
الكود بيختار أول خط عربي موجود (Amiri ثم Noto Naskh ثم Noto Sans Arabic ثم DejaVu Sans). من غير خط عربي حقيقي هيطلع بـ DejaVu، وهو مقروء بس شكله أقل جمالًا.

## الاختبار
`PYTHONPATH=<schemas/src>:. python -m pytest tests -q` (9 اختبارات، والـ PDF بيتخطّى لو LibreOffice مش موجود).

## اللي اتجرّب واللي لا
- اتجرّب هنا: توليد DOCX وPDF من الـ fixture، وفحص بصري للصفحة (الحروف متصلة، الاتجاه صح، الأرقام والإنجليزي في أماكنهم).
- **ماجرّبتش:** Docker image نفسها (تنزيل الخطوط والحزم)، ولا فتح الـ DOCX في Microsoft Word نفسه (اتجرّب LibreOffice بس).
- **افحصي بعينك** الـ PDF على 3 حالات قبل التسليم (الـ guide بيطلب كده)، خصوصًا تقرير فيه نص طويل أو أسماء أدوية إنجليزي.
