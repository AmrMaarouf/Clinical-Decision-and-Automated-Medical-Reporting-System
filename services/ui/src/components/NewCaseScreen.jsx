  import { useState } from "react";
  import { createCase, processCase, uploadCaseFile } from "../api";
  import {
    AlertCircleIcon,
    ArrowLeftIcon,
    AudioLinesIcon,
    CheckIcon,
    FlaskConicalIcon,
    ImageIcon,
    LockKeyholeIcon,
    SparklesIcon,
    UploadCloudIcon,
  } from "./Icons";

  const SLOTS = [
    {
      key: "audio",
      label: "تسجيل الاستشارة",
      desc: "WAV أو MP3 أو M4A",
      accept: ".wav,.mp3,.m4a",
      icon: <AudioLinesIcon />,
    },
    {
      key: "labs",
      label: "نتائج المختبر",
      desc: "PDF أو PNG أو JPG",
      accept: ".pdf,.png,.jpg,.jpeg",
      icon: <FlaskConicalIcon />,
    },
    {
      key: "xray",
      label: "صورة الأشعة",
      desc: "PNG أو JPG أو DICOM",
      accept: ".png,.jpg,.jpeg,.dcm",
      icon: <ImageIcon />,
    },
  ];

  export default function NewCaseScreen({ onCreated, onBack }) {
    const [files, setFiles] = useState({ audio: null, labs: null, xray: null });
    const [dragKey, setDragKey] = useState("");
    const [busy, setBusy] = useState(false);
    const [error, setError] = useState("");

    function setSlotFile(key, file) {
      if (!file) return;
      setFiles((prev) => ({ ...prev, [key]: file }));
    }

    async function handleSubmit(e) {
      e.preventDefault();
      setError("");
      setBusy(true);
      try {
        const { case_id } = await createCase();
        for (const slot of SLOTS) {
          if (files[slot.key]) {
            await uploadCaseFile(case_id, slot.key, files[slot.key]);
          }
        }
        const { task_id } = await processCase(case_id);
        await onCreated(case_id, task_id);
      } catch (err) {
        setError(err.message || "تعذر إنشاء الحالة");
      } finally {
        setBusy(false);
      }
    }

    const chosenCount = Object.values(files).filter(Boolean).length;

    return (
      <>
        <div className="page-header">
          <div>
            <div className="eyebrow">حالة جديدة</div>
            <h1>أنشئ حالة طبية</h1>
            <p>أرفق المدخلات المتاحة (اختياري في وضع التجربة) وابدأ المعالجة تلقائيًا.</p>
          </div>
          <button className="secondary-button" onClick={onBack} disabled={busy}>
            <ArrowLeftIcon rotate180 /> العودة للحالات
          </button>
        </div>

        <form className="new-case-layout" onSubmit={handleSubmit}>
          <div className="new-case-main">
            <div className="form-card">
              <div className="card-title-row">
                <div>
                  <h2>المدخلات الطبية</h2>
                  <p>اسحب الملفات هنا أو اضغط لاختيارها، ثم اضغط حفظ وبدء المعالجة.</p>
                </div>
                <span className="input-count">{chosenCount} / 3 ملفات</span>
              </div>

              {error && (
                <div className="inline-alert error">
                  <AlertCircleIcon /> {error}
                </div>
              )}

              <div className="upload-grid">
                {SLOTS.map((slot) => {
                  const file = files[slot.key];
                  return (
                    <label
                      key={slot.key}
                      className={`upload-card ${file ? "has-file" : ""} ${dragKey === slot.key ? "dragging" : ""}`}
                      onDragOver={(e) => {
                        e.preventDefault();
                        if (dragKey !== slot.key) setDragKey(slot.key);
                      }}
                      onDragLeave={(e) => {
                        if (!e.currentTarget.contains(e.relatedTarget)) setDragKey("");
                      }}
                      onDrop={(e) => {
                        e.preventDefault();
                        setDragKey("");
                        setSlotFile(slot.key, e.dataTransfer?.files?.[0]);
                      }}
                    >
                      <input
                        type="file"
                        accept={slot.accept}
                        onChange={(e) => {
                          setSlotFile(slot.key, e.target.files?.[0]);
                          e.target.value = "";
                        }}
                        disabled={busy}
                      />
                      <div className="upload-icon">{file ? <CheckIcon /> : slot.icon}</div>
                      <strong>{file ? file.name : slot.label}</strong>
                      <span>
                        {file ? `${(file.size / 1024).toFixed(0)} KB • جاهز للرفع` : slot.desc}
                      </span>
                      <div className="upload-cta">
                        {file ? (
                          "تغيير الملف"
                        ) : (
                          <>
                            <UploadCloudIcon /> اختر ملفًا أو اسحبه
                          </>
                        )}
                      </div>
                    </label>
                  );
                })}
              </div>
            </div>

            <div className="form-actions">
              <button type="button" className="secondary-button" onClick={onBack} disabled={busy}>
                إلغاء
              </button>
              <button type="submit" className="primary-button" disabled={busy}>
                <span>{busy ? "جاري الإنشاء والمعالجة..." : "حفظ وبدء المعالجة"}</span>
                <ArrowLeftIcon />
              </button>
            </div>
          </div>

          <aside className="new-case-aside">
            <div className="aside-callout">
              <div className="callout-icon">
                <SparklesIcon />
              </div>
              <h3>ماذا سيحدث بعد الحفظ؟</h3>
              <p>سيعالج MICA كل مدخل في الخلفية عبر Celery Worker، ويمكنك متابعة التقدم مباشرة.</p>
              <div className="mini-process">
                <span>
                  <CheckIcon /> تفريغ الصوت والأدلة
                </span>
                <span>
                  <CheckIcon /> استخراج القيم الطبية
                </span>
                <span>
                  <CheckIcon /> بناء التقرير العربي
                </span>
              </div>
            </div>

            <div className="privacy-card">
              <LockKeyholeIcon />
              <div>
                <strong>خصوصية سريرية</strong>
                <p>الحالات محمية بصلاحيات الطبيب وكل عملية تُسجّل في سجل المراجعة.</p>
              </div>
            </div>
          </aside>
        </form>
      </>
    );
  }
