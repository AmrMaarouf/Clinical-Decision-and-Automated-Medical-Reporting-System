import { useEffect, useState } from "react";
import {
  getArtifact,
  getReport,
  getTask,
  getXrayGradcamUrl,
  listFiles,
  processCase,
  uploadCaseFile,
} from "../api";
import {
  AlertCircleIcon,
  ArrowLeftIcon,
  AudioLinesIcon,
  CheckCircle2Icon,
  CheckIcon,
  FileTextIcon,
  FlaskConicalIcon,
  ImageIcon,
  InfoIcon,
  Loader2Icon,
  LockKeyholeIcon,
  ShieldCheckIcon,
  SparklesIcon,
  TrashIcon,
  UploadCloudIcon,
  XCircleIcon,
} from "./Icons";

const STAGES = [
  { key: "asr", title: "تفريغ الاستشارة الصوتية", desc: "تحويل الكلام العربي وتمييز المتحدثين" },
  { key: "extract", title: "استخراج المعطيات السريرية", desc: "الشكوى، الأعراض، الأدوية، والتاريخ" },
  { key: "labs", title: "استخراج نتائج المختبر", desc: "قراءة القيم والوحدات والمدى المرجعي" },
  { key: "xray", title: "تحليل صورة الأشعة", desc: "رصد العلامات البصرية المساعدة" },
  { key: "report", title: "بناء التقرير الطبي", desc: "تجميع الأقسام الـ 7 وربطها بالمصادر" },
];

const UPLOAD_META = [
  { kind: "audio", title: "تسجيل الاستشارة", accept: ".wav,.mp3,.m4a", icon: <AudioLinesIcon /> },
  { kind: "labs", title: "نتائج المختبر", accept: ".pdf,.png,.jpg,.jpeg", icon: <FlaskConicalIcon /> },
  { kind: "xray", title: "صورة الأشعة", accept: ".png,.jpg,.jpeg,.dcm", icon: <ImageIcon /> },
];

const FLAG_AR = {
  low: "منخفض",
  normal: "طبيعي",
  high: "مرتفع",
  unknown: "غير معروف",
};

const XRAY_LABEL_AR = {
  normal: "طبيعي",
  pneumonia: "اشتباه التهاب رئوي",
  uncertain: "غير مؤكد",
};

const XRAY_WARN_AR = {
  low_resolution: "دقة الصورة منخفضة",
  low_contrast: "تباين الصورة ضعيف",
  unusual_brightness: "سطوع غير معتاد",
  unusual_aspect_ratio: "نسبة أبعاد غير معتادة",
  gradcam_focus_on_border: "خريطة الحرارة مركزة على الحواف، النتيجة أقل موثوقية",
  gradcam_failed: "تعذّر إنشاء خريطة الحرارة",
  possibly_not_chest_xray: "الصورة غالبًا مش أشعة صدر، النتيجة غير صالحة وما تتعتمدش",
  near_decision_threshold:
    "احتمال الالتهاب الرئوي أعلى من 50% لكنه أقل من حد القرار المعاير — يحتاج مراجعة أخصائي أشعة",
};

function formatUnit(unit) {
  if (!unit) return "";
  const parts = unit.split(/((?:x\s*)?10\^\d+)/gi);
  return parts.map((sp, i) => {
    const m = sp.match(/^(?:x\s*)?10\^(\d+)$/i);
    if (m) {
      return (
        <span key={i}>
          {"×10"}
          <sup>{m[1]}</sup>
        </span>
      );
    }
    return sp.replace(/\/uL\b/g, "/µL");
  });
}

export default function CaseDetailScreen({
  caseId,
  initialTaskId,
  doctorName,
  onBack,
  onOpenReport,
  onDeleteCase,
}) {
  const [files, setFiles] = useState([]);
  const [task, setTask] = useState(null);
  const [report, setReport] = useState(null);
  const [transcript, setTranscript] = useState(null);
  const [labs, setLabs] = useState(null);
  const [xray, setXray] = useState(null);
  const [gradcamUrl, setGradcamUrl] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function loadAll() {
    setError("");
    const [f] = await Promise.all([listFiles(caseId)]);
    setFiles(f);

    const loadOptional = async (fn, setter) => {
      try {
        setter(await fn());
      } catch (e) {
        if (e.status === 409) setter(null);
        else throw e;
      }
    };

    await Promise.all([
      loadOptional(() => getReport(caseId), setReport),
      loadOptional(() => getArtifact(caseId, "asr"), setTranscript),
      loadOptional(() => getArtifact(caseId, "labs"), setLabs),
      loadOptional(() => getArtifact(caseId, "xray"), setXray),
    ]);
  }

  useEffect(() => {
    setTask(null);
    setGradcamUrl(null);
    loadAll().catch((e) => setError(e.message));
  }, [caseId]);

  useEffect(() => {
    if (!xray) {
      setGradcamUrl(null);
      return undefined;
    }
    let active = true;
    let objectUrl = null;
    getXrayGradcamUrl(caseId)
      .then((url) => {
        if (!active) {
          if (url) URL.revokeObjectURL(url);
          return;
        }
        objectUrl = url;
        setGradcamUrl(url);
      })
      .catch(() => {
        if (active) setGradcamUrl(null);
      });
    return () => {
      active = false;
      if (objectUrl) URL.revokeObjectURL(objectUrl);
    };
  }, [caseId, xray]);

  useEffect(() => {
    if (!initialTaskId) return;
    getTask(initialTaskId)
      .then(setTask)
      .catch((e) => setError(e.message));
  }, [initialTaskId]);

  useEffect(() => {
    if (!task || (task.status !== "queued" && task.status !== "running")) return;
    const id = setInterval(async () => {
      try {
        const next = await getTask(task.task_id);
        setTask(next);
        if (next.status !== "queued" && next.status !== "running") {
          clearInterval(id);
          await loadAll();
        }
      } catch (e) {
        clearInterval(id);
        setError(e.message);
      }
    }, 1200);
    return () => clearInterval(id);
  }, [task?.task_id, task?.status]);

  async function handleUpload(kind, file) {
    if (!file || busy) return;
    setError("");
    setBusy(true);
    try {
      await uploadCaseFile(caseId, kind, file);
      setFiles(await listFiles(caseId));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleProcess() {
    setError("");
    setBusy(true);
    try {
      const { task_id } = await processCase(caseId);
      setTask(await getTask(task_id));
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const processing = task && (task.status === "queued" || task.status === "running");

  const doneCount = task
    ? STAGES.filter((s) => task.stages[s.key] === "done").length
    : report
    ? STAGES.length
    : 0;
  const pct = Math.round((doneCount / STAGES.length) * 100);

  const stepStatus = (key) => {
    if (task?.stages?.[key]) return task.stages[key];
    if (report) return "done";
    return "pending";
  };

  return (
    <>
      <div className="detail-topline">
        <button className="back-link" onClick={onBack}>
          <ArrowLeftIcon rotate180 /> كل الحالات
        </button>
        <div className="detail-actions">
          <button className="danger-button small" onClick={onDeleteCase} disabled={busy || processing}>
            <TrashIcon /> حذف الحالة
          </button>
          <button className="primary-button small" onClick={handleProcess} disabled={busy || processing}>
            {processing ? (
              <>
                <Loader2Icon spin /> جارٍ التشغيل…
              </>
            ) : report ? (
              "إعادة المعالجة"
            ) : (
              "بدء المعالجة"
            )}
          </button>
        </div>
      </div>

      <div className="detail-title-row">
        <div>
          <div className="eyebrow">تفاصيل الحالة</div>
          <h1>ملف الحالة #{caseId}</h1>
          <p>د. {doctorName} • كل خطوة قابلة للمراجعة مع الأدلة الأصلية</p>
        </div>
        <div className="detail-title-note">
          <ShieldCheckIcon />
          <span>التقارير مسودات مساعدة للطبيب</span>
        </div>
      </div>

      {error && (
        <div className="inline-alert error" style={{ marginBottom: 18 }}>
          <AlertCircleIcon /> {error}
        </div>
      )}

      <div className="detail-layout">
        <div className="detail-main">
          <section className="content-section">
            <div className="section-heading-row compact">
              <div>
                <h2>المدخلات الطبية</h2>
                <p>الملفات المرفوعة لهذه الحالة (يمكنك إضافة أو تحديث أي ملف)</p>
              </div>
            </div>

            <div className="input-summary-grid">
              {UPLOAD_META.map((m) => {
                const uploaded = files.filter((f) => f.kind === m.kind);
                const latest = uploaded[uploaded.length - 1];
                return (
                  <label
                    key={m.kind}
                    className="input-summary"
                    style={{ cursor: busy ? "not-allowed" : "pointer" }}
                    onDragOver={(e) => e.preventDefault()}
                    onDrop={(e) => {
                      e.preventDefault();
                      handleUpload(m.kind, e.dataTransfer?.files?.[0]);
                    }}
                  >
                    <input
                      type="file"
                      accept={m.accept}
                      style={{ display: "none" }}
                      onChange={(e) => {
                        handleUpload(m.kind, e.target.files?.[0]);
                        e.target.value = "";
                      }}
                      disabled={busy}
                    />
                    <div className={`summary-file-icon ${latest ? "green" : "purple"}`}>
                      {m.icon}
                    </div>
                    <div>
                      <strong>{m.title}</strong>
                      <span>{latest ? latest.filename : "اضغط أو اسحب ملفًا للرفع"}</span>
                    </div>
                    <span className="upload-cta">
                      <UploadCloudIcon />
                    </span>
                  </label>
                );
              })}
            </div>
          </section>

          <section className="content-section">
            <div className="section-heading-row compact">
              <div>
                <h2>الأدلة والنتائج</h2>
                <p>راجع ما استخرجه MICA قبل اعتماد التقرير</p>
              </div>
              <div className="evidence-legend">
                <span className="source-tag source-ai">
                  <SparklesIcon /> مولّد بالذكاء الاصطناعي
                </span>
                <span className="source-tag source-deterministic">
                  <ShieldCheckIcon /> ناتج كود حتمي
                </span>
              </div>
            </div>

            <div className="evidence-stack">
              <article className="evidence-card">
                <div className="evidence-card-header">
                  <div className="evidence-title">
                    <div className="evidence-icon">
                      <AudioLinesIcon />
                    </div>
                    <div>
                      <h3>نص الاستشارة (ASR)</h3>
                      <div className="evidence-meta">
                        <span className="source-tag source-ai">تفريغ صوتي</span>
                        <span>
                          {transcript?.segments?.length
                            ? `${transcript.segments.length} مقطع`
                            : "لم يُنتج بعد"}
                        </span>
                      </div>
                    </div>
                  </div>
                </div>
                <div className="evidence-card-body">
                  {transcript?.segments?.length ? (
                    <div className="transcript">
                      {transcript.segments.map((seg) => (
                        <div key={seg.id} className="transcript-row">
                          <span className={`speaker-label ${seg.role === "patient" ? "patient" : ""}`}>
                            {seg.role === "doctor" ? "الطبيب" : "المريض"}{" "}
                            <small>seg:{seg.id}</small>
                          </span>
                          <p>{seg.text}</p>
                        </div>
                      ))}
                    </div>
                  ) : (
                    <span style={{ color: "var(--ink-faint)", fontSize: 12 }}>
                      اضغط "بدء المعالجة" لتوليد التفريغ الصوتي والمخرجات.
                    </span>
                  )}
                </div>
              </article>

              {labs?.tests?.length > 0 && (
                <article className="evidence-card evidence-deterministic">
                  <div className="evidence-card-header">
                    <div className="evidence-title">
                      <div className="evidence-icon">
                        <FlaskConicalIcon />
                      </div>
                      <div>
                        <h3>نتائج المختبر</h3>
                        <div className="evidence-meta">
                          <span className="source-tag source-deterministic">
                            {labs.tests.length} فحوصات
                          </span>
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="evidence-card-body">
                    <div className="lab-table">
                      <div className="lab-row lab-head">
                        <span>الفحص</span>
                        <span>النتيجة</span>
                        <span>المدى المرجعي</span>
                        <span>الحالة</span>
                      </div>
                      {labs.tests.map((t, idx) => (
                        <div key={idx} className="lab-row">
                          <span>
                            <strong>{t.name_std || t.name_raw}</strong>
                          </span>
                          <span dir="ltr" className={t.flag !== "normal" ? "lab-warning" : ""} style={{ textAlign: "right" }}>
                            {t.value ?? "-"} {formatUnit(t.unit)}
                          </span>
                          <span dir="ltr" style={{ textAlign: "right" }}>
                            {t.ref_low != null || t.ref_high != null
                              ? `${t.ref_low ?? ""} – ${t.ref_high ?? ""}`
                              : "غير متاح"}
                          </span>
                          <span className={`lab-state ${t.flag === "normal" ? "normal" : "warning"}`}>
                            {FLAG_AR[t.flag] || t.flag}
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                </article>
              )}

              {xray && (
                <article className="evidence-card">
                  <div className="evidence-card-header">
                    <div className="evidence-title">
                      <div className="evidence-icon">
                        <ImageIcon />
                      </div>
                      <div>
                        <h3>تحليل صورة الأشعة</h3>
                        <div className="evidence-meta">
                          <span className="source-tag source-ai">نتيجة مساعدة</span>
                          <span>{XRAY_LABEL_AR[xray.prediction?.label] || xray.prediction?.label}</span>
                        </div>
                      </div>
                    </div>
                  </div>
                  <div className="evidence-card-body">
                    <p style={{ margin: "0 0 6px", fontSize: 12.5 }}>
                      <strong>التصنيف المقترح:</strong>{" "}
                      {XRAY_LABEL_AR[xray.prediction?.label] || xray.prediction?.label}
                      {(() => {
                        // The label is a threshold decision on the pneumonia probability. Showing
                        // the label confidence made "normal" read as "24% pneumonia", which is the
                        // opposite of what the model says. Always show P(pneumonia) instead.
                        const pPneu = xray.probabilities?.pneumonia ?? xray.prediction?.probability;
                        if (pPneu == null) return null;
                        const thr = xray.prediction?.decision_threshold;
                        return (
                          <>
                            {" "}(احتمال الالتهاب الرئوي{" "}
                            {Math.round(pPneu * 100)}%
                            {thr != null ? ` — عتبة القرار ${Math.round(thr * 100)}%` : ""})
                          </>
                        );
                      })()}
                    </p>
                    {Array.isArray(xray.quality_warnings) && xray.quality_warnings.length > 0 && (
                      <div className="xray-warning-list">
                        {xray.quality_warnings.map((w, idx) => (
                          <div key={idx} className="xray-warning-item">
                            {XRAY_WARN_AR[w] || w}
                          </div>
                        ))}
                      </div>
                    )}
                    {xray.disclaimer && <div className="xray-disclaimer">{xray.disclaimer}</div>}
                    {gradcamUrl && (
                      <div className="xray-gradcam-wrap">
                        <img
                          className="xray-gradcam-img"
                          src={gradcamUrl}
                          alt="خريطة الحرارة (Grad-CAM)"
                        />
                        <div className="xray-gradcam-caption">خريطة الحرارة (Grad-CAM)</div>
                        <small
                          style={{
                            display: "block",
                            marginTop: 6,
                            fontSize: 11.5,
                            color: "var(--muted, #5d6b7a)",
                            lineHeight: 1.5,
                          }}
                        >
                          خريطة الحرارة تبيّن المناطق التي أثّرت على درجة الموديل، وليست دليلًا على موضع مرض، وتُقرأ كإشارة مراجعة فقط.
                        </small>
                      </div>
                    )}
                  </div>
                </article>
              )}
            </div>
          </section>

          <div className="report-teaser">
            <div className="report-teaser-icon">
              <FileTextIcon />
            </div>
            <div>
              <div className="eyebrow">التقرير النهائي</div>
              <h2>
                {report ? "التقرير جاهز للمراجعة والتصدير" : "سيظهر التقرير بعد اكتمال المعالجة"}
              </h2>
              <p>يمكنك تعديل المسودة، اعتمادها وتوقيعها، وتنزيلها كـ PDF أو Word عربي RTL.</p>
            </div>
            {report ? (
              <button className="primary-button" onClick={onOpenReport}>
                <FileTextIcon /> عرض التقرير
              </button>
            ) : (
              <button className="secondary-button" disabled>
                <LockKeyholeIcon /> بانتظار التقرير
              </button>
            )}
          </div>
        </div>

        <aside className="processing-panel">
          <div className="processing-header">
            <div>
              <div className="eyebrow">المعالجة الخلفية</div>
              <h2>تقدم الحالة</h2>
            </div>
            <span className="processing-percent">{pct}%</span>
          </div>

          <div className="overall-progress">
            <span style={{ width: `${pct}%` }} />
          </div>

          <div className="step-list">
            {STAGES.map((st, idx) => {
              const stState = stepStatus(st.key);
              const icon =
                stState === "done" ? (
                  <CheckIcon />
                ) : stState === "running" ? (
                  <Loader2Icon spin />
                ) : stState === "failed" ? (
                  <XCircleIcon />
                ) : (
                  <span>{idx + 1}</span>
                );
              return (
                <div key={st.key} className={`processing-step step-${stState}`}>
                  <div className="step-rail">
                    <div className="step-icon">{icon}</div>
                    {idx < STAGES.length - 1 && <div className="step-line" />}
                  </div>
                  <div className="step-copy">
                    <strong>{st.title}</strong>
                    <span>{st.desc}</span>
                    {task?.errors?.[st.key] && (
                      <small style={{ color: "var(--red)" }}>{task.errors[st.key]}</small>
                    )}
                  </div>
                </div>
              );
            })}
          </div>

          <div className="processing-help">
            <InfoIcon />
            <p>
              {report
                ? "اكتملت المعالجة. يمكنك مراجعة الأدلة وفتح التقرير الطبي."
                : "تتم المعالجة في الخلفية عبر Celery Worker وتُحدَّث الحالة تلقائيًا."}
            </p>
          </div>
        </aside>
      </div>
    </>
  );
}
