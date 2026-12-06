import { useEffect, useState } from "react";
import { approveReport, downloadExport, getArtifact, getReport, patchReport } from "../api";
import {
  AlertCircleIcon,
  ArrowLeftIcon,
  AudioLinesIcon,
  BrandMark,
  CheckCircle2Icon,
  DownloadIcon,
  EditIcon,
  InfoIcon,
  ShieldCheckIcon,
  SparklesIcon,
} from "./Icons";

const HEADINGS = [
  ["chief_complaint", "الشكوى الرئيسية"],
  ["hpi", "تاريخ الحالة الحالية"],
  ["past_history", "التاريخ المرضي والأدوية والحساسية"],
  ["examination", "الفحص السريري"],
  ["investigations", "الفحوصات (التحاليل والأشعة)"],
  ["assessment", "التقييم المقترح"],
  ["plan", "الخطة"],
];

const HEADING_MAP = Object.fromEntries(HEADINGS);

const CLAIM_REASON_AR = {
  unknown_number: "رقم غير موجود في المدخلات",
  ungrounded_medication: "دواء غير مذكور في الجلسة",
  definitive_diagnosis: "عبارة تشخيص قاطع",
  missing_sources: "قسم بدون مصدر",
  missing_review_prefix: "التقييم بدون عبارة مقترح للمراجعة",
};

const STATUS_AR = {
  draft: "مسودة",
  reviewed: "تمت المراجعة",
  signed: "موقّع",
};

const NOT_MENTIONED = "غير مذكور في الجلسة";
const UNIT_RE = /(\d+(?:\.\d+)?\s*(?:(?:x\s*)?10\^\d+(?:\/[A-Za-z]+)?|[A-Za-z]+(?:\/[A-Za-z]+)+))/gi;

function renderFormattedText(text) {
  const parts = text.split(UNIT_RE);
  return parts.map((part, idx) => {
    if (idx % 2 === 0) return part;
    const subParts = part.split(/((?:x\s*)?10\^\d+)/gi);
    return (
      <span key={idx} dir="ltr" className="ltr-unit">
        {subParts.map((sp, j) => {
          const m = sp.match(/^(?:x\s*)?10\^(\d+)$/i);
          if (m) {
            return (
              <span key={j}>
                {"×10"}
                <sup>{m[1]}</sup>
              </span>
            );
          }
          return sp.replace(/\/uL\b/g, "/µL");
        })}
      </span>
    );
  });
}

export default function ReportScreen({ caseId, doctorName, onBack }) {
  const [report, setReport] = useState(null);
  const [transcript, setTranscript] = useState(null);
  const [editing, setEditing] = useState(null);
  const [selectedSeg, setSelectedSeg] = useState(null);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  useEffect(() => {
    setError("");
    Promise.all([
      getReport(caseId).then(setReport),
      getArtifact(caseId, "asr")
        .then(setTranscript)
        .catch(() => setTranscript(null)),
    ]).catch((e) => setError(e.message));
  }, [caseId]);

  async function handleSave(e) {
    e.preventDefault();
    if (!editing) return;
    setError("");
    setBusy(true);
    try {
      const sources = editing.sourcesText
        .split(",")
        .map((s) => s.trim())
        .filter(Boolean);
      const updated = await patchReport(caseId, {
        [editing.key]: { text: editing.text, sources },
      });
      setReport(updated);
      setEditing(null);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleApprove() {
    setError("");
    setBusy(true);
    try {
      setReport(await approveReport(caseId));
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  async function handleExport(fmt) {
    setError("");
    setBusy(true);
    try {
      await downloadExport(caseId, fmt);
    } catch (err) {
      setError(err.message);
    } finally {
      setBusy(false);
    }
  }

  const segMap = new Map((transcript?.segments || []).map((s) => [s.id, s]));
  const claims = Array.isArray(report?.unsupported_claims) ? report.unsupported_claims : [];
  const claimCounts = claims.reduce((acc, c) => {
    acc.set(c.section, (acc.get(c.section) || 0) + 1);
    return acc;
  }, new Map());

  return (
    <>
      <div className="detail-topline">
        <button className="back-link" onClick={onBack}>
          <ArrowLeftIcon rotate180 /> العودة إلى تفاصيل الحالة
        </button>
        <div className="detail-actions">
          <button className="secondary-button small" onClick={() => handleExport("docx")} disabled={busy || !report}>
            <DownloadIcon /> تنزيل Word
          </button>
          <button className="secondary-button small" onClick={() => handleExport("pdf")} disabled={busy || !report}>
            <DownloadIcon /> تنزيل PDF
          </button>
          {report && report.status !== "signed" && (
            <button className="primary-button small" onClick={handleApprove} disabled={busy}>
              <CheckCircle2Icon />
              {report.status === "draft" ? "اعتماد المراجعة" : "توقيع نهائي"}
            </button>
          )}
        </div>
      </div>

      {error && (
        <div className="inline-alert error" style={{ marginBottom: 16 }}>
          <AlertCircleIcon /> {error}
        </div>
      )}

      {!report ? (
        <div className="form-card">جاري تحميل التقرير...</div>
      ) : (
        <>
          <div className="report-header">
            <div>
              <div className="eyebrow">#{caseId} • تقرير طبي قابل للمراجعة</div>
              <h1>التقرير الطبي</h1>
              <p>حالة التقرير الحالية: {STATUS_AR[report.status] || report.status}</p>
            </div>
            <div className={`report-ready ${report.status === "draft" ? "draft-tone" : ""}`}>
              <CheckCircle2Icon />
              <div>
                <strong>{STATUS_AR[report.status] || report.status}</strong>
                <span>
                  {report.status === "signed"
                    ? "تم التوقيع النهائي وإغلاق التعديل"
                    : "مسودة للمراجعة الطبية قبل التوقيع"}
                </span>
              </div>
            </div>
          </div>

          <div className="report-layout">
            <article className="report-paper">
              <div className="report-paper-top">
                <div className="report-paper-brand">
                  <BrandMark compact />
                  <span>سجل سريري داخلي</span>
                </div>
                <div className="report-date">
                  حالة #{caseId}
                  <br />
                  <span>د. {doctorName}</span>
                </div>
              </div>

              <div className="report-paper-title">
                <span className="eyebrow">التقرير السريري</span>
                <h2>ملخص الحالة الطبية</h2>
                <p>مبني على التفريغ الصوتي، نتائج التحاليل، والأشعة المرفقة</p>
              </div>

              {claims.length > 0 && (
                <div className="claims-warning-card" role="alert">
                  <div className="claims-warning-head">
                    <AlertCircleIcon />
                    <strong>تنبيهات الفحص الآلي: عبارات غير مدعومة بالمدخلات</strong>
                  </div>
                  <ul className="claims-warning-list">
                    {claims.map((claim, idx) => {
                      const claimText = String(
                        claim.text ?? claim.quote ?? claim.claim ?? claim.excerpt ?? ""
                      ).trim();
                      return (
                        <li key={idx} className="claims-warning-item">
                          <div className="claims-warning-meta">
                            <span className="source-tag source-review">
                              {HEADING_MAP[claim.section] || claim.section}
                            </span>
                            <span className="claims-warning-reason">
                              {CLAIM_REASON_AR[claim.reason] || claim.reason}
                            </span>
                          </div>
                          {claimText && <div className="claims-warning-text">{claimText}</div>}
                        </li>
                      );
                    })}
                  </ul>
                </div>
              )}

              {HEADINGS.map(([key, title]) => {
                const sec = report.sections[key];
                const isEditing = editing?.key === key;
                const isAi = sec.generated_by === "llm";
                const claimCount = claimCounts.get(key) || 0;
                return (
                  <div
                    key={key}
                    className={`report-section ${isAi ? "ai-section" : "deterministic-section"}`}
                  >
                    <div className="report-section-heading">
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <h3>{title}</h3>
                        {sec.requires_review && (
                          <span
                            className={`source-tag ${
                              report.status === "draft" ? "source-review" : "source-deterministic"
                            }`}
                          >
                            {report.status === "draft" ? "يحتاج مراجعة" : "تمت المراجعة"}
                          </span>
                        )}
                        {claimCount > 0 && (
                          <span className="source-tag section-claim-badge">
                            تنبيه فحص آلي{claimCount > 1 ? ` (${claimCount})` : ""}
                          </span>
                        )}
                      </div>
                      <div style={{ display: "flex", alignItems: "center", gap: 8 }}>
                        <span className={`source-tag ${isAi ? "source-ai" : "source-deterministic"}`}>
                          {isAi ? <SparklesIcon /> : <ShieldCheckIcon />}
                          {isAi ? "مولّد بالذكاء الاصطناعي" : "ناتج كود حتمي"}
                        </span>
                        {report.status !== "signed" && !isEditing && (
                          <button
                            className="secondary-button small"
                            style={{ minHeight: 26, padding: "0 9px", fontSize: 10.5 }}
                            onClick={() =>
                              setEditing({
                                key,
                                text: sec.text,
                                sourcesText: sec.sources.join(", "),
                              })
                            }
                          >
                            <EditIcon /> تعديل
                          </button>
                        )}
                      </div>
                    </div>

                    {isEditing ? (
                      <form onSubmit={handleSave} style={{ display: "grid", gap: 10 }}>
                        <textarea
                          rows={3}
                          value={editing.text}
                          onChange={(e) => setEditing({ ...editing, text: e.target.value })}
                          style={{
                            width: "100%",
                            padding: 10,
                            borderRadius: 8,
                            border: "1px solid var(--line-strong)",
                            background: "#fff",
                          }}
                          required
                        />
                        <input
                          value={editing.sourcesText}
                          onChange={(e) => setEditing({ ...editing, sourcesText: e.target.value })}
                          placeholder="المصادر مفصولة بفاصلة، مثل: seg:1, labs"
                          style={{
                            width: "100%",
                            padding: "8px 10px",
                            borderRadius: 8,
                            border: "1px solid var(--line-strong)",
                            background: "#fff",
                          }}
                        />
                        <div style={{ display: "flex", gap: 8 }}>
                          <button className="primary-button small" type="submit" disabled={busy}>
                            حفظ
                          </button>
                          <button
                            className="secondary-button small"
                            type="button"
                            onClick={() => setEditing(null)}
                          >
                            إلغاء
                          </button>
                        </div>
                      </form>
                    ) : (
                      <>
                        <p className={`section-text ${sec.text === NOT_MENTIONED ? "muted" : ""}`}>
                          {renderFormattedText(sec.text)}
                        </p>
                        {sec.sources.length > 0 && (
                          <div className="report-sources">
                            {sec.sources.map((src) => {
                              const isSeg = src.startsWith("seg:");
                              const segId = isSeg ? Number(src.split(":")[1]) : null;
                              return (
                                <button
                                  type="button"
                                  key={src}
                                  className={`source-chip ${isSeg ? "clickable" : ""}`}
                                  onClick={() => isSeg && setSelectedSeg(segMap.get(segId) || { id: segId, text: "غير متاح" })}
                                >
                                  {src}
                                </button>
                              );
                            })}
                          </div>
                        )}
                      </>
                    )}
                  </div>
                );
              })}

              <div className="report-signature">
                <div className="signature-line" />
                <span>
                  {report.status === "signed"
                    ? "تقرير موقّع ومعتمد طبيًا"
                    : "مسودة آلية — تعتمد بعد المراجعة الطبية"}
                </span>
                <strong style={{ marginRight: "auto", color: "var(--ink)" }}>د. {doctorName}</strong>
              </div>
            </article>

            <aside className="report-aside">
              <div className="legend-card">
                <div className="card-title-row">
                  <div>
                    <h2>شفافية المصدر</h2>
                    <p>اعرف كيف بُني كل جزء</p>
                  </div>
                  <InfoIcon />
                </div>
                <div className="legend-row">
                  <span className="legend-swatch ai" />
                  <div>
                    <strong>مولّد بالذكاء الاصطناعي</strong>
                    <p>صياغة وفهم سياق الأدلة الطبية.</p>
                  </div>
                </div>
                <div className="legend-row">
                  <span className="legend-swatch deterministic" />
                  <div>
                    <strong>ناتج كود حتمي</strong>
                    <p>قيم ومصادر مستخرجة دون تأليف نص.</p>
                  </div>
                </div>
                <div className="legend-note">
                  <ShieldCheckIcon /> يظل التقرير مسودة حتى يعتمدها الطبيب.
                </div>
              </div>

              {selectedSeg && (
                <div className="report-summary-card">
                  <div className="eyebrow">الدليل الصوتي (seg:{selectedSeg.id})</div>
                  <div style={{ display: "flex", alignItems: "center", gap: 6, color: "var(--mica)", fontSize: 11.5, fontWeight: 700 }}>
                    <AudioLinesIcon />
                    <span>{selectedSeg.role === "doctor" ? "الطبيب" : "المريض"}</span>
                  </div>
                  <p style={{ margin: 0, fontSize: 12.5, lineHeight: 1.8, color: "var(--ink-soft)" }}>
                    "{selectedSeg.text}"
                  </p>
                </div>
              )}

              {report.status !== "signed" && (
                <button className="primary-button full-width" onClick={handleApprove} disabled={busy}>
                  <CheckCircle2Icon />
                  {report.status === "draft" ? "اعتماد المراجعة" : "توقيع نهائي"}
                </button>
              )}
            </aside>
          </div>
        </>
      )}
    </>
  );
}
