import { useMemo, useState } from "react";
import {
  ArrowUpLeftIcon,
  CheckCircle2Icon,
  FileTextIcon,
  InfoIcon,
  LayoutDashboardIcon,
  PlusIcon,
  SearchIcon,
  TrashIcon,
} from "./Icons";

export default function CasesScreen({ cases, doctorName, onOpenCase, onNewCase, onDeleteCase }) {
  const [query, setQuery] = useState("");
  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    return q ? cases.filter((c) => c.case_id.toLowerCase().includes(q)) : cases;
  }, [cases, query]);

  return (
    <>
      <div className="page-header">
        <div>
          <div className="eyebrow">مساحة العمل الطبية</div>
          <h1>نظرة واضحة على كل حالة</h1>
          <p>تابع الحالات الطبية، راجع الأدلة، واعتمد التقارير من مكان واحد.</p>
        </div>
        <button className="primary-button" onClick={onNewCase}>
          <PlusIcon /> إنشاء حالة جديدة
        </button>
      </div>

      <div className="stat-grid">
        <div className="stat-card">
          <div className="stat-icon purple">
            <LayoutDashboardIcon />
          </div>
          <div>
            <span>إجمالي الحالات</span>
            <strong>{cases.length}</strong>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon green">
            <CheckCircle2Icon />
          </div>
          <div>
            <span>نتائج البحث</span>
            <strong>{filtered.length}</strong>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon blue">
            <FileTextIcon />
          </div>
          <div>
            <span>المسؤول</span>
            <strong style={{ fontSize: 16 }}>د. {doctorName}</strong>
          </div>
        </div>
        <div className="stat-card">
          <div className="stat-icon amber">
            <InfoIcon />
          </div>
          <div>
            <span>وضع النظام</span>
            <strong style={{ fontSize: 15 }}>مراجعة طبية</strong>
          </div>
        </div>
      </div>

      <div className="section-heading-row">
        <div>
          <h2>آخر الحالات</h2>
          <p>اضغط على أي حالة لرفع الملفات، متابعة المعالجة، ومراجعة التقرير</p>
        </div>
        <div className="section-tools">
          <div className="search-field">
            <SearchIcon />
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="ابحث برقم الحالة..."
            />
          </div>
        </div>
      </div>

      <div className="cases-table-card">
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>معرّف الحالة</th>
                <th>الطبيب</th>
                <th>تاريخ الإنشاء</th>
                <th>الإجراء</th>
              </tr>
            </thead>
            <tbody>
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={4}>
                    <div className="empty-state">
                      <div className="empty-icon">
                        <SearchIcon />
                      </div>
                      <strong>{query ? "لا توجد نتائج مطابقة" : "لا توجد حالات بعد"}</strong>
                      <p>
                        {query
                          ? "جرّب البحث بمعرّف حالة آخر."
                          : "ابدأ بإنشاء أول حالة طبية من الزر بالأعلى."}
                      </p>
                    </div>
                  </td>
                </tr>
              ) : (
                filtered.map((item) => (
                  <tr
                    key={item.case_id}
                    className="clickable-row"
                    onClick={() => onOpenCase(item.case_id)}
                  >
                    <td>
                      <span className="case-id-link">#{item.case_id}</span>
                    </td>
                    <td>د. {doctorName}</td>
                    <td>
                      <div className="date-cell">
                        <span>{new Date(item.created_at).toLocaleDateString("ar-EG")}</span>
                        <small>{new Date(item.created_at).toLocaleTimeString("ar-EG")}</small>
                      </div>
                    </td>
                    <td>
                      <div style={{ display: "inline-flex", gap: 6, alignItems: "center" }}>
                        <button
                          className="row-arrow"
                          aria-label={`فتح ${item.case_id}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            onOpenCase(item.case_id);
                          }}
                        >
                          <ArrowUpLeftIcon />
                        </button>
                        <button
                          className="row-arrow"
                          aria-label={`حذف ${item.case_id}`}
                          onClick={(e) => {
                            e.stopPropagation();
                            onDeleteCase(item.case_id);
                          }}
                          title="حذف الحالة"
                        >
                          <TrashIcon />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
        <div className="table-footer">
          <span>
            عرض {filtered.length} من {cases.length} حالات
          </span>
        </div>
      </div>

      <div className="trust-note">
        <InfoIcon />
        <span>النتائج المولّدة آليًا هي مسودات للمراجعة الطبية ولا تستبدل الحكم السريري.</span>
      </div>
    </>
  );
}
