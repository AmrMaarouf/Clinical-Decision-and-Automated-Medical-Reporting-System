import { useEffect, useState } from "react";
import { createUser, deleteUser, listAudit, listUsers, setUserActive } from "../api";
import { AlertCircleIcon, CheckCircle2Icon, PlusIcon } from "./Icons";
export default function AdminView({ currentUserId }) {
  const [users, setUsers] = useState([]);
  const [audit, setAudit] = useState([]);
  const [name, setName] = useState("");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [role, setRole] = useState("doctor");
  const [msg, setMsg] = useState("");
  const [err, setErr] = useState("");

  async function refresh() {
    const [u, a] = await Promise.all([listUsers(), listAudit(50)]);
    setUsers(u);
    setAudit(a);
  }

  useEffect(() => {
    refresh().catch((e) => setErr(e.message));
  }, []);

  async function handleCreate(e) {
    e.preventDefault();
    setErr("");
    setMsg("");
    try {
    await createUser({
      name: name.trim(),
      email: email.trim(),
      password,
      role,
    });
      setName("");
      setEmail("");
      setPassword("");
      setMsg("تم إنشاء المستخدم بنجاح");
      await refresh();
    } catch (error) {
      setErr(error.message);
    }
  }

  async function handleToggle(u) {
    if (u.is_active && !window.confirm(`هل أنت متأكد من تعطيل حساب "${u.name}"؟`)) return;
    setErr("");
    setMsg("");
    try {
      await setUserActive(u.id, !u.is_active);
      setMsg(u.is_active ? `تم تعطيل حساب ${u.name}` : `تم إعادة تفعيل حساب ${u.name}`);
      await refresh();
    } catch (error) {
      setErr(error.message);
    }
  }

  async function handlePermanentDelete(u) {
    if (!window.confirm(`هل أنت متأكد من حذف حساب "${u.name}" نهائيًا من قاعدة البيانات؟`)) return;
    setErr("");
    setMsg("");
    try {
      await deleteUser(u.id, true);
      setMsg(`تم حذف حساب ${u.name} نهائيًا`);
      await refresh();
    } catch (error) {
      setErr(error.message);
    }
  }

  return (
    <div style={{ display: "grid", gap: 18 }}>
      <div className="form-card">
        <div className="card-title-row">
          <div>
            <h2>إنشاء مستخدم جديد</h2>
            <p>إضافة حساب طبيب أو مدير نظام بصلاحيات محكومة</p>
          </div>
        </div>
        {err && (
          <div className="inline-alert error">
            <AlertCircleIcon /> {err}
          </div>
        )}
        {msg && (
          <div className="inline-alert success">
            <CheckCircle2Icon /> {msg}
          </div>
        )}
      <form onSubmit={handleCreate} className="form-grid"style={{gridTemplateColumns: "1fr 1fr 1fr 140px auto", alignItems: "end",}}>
          <label>
            الاسم الكامل للطبيب
            <input
              placeholder="Ahmed Mohamed"
              value={name}
              onChange={(e) => setName(e.target.value)}
              required
            />
        </label>
          <label>
           البريد الإلكتروني
          <input
        type="email"
        placeholder="doctor@example.com"
        value={email}
        onChange={(e) => setEmail(e.target.value)}
        required
        />
        </label>
          <label>
            كلمة المرور
            <input
              type="password"
              placeholder="10 حروف فأكثر"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              required
            />
          </label>
          <label>
            الدور
            <select value={role} onChange={(e) => setRole(e.target.value)}>
              <option value="doctor">doctor</option>
              <option value="admin">admin</option>
            </select>
          </label>
          <button className="primary-button" type="submit">
            <PlusIcon /> إنشاء
          </button>
        </form>
      </div>

      <div className="cases-table-card">
        <div style={{ padding: "16px 18px", borderBottom: "1px solid var(--line)" }}>
          <h2 style={{ margin: 0, fontSize: 15 }}>المستخدمون ({users.length})</h2>
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>الاسم</th>
                <th>البريد الإلكتروني</th>
                <th>الدور</th>
                <th>الحالة</th>
                <th>تاريخ الإنشاء</th>
                <th>إجراء</th>
              </tr>
            </thead>
            <tbody>
              {users.map((u) => (
                <tr key={u.id}>
                  <td><strong>{u.name}</strong></td>
                  <td>{u.email || "-"}</td>
                  <td><span className="status-badge status-running">{u.role}</span></td>
                  <td>
                    <span className={`status-badge ${u.is_active ? "status-done" : "status-failed"}`}>
                      {u.is_active ? "نشط" : u.has_password === false ? "بانتظار الموافقة" : "معطّل"}
                    </span>
                  </td>
                  <td>{new Date(u.created_at).toLocaleString("ar-EG")}</td>
                  <td>
                    {u.id === currentUserId ? (
                      <span style={{ fontSize: 11, color: "var(--ink-faint)" }}>الحساب الحالي</span>
                    ) : (
                      <div style={{ display: "inline-flex", gap: 6 }}>
                        <button className="secondary-button small" onClick={() => handleToggle(u)}>
                          {u.is_active ? "تعطيل" : u.has_password === false ? "تفعيل الحساب" : "إعادة تفعيل"}
                        </button>
                        <button className="danger-button small" onClick={() => handlePermanentDelete(u)}>
                          حذف نهائي
                        </button>
                      </div>
                    )}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      <div className="cases-table-card">
        <div style={{ padding: "16px 18px", borderBottom: "1px solid var(--line)" }}>
          <h2 style={{ margin: 0, fontSize: 15 }}>آخر 50 عملية في سجل المراجعة (Audit Log)</h2>
        </div>
        <div className="table-scroll">
          <table>
            <thead>
              <tr>
                <th>الوقت</th>
                <th>المستخدم</th>
                <th>الإجراء</th>
                <th>الحالة</th>
                <th>تفاصيل</th>
              </tr>
            </thead>
            <tbody>
              {audit.map((r) => (
                <tr key={r.id}>
                  <td>{new Date(r.created_at).toLocaleString("ar-EG")}</td>
                  <td>{r.username || "-"}</td>
                  <td><span className="status-badge status-queued">{r.action}</span></td>
                  <td>{r.case_id || "-"}</td>
                  <td>{r.detail || "-"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
