import { useEffect, useState } from "react";
import { deleteCase, getMe, getToken, listCases, setToken } from "./api";
import AdminView from "./components/AdminView";
import CaseDetailScreen from "./components/CaseDetailScreen";
import CasesScreen from "./components/CasesScreen";
import {
  ArrowLeftIcon,
  BrandMark,
  LayoutDashboardIcon,
  LogOutIcon,
  PlusIcon,
} from "./components/Icons";
import LoginView from "./components/LoginView";
import NewCaseScreen from "./components/NewCaseScreen";
import ReportScreen from "./components/ReportScreen";

export default function App() {
  const [user, setUser] = useState(null);
  const [cases, setCases] = useState([]);
  const [screen, setScreen] = useState("cases"); // cases | new | detail | report
  const [selectedId, setSelectedId] = useState("");
  const [initialTaskId, setInitialTaskId] = useState("");
  const [loading, setLoading] = useState(true);

  async function refreshCases() {
    const rows = await listCases();
    setCases(rows);
    return rows;
  }

  async function loadSession() {
    if (!getToken()) {
      setUser(null);
      setLoading(false);
      return;
    }
    try {
      const me = await getMe();
      setUser(me);
      if (me.role === "doctor") {
        await refreshCases();
        setScreen("cases");
      }
    } catch {
      setToken("");
      setUser(null);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    loadSession();
  }, []);

  async function handleDeleteCase(caseId) {
    if (!window.confirm(`هل أنت متأكد من حذف الحالة #${caseId} وكل ملفاتها؟`)) return;
    await deleteCase(caseId);
    const rows = await refreshCases();
    if (selectedId === caseId) {
      setSelectedId(rows[0]?.case_id || "");
      setScreen("cases");
    }
  }

  function handleLogout() {
    setToken("");
    setUser(null);
    setCases([]);
    setSelectedId("");
    setScreen("cases");
  }

  if (loading) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center" }}>
        جاري التحميل...
      </div>
    );
  }

  if (!user) {
    return <LoginView onSuccess={loadSession} />;
  }

  const initialLetter = user.username.slice(0, 1).toUpperCase();
  const breadcrumbLabel =
    user.role === "admin"
      ? "إدارة النظام"
      : screen === "cases"
      ? "الحالات الطبية"
      : screen === "new"
      ? "حالة جديدة"
      : screen === "report"
      ? "التقرير الطبي"
      : `تفاصيل الحالة #${selectedId}`;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-top">
          <BrandMark compact />
        </div>

        <div className="workspace-switcher">
          <div className="workspace-avatar">{initialLetter}</div>
          <div>
            <strong>عيادة الرعاية الأولية</strong>
            <span>المساحة الطبية</span>
          </div>
        </div>

        {user.role === "doctor" && (
          <nav className="sidebar-nav" aria-label="التنقل الرئيسي">
            <div className="nav-label">مساحة العمل</div>
            <button
              className={`nav-item ${screen === "cases" || screen === "detail" || screen === "report" ? "active" : ""}`}
              onClick={() => setScreen("cases")}
            >
              <LayoutDashboardIcon />
              <span>الحالات الطبية</span>
              <span className="nav-count">{cases.length}</span>
            </button>
            <button
              className={`nav-item ${screen === "new" ? "active" : ""}`}
              onClick={() => setScreen("new")}
            >
              <PlusIcon />
              <span>حالة جديدة</span>
            </button>
          </nav>
        )}

        <div className="sidebar-bottom">
          <div className="sidebar-divider" />
          <div className="doctor-card">
            <div className="doctor-avatar">{initialLetter}</div>
            <div className="doctor-info">
              <strong>{user.role === "admin" ? user.username : `د. ${user.username}`}</strong>
              <span>{user.role === "admin" ? "مدير النظام" : "طبيب"}</span>
            </div>
          </div>
          <button className="logout-link" onClick={handleLogout}>
            <LogOutIcon /> تسجيل الخروج
          </button>
        </div>
      </aside>

      <main className="main-content">
        <header className="topbar">
          <div className="breadcrumb">
            <span>MICA</span>
            <ArrowLeftIcon />
            <strong>{breadcrumbLabel}</strong>
          </div>
          <div className="topbar-actions">
            <div className="sync-indicator">
              <span className="sync-dot" /> متصل بالخادم
            </div>
            <div className="topbar-avatar">{initialLetter}</div>
          </div>
        </header>

        <div className="page-content">
          {user.role === "admin" ? (
            <AdminView currentUserId={user.id} />
          ) : screen === "cases" ? (
            <CasesScreen
              cases={cases}
              doctorName={user.username}
              onOpenCase={(id) => {
                setSelectedId(id);
                setInitialTaskId("");
                setScreen("detail");
              }}
              onNewCase={() => setScreen("new")}
              onDeleteCase={handleDeleteCase}
            />
          ) : screen === "new" ? (
            <NewCaseScreen
              onBack={() => setScreen("cases")}
              onCreated={async (caseId, taskId) => {
                await refreshCases();
                setSelectedId(caseId);
                setInitialTaskId(taskId);
                setScreen("detail");
              }}
            />
          ) : screen === "detail" && selectedId ? (
            <CaseDetailScreen
              caseId={selectedId}
              initialTaskId={initialTaskId}
              doctorName={user.username}
              onBack={() => setScreen("cases")}
              onOpenReport={() => setScreen("report")}
              onDeleteCase={() => handleDeleteCase(selectedId)}
            />
          ) : screen === "report" && selectedId ? (
            <ReportScreen
              caseId={selectedId}
              doctorName={user.username}
              onBack={() => setScreen("detail")}
            />
          ) : (
            <div className="form-card">اختر حالة من القائمة.</div>
          )}
        </div>
      </main>
    </div>
  );
}
