import { useEffect, useState } from "react";
import { Navigate, Outlet, Route, Routes, useLocation, useNavigate, useParams } from "react-router-dom";
import { deleteCase, getMe, getToken, listCases, setToken } from "./api";
import AdminView from "./components/AdminView";
import AdminRoute from "./components/AdminRoute";
import CaseDetailScreen from "./components/CaseDetailScreen";
import CasesScreen from "./components/CasesScreen";
import ForgotPasswordView from "./components/ForgotPasswordView";
import { ArrowLeftIcon, BrandMark, LayoutDashboardIcon, LogOutIcon, PlusIcon } from "./components/Icons";
import LoginView from "./components/LoginView";
import NewCaseScreen from "./components/NewCaseScreen";
import ProtectedRoute from "./components/ProtectedRoute";
import ReportScreen from "./components/ReportScreen";

export default function App() {
  const navigate = useNavigate();
  const [user, setUser] = useState(null);
  const [cases, setCases] = useState([]);
  const [loading, setLoading] = useState(true);

  async function refreshCases() {
    const rows = await listCases();
    setCases(rows);
    return rows;
  }

  async function loadSession() {
    if (!getToken()) {
      setUser(null);
      setCases([]);
      setLoading(false);
      return;
    }
    try {
      const me = await getMe();
      setUser(me);
      if (me.role === "doctor") await refreshCases();
      // بعد تسجيل الدخول وجّه كل دور إلى مساحة العمل الصحيحة.
      // لا نغيّر رابطاً عميقاً صالحاً (مثل /cases/123 أو /admin).
      if (location.pathname === "/login" || location.pathname === "/") {
        navigate(me.role === "admin" ? "/admin" : "/cases", { replace: true });
      }
    } catch {
      setToken("");
      setUser(null);
      setCases([]);
    } finally {
      setLoading(false);
    }
  }

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const googleToken = params.get("google_token");
    if (googleToken) {
      setToken(googleToken);
      window.history.replaceState({}, "", window.location.pathname);
    }
    loadSession();
  }, []);

  async function handleDeleteCase(caseId) {
    if (!window.confirm(`هل أنت متأكد من حذف الحالة #${caseId} وكل ملفاتها؟`)) return;
    await deleteCase(caseId);
    await refreshCases();
    navigate("/cases");
  }

  function handleLogout() {
    setToken("");
    setUser(null);
    setCases([]);
    navigate("/login", { replace: true });
  }

  // The backend usually sends Google results to /login directly, but if someone lands on "/"
  // keep the status flag instead of silently dropping it in the catch-all redirect.
  const googleFlag = (() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("google_pending")) return "?google_pending=1";
    if (params.get("google_error")) return "?google_error=1";
    return "";
  })();

  return (
    <Routes>
      <Route path="/login" element={<LoginView onSuccess={loadSession} onForgotPassword={() => navigate("/forgot-password")} />} />
      <Route path="/forgot-password" element={<ForgotPasswordView onBackToLogin={() => navigate("/login")} />} />

      <Route element={<ProtectedRoute user={user} loading={loading} />}>
        <Route element={<DashboardLayout user={user} cases={cases} onLogout={handleLogout} />}>
          <Route path="/" element={<RoleHome user={user} />} />
          <Route element={<DoctorRoute user={user} />}>
            <Route path="/cases" element={<CasesScreen cases={cases} doctorName={user?.name || ""} onOpenCase={(id) => navigate(`/cases/${id}`)} onNewCase={() => navigate("/cases/new")} onDeleteCase={handleDeleteCase} />} />
            <Route path="/cases/new" element={<NewCaseScreen onBack={() => navigate("/cases")} onCreated={async (caseId, taskId) => { await refreshCases(); navigate(`/cases/${caseId}`, { state: { initialTaskId: taskId } }); }} />} />
            <Route path="/cases/:caseId" element={<CaseDetailsRoute user={user} onDeleteCase={handleDeleteCase} />} />
            <Route path="/cases/:caseId/report" element={<ReportRoute user={user} />} />
          </Route>
          <Route element={<AdminRoute user={user} />}>
            <Route path="/admin" element={<AdminView currentUserId={user?.id} />} />
          </Route>
        </Route>
      </Route>

      <Route path="*" element={<Navigate to={user ? "/cases" : `/login${googleFlag}`} replace />} />
    </Routes>
  );
}

function RoleHome({ user }) {
  return <Navigate to={user?.role === "admin" ? "/admin" : "/cases"} replace />;
}

function DoctorRoute({ user }) {
  return user?.role === "doctor" ? <Outlet /> : <Navigate to="/admin" replace />;
}

function CaseDetailsRoute({ user, onDeleteCase }) {
  const { caseId } = useParams();
  const location = useLocation();
  const navigate = useNavigate();
  return <CaseDetailScreen caseId={caseId} initialTaskId={location.state?.initialTaskId || ""} doctorName={user?.name || ""} onBack={() => navigate("/cases")} onOpenReport={() => navigate(`/cases/${caseId}/report`)} onDeleteCase={() => onDeleteCase(caseId)} />;
}

function ReportRoute({ user }) {
  const { caseId } = useParams();
  const navigate = useNavigate();
  return <ReportScreen caseId={caseId} doctorName={user?.name || ""} onBack={() => navigate(`/cases/${caseId}`)} />;
}

function DashboardLayout({ user, cases, onLogout }) {
  const navigate = useNavigate();
  const location = useLocation();
  const initialLetter = (user?.name || "?").slice(0, 1).toUpperCase();
  const isCases = location.pathname === "/cases" || location.pathname.startsWith("/cases/");
  const isNew = location.pathname === "/cases/new";
  const isAdmin = location.pathname === "/admin";
  const breadcrumbLabel = isAdmin ? "إدارة النظام" : isNew ? "حالة جديدة" : isCases ? "الحالات الطبية" : "مساحة العمل";

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="sidebar-top"><BrandMark compact /></div>
        <div className="workspace-switcher"><div className="workspace-avatar">{initialLetter}</div><div><strong>عيادة الرعاية الأولية</strong><span>المساحة الطبية</span></div></div>
        {user?.role === "doctor" && <nav className="sidebar-nav" aria-label="التنقل الرئيسي"><div className="nav-label">مساحة العمل</div><button className={`nav-item ${isCases ? "active" : ""}`} onClick={() => navigate("/cases")}><LayoutDashboardIcon /><span>الحالات الطبية</span><span className="nav-count">{cases.length}</span></button><button className={`nav-item ${isNew ? "active" : ""}`} onClick={() => navigate("/cases/new")}><PlusIcon /><span>حالة جديدة</span></button></nav>}
        <div className="sidebar-bottom"><div className="sidebar-divider" /><div className="doctor-card"><div className="doctor-avatar">{initialLetter}</div><div className="doctor-info"><strong>{user?.role === "admin" ? user.name : `د. ${user?.name}`}</strong><span>{user?.role === "admin" ? "مدير النظام" : "طبيب"}</span></div></div><button className="logout-link" onClick={onLogout}><LogOutIcon /> تسجيل الخروج</button></div>
      </aside>
      <main className="main-content"><header className="topbar"><div className="breadcrumb"><span>MICA</span><ArrowLeftIcon /><strong>{breadcrumbLabel}</strong></div><div className="topbar-actions"><div className="sync-indicator"><span className="sync-dot" /> متصل بالخادم</div><div className="topbar-avatar">{initialLetter}</div></div></header><div className="page-content"><Outlet /></div></main>
    </div>
  );
}
