import { Navigate, Outlet, useLocation } from "react-router-dom";

export default function ProtectedRoute({ user, loading }) {
  const location = useLocation();

  if (loading) {
    return (
      <div style={{ minHeight: "100vh", display: "grid", placeItems: "center" }}>
        جاري التحقق من الجلسة...
      </div>
    );
  }

  if (!user) {
    // If Google sent us back with a status flag, keep it on /login so the page can explain
    // what happened instead of silently showing a blank login form.
    const params = new URLSearchParams(location.search);
    const flag = params.get("google_pending")
      ? "?google_pending=1"
      : params.get("google_error")
        ? "?google_error=1"
        : "";
    return <Navigate to={`/login${flag}`} replace state={{ from: location }} />;
  }

  return <Outlet />;
}