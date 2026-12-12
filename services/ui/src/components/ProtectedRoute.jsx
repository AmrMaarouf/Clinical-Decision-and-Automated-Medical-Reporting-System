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
    return <Navigate to="/login" replace state={{ from: location }} />;
  }

  return <Outlet />;
}