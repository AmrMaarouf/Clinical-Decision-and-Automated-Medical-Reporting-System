import { Navigate, Outlet } from "react-router-dom";

export default function AdminRoute({ user }) {
  if (user?.role !== "admin") {
    return <Navigate to="/cases" replace />;
  }

  return <Outlet />;
}