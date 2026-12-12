const API_URL = (import.meta.env.VITE_API_URL || "http://localhost:8000").replace(/\/$/, "");
const TOKEN_KEY = "mica_token";

export function getToken() {
  return localStorage.getItem(TOKEN_KEY) || "";
}

export function setToken(token) {
  if (token) localStorage.setItem(TOKEN_KEY, token);
  else localStorage.removeItem(TOKEN_KEY);
}

async function request(path, options = {}) {
  const token = getToken();
  const headers = { ...(options.headers || {}) };
  if (token && !headers.Authorization) {
    headers.Authorization = `Bearer ${token}`;
  }
  const res = await fetch(`${API_URL}${path}`, { ...options, headers });
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (typeof body?.detail === "string") detail = body.detail;
      else if (Array.isArray(body?.detail)) detail = body.detail.map((e) => e.msg).join(" | ");
    } catch {
      // ignore non-JSON error body
    }
    const err = new Error(detail);
    err.status = res.status;
    throw err;
  }
  return res;
}

export async function login(email, password) {
  const form = new URLSearchParams({
    username: email.trim().toLowerCase(),
    password,
  });
  const res = await request("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/x-www-form-urlencoded" },
    body: form.toString(),
  });
  const data = await res.json();
  setToken(data.access_token);
  return data;
}

export async function getMe() {
  return (await request("/auth/me")).json();
}

export async function listCases() {
  return (await request("/cases")).json();
}

export async function createCase() {
  return (await request("/cases", { method: "POST" })).json();
}

export async function deleteCase(caseId) {
  return (await request(`/cases/${caseId}`, { method: "DELETE" })).json();
}

export async function listFiles(caseId) {
  return (await request(`/cases/${caseId}/files`)).json();
}

export async function uploadCaseFile(caseId, kind, file) {
  const form = new FormData();
  form.append("file", file);
  return (await request(`/cases/${caseId}/${kind}`, { method: "POST", body: form })).json();
}

export async function processCase(caseId) {
  return (await request(`/cases/${caseId}/process`, { method: "POST" })).json();
}

export async function getTask(taskId) {
  return (await request(`/tasks/${taskId}`)).json();
}

export async function getReport(caseId) {
  return (await request(`/cases/${caseId}/report`)).json();
}

export async function getArtifact(caseId, stage) {
  return (await request(`/cases/${caseId}/artifacts/${stage}`)).json();
}

export async function getXrayGradcamUrl(caseId) {
  try {
    const res = await request(`/cases/${caseId}/xray/gradcam`);
    const blob = await res.blob();
    return URL.createObjectURL(blob);
  } catch (err) {
    if (err?.status === 404) return null;
    throw err;
  }
}

export async function patchReport(caseId, sections) {
  return (
    await request(`/cases/${caseId}/report`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ sections }),
    })
  ).json();
}

export async function approveReport(caseId, status = null) {
  const init = { method: "POST" };
  if (status) {
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify({ status });
  }
  return (await request(`/cases/${caseId}/report/approve`, init)).json();
}

export async function downloadExport(caseId, fmt) {
  const res = await request(`/cases/${caseId}/export?fmt=${encodeURIComponent(fmt)}`);
  const blob = await res.blob();
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = `report_${caseId}.${fmt}`;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

export async function listUsers() {
  return (await request("/users")).json();
}

export async function createUser(payload) {
  return (
    await request("/users", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    })
  ).json();
}

export async function deleteUser(userId, permanent = false) {
  const qs = permanent ? "?permanent=true" : "";
  return (await request(`/users/${userId}${qs}`, { method: "DELETE" })).json();
}

export async function setUserActive(userId, isActive) {
  return (
    await request(`/users/${userId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ is_active: isActive }),
    })
  ).json();
}

export async function listAudit(limit = 100) {
  return (await request(`/audit?limit=${limit}`)).json();
}

export async function requestPasswordOtp(email) {
  return (
    await request("/auth/request-password-otp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email }),
    })
  ).json();
}

export async function resetPasswordWithOtp(email, otp, password) {
  return (
    await request("/auth/reset-password-with-otp", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ email, otp, password }),
    })
  ).json();
}
