import { useState } from "react";
import { login } from "../api";
import {
  AlertCircleIcon,
  ArrowLeftIcon,
  BrandMark,
  Loader2Icon,
  LockKeyholeIcon,
  ShieldCheckIcon,
  StethoscopeIcon,
} from "./Icons";

export default function LoginView({ onSuccess }) {
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await login(username.trim(), password);
      await onSuccess();
    } catch (err) {
      setError(err.message || "يرجى التحقق من اسم المستخدم وكلمة المرور.");
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="login-screen" dir="rtl">
      <div className="login-brand-column">
        <BrandMark />
        <div className="login-pitch">
          <div className="tiny-kicker">
            <span /> مساحة سريرية موثوقة
          </div>
          <h1>
            من البيانات
            <br />
            <em>إلى القرار الطبي.</em>
          </h1>
          <p>
            يجمع MICA صوت الاستشارة ونتائج المختبر وصورة الأشعة في تقرير واضح، مع إبقاء كل دليل أمامك.
          </p>
        </div>
        <div className="login-proof">
          <ShieldCheckIcon />
          <span>بياناتك الطبية محمية ومراجعة بالكامل بسجل تدقيق</span>
        </div>
      </div>

      <div className="login-form-column">
        <div className="login-card">
          <div className="login-card-heading">
            <div className="login-icon">
              <StethoscopeIcon />
            </div>
            <div>
              <div className="eyebrow">بوابة الكوادر الطبية</div>
              <h2>تسجيل الدخول</h2>
              <p>ادخل إلى مساحة العمل السريرية الخاصة بك</p>
            </div>
          </div>

          {error && (
            <div className="inline-alert error" style={{ marginBottom: 14 }}>
              <AlertCircleIcon /> {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="login-form">
            <label htmlFor="login-username">
              اسم المستخدم
              <input
                id="login-username"
                autoComplete="username"
                value={username}
                onChange={(e) => setUsername(e.target.value)}
                placeholder="doctor"
                required
              />
            </label>

            <label htmlFor="login-password">
              كلمة المرور
              <div className="input-with-icon">
                <input
                  id="login-password"
                  autoComplete="current-password"
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  required
                />
                <LockKeyholeIcon />
              </div>
            </label>

            <button className="primary-button login-submit" type="submit" disabled={loading}>
              {loading ? (
                <>
                  <Loader2Icon spin /> جارٍ التحقق…
                </>
              ) : (
                <>
                  تسجيل الدخول <ArrowLeftIcon />
                </>
              )}
            </button>
          </form>
        </div>
      </div>
    </div>
  );
}
