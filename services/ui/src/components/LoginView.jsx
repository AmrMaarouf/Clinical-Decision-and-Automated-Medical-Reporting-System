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

export default function LoginView({ onSuccess, onForgotPassword })  {
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);
  // Google sends the browser back here with ?google_pending / ?google_error, so a silent
  // bounce back to the login page always comes with an explanation.
  const [notice] = useState(() => {
    const params = new URLSearchParams(window.location.search);
    if (params.get("google_pending")) {
      return {
        type: "info",
        text: "تم إنشاء طلب حسابك. سيظل الحساب معطّلًا حتى يوافق عليه المدير، وبعدها يمكنك الدخول بجوجل.",
      };
    }
    if (params.get("google_error")) {
      return {
        type: "error",
        text: "تعذّر تسجيل الدخول بجوجل. استخدم البريد المسجّل لدى المدير، أو تواصل معه لإنشاء الحساب.",
      };
    }
    return null;
  });

  async function handleSubmit(e) {
    e.preventDefault();
    setError("");
    setLoading(true);
    try {
      await login(email, password);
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

          {notice && (
            <div className={`inline-alert ${notice.type}`} style={{ marginBottom: 14 }}>
              <AlertCircleIcon /> {notice.text}
            </div>
          )}

          {error && (
            <div className="inline-alert error" style={{ marginBottom: 14 }}>
              <AlertCircleIcon /> {error}
            </div>
          )}

          <form onSubmit={handleSubmit} className="login-form">
            <label htmlFor="login-email">
              البريد الإلكتروني
              <input
              id="login-email"
              type="email"
              autoComplete="email"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="doctor@example.com"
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
              <button
    type="button"
    className="secondary-button"
    style={{
      width: "100%",
      marginTop: 10,
      background: "#ffffff",
      color: "#3c4043",
      border: "1px solid #dadce0",
      display: "flex",
      alignItems: "center",
      justifyContent: "center",
      gap: 10,
      fontWeight: 600,
    }}
    onClick={() => {
      window.location.href = "/api/auth/google/login";
    }}
  >
    <svg width="18" height="18" viewBox="0 0 24 24" aria-hidden="true">
      <path
        fill="#4285F4"
        d="M21.35 12.27c0-.79-.07-1.55-.2-2.27H12v4.3h5.23a4.47 4.47 0 0 1-1.94 2.93v2.79h3.14c1.84-1.69 2.92-4.18 2.92-7.75Z"
      />
      <path
        fill="#34A853"
        d="M12 21.75c2.62 0 4.82-.87 6.43-2.36l-3.14-2.79c-.87.59-1.99.94-3.29.94-2.53 0-4.67-1.71-5.44-4.01H3.32v2.88A9.75 9.75 0 0 0 12 21.75Z"
      />
      <path
        fill="#FBBC05"
        d="M6.56 13.53A5.86 5.86 0 0 1 6.25 12c0-.53.09-1.04.31-1.53V7.59H3.32A9.75 9.75 0 0 0 2.25 12c0 1.57.38 3.06 1.07 4.41l3.24-2.88Z"
      />
      <path
        fill="#EA4335"
        d="M12 6.46c1.43 0 2.71.49 3.72 1.46l2.79-2.79C16.81 3.54 14.62 2.25 12 2.25a9.75 9.75 0 0 0-8.68 5.34l3.24 2.88C7.33 8.17 9.47 6.46 12 6.46Z"
      />
    </svg>

    المتابعة باستخدام Google
  </button>
          </form>
          <button type="button" className="secondary-button" style={{ width: "100%", marginTop: 10 }} onClick={onForgotPassword}>
          نسيت كلمة المرور؟
          </button>
        </div>
      </div>
    </div>
  );
}
