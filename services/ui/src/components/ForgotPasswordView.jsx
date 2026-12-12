import { useState } from "react";
import {
  requestPasswordOtp,
  resetPasswordWithOtp,
} from "../api";
import {
  AlertCircleIcon,
  ArrowLeftIcon,
  BrandMark,
  CheckCircle2Icon,
  Loader2Icon,
  LockKeyholeIcon,
  StethoscopeIcon,
} from "./Icons";

export default function ForgotPasswordView({ onBackToLogin }) {
  const [step, setStep] = useState("email");
  const [email, setEmail] = useState("");
  const [otp, setOtp] = useState("");
  const [password, setPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [message, setMessage] = useState("");
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(false);

  async function sendOtp(e) {
    e.preventDefault();
    setError("");
    setMessage("");
    setLoading(true);

    try {
      await requestPasswordOtp(email.trim());
      setMessage("إذا كان البريد مسجلًا، فقد أرسلنا رمزًا مكوّنًا من 6 أرقام.");
      setStep("otp");
    } catch (err) {
      setError(err.message || "تعذر إرسال الرمز.");
    } finally {
      setLoading(false);
    }
  }

  async function resetPassword(e) {
    e.preventDefault();
    setError("");
    setMessage("");

    if (password !== confirmPassword) {
      setError("كلمتا المرور غير متطابقتين.");
      return;
    }

    setLoading(true);

    try {
      await resetPasswordWithOtp(email.trim(), otp.trim(), password);
      setMessage("تم تغيير كلمة المرور بنجاح. يمكنك تسجيل الدخول الآن.");
      setStep("done");
    } catch (err) {
      setError(err.message || "الرمز غير صحيح أو انتهت صلاحيته.");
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
            <span /> استعادة آمنة للحساب
          </div>
          <h1>
            استعد
            <br />
            <em>حسابك الطبي.</em>
          </h1>
          <p>
            سنرسل رمز تحقق مؤقتًا إلى بريدك الإلكتروني لتعيين كلمة مرور جديدة.
          </p>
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
              <h2>إعادة تعيين كلمة المرور</h2>
              <p>
                {step === "email"
                  ? "اكتب بريدك الإلكتروني لإرسال رمز التحقق."
                  : "أدخل الرمز الذي وصلك عبر البريد."}
              </p>
            </div>
          </div>

          {error && (
            <div className="inline-alert error">
              <AlertCircleIcon /> {error}
            </div>
          )}

          {message && (
            <div className="inline-alert success">
              <CheckCircle2Icon /> {message}
            </div>
          )}

          {step === "email" && (
            <form onSubmit={sendOtp} className="login-form">
              <label>
                البريد الإلكتروني
                <input
                  type="email"
                  autoComplete="email"
                  placeholder="doctor@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  required
                />
              </label>

              <button className="primary-button login-submit" disabled={loading}>
                {loading ? <><Loader2Icon spin /> جارٍ الإرسال…</> : "إرسال رمز التحقق"}
              </button>
            </form>
          )}

          {step === "otp" && (
            <form onSubmit={resetPassword} className="login-form">
              <label>
                رمز التحقق
                <input
                  inputMode="numeric"
                  maxLength="6"
                  placeholder="123456"
                  value={otp}
                  onChange={(e) => setOtp(e.target.value.replace(/\D/g, ""))}
                  required
                />
              </label>

              <label>
                كلمة المرور الجديدة
                <div className="input-with-icon">
                  <input
                    type="password"
                    minLength="10"
                    value={password}
                    onChange={(e) => setPassword(e.target.value)}
                    required
                  />
                  <LockKeyholeIcon />
                </div>
              </label>

              <label>
                تأكيد كلمة المرور
                <div className="input-with-icon">
                  <input
                    type="password"
                    minLength="10"
                    value={confirmPassword}
                    onChange={(e) => setConfirmPassword(e.target.value)}
                    required
                  />
                  <LockKeyholeIcon />
                </div>
              </label>

              <button className="primary-button login-submit" disabled={loading}>
                {loading ? <><Loader2Icon spin /> جارٍ الحفظ…</> : "تغيير كلمة المرور"}
              </button>
            </form>
          )}

          <button
            type="button"
            className="secondary-button"
            style={{ marginTop: 16, width: "100%" }}
            onClick={onBackToLogin}
          >
            <ArrowLeftIcon /> العودة لتسجيل الدخول
          </button>
        </div>
      </div>
    </div>
  );
}