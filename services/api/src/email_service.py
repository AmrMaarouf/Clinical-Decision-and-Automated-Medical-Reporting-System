import os
import smtplib
import ssl
from email.message import EmailMessage
from html import escape

# ───────────── ألوان وهوية الموقع (مأخوذة من صفحة إعادة التعيين) ─────────────
BRAND_NAME = "MICA"
BRAND_TAGLINE = "التقارير الطبية الآلية"
BLUE_TOP = "#1B45D6"          # أول التدرج الأزرق (الهيدر)
BLUE_MID = "#2F5BE0"
BLUE_BOTTOM = "#6F92E8"       # آخر التدرج (أفتح)
BLUE_FALLBACK = "#2447D9"     # لون بديل للبرامج اللي مش بتدعم التدرج
ACCENT = "#4A6FDC"            # أزرق الأزرار والرمز
ACCENT_DARK = "#2F4FC2"       # أزرق أغمق للعناوين الصغيرة
ACCENT_SOFT_BG = "#E8EEFC"    # خلفية صندوق الرمز وأيقونة السماعة
PAGE_BG = "#F3F1E4"           # الخلفية الكريمية
CARD_BG = "#FBFAF5"
TEXT_COLOR = "#14213D"        # كحلي للنص الأساسي
MUTED_COLOR = "#6B7280"
BORDER_COLOR = "#E3E0D0"
HEAD_LIGHT = "#F1EEDC"        # كلمة "استعد"
HEAD_ACCENT = "#D6E3FF"       # كلمة "حسابك الطبي."
FONT_STACK = "'Cairo','Tajawal','Segoe UI',Tahoma,Arial,sans-serif"
LOGO_URL = os.getenv("EMAIL_LOGO_URL", "")  # اختياري: رابط صورة الشعار https
OTP_VALID_MINUTES = 10
# ─────────────────────────────────────────────────────────────────────────────


def _build_html(otp: str) -> str:
    safe_otp = escape(otp)

    if LOGO_URL:
        mark_html = (
            f'<img src="{escape(LOGO_URL)}" alt="{BRAND_NAME}" width="40" height="40" '
            f'style="display:block;border:0;width:40px;height:40px;border-radius:12px;">'
        )
    else:
        mark_html = (
            '<div style="width:40px;height:40px;line-height:40px;text-align:center;'
            'background-color:#4C6FE0;border-radius:12px;color:#FFFFFF;'
            'font-size:22px;font-weight:800;letter-spacing:-2px;">//</div>'
        )

    return f"""<!DOCTYPE html>
<html lang="ar" dir="rtl">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <meta name="color-scheme" content="light">
  <title>إعادة تعيين كلمة المرور</title>
</head>
<body style="margin:0;padding:0;background-color:{PAGE_BG};font-family:{FONT_STACK};">
  <div style="display:none;max-height:0;overflow:hidden;opacity:0;color:transparent;">
    رمز التحقق: {safe_otp} – صالح لمدة {OTP_VALID_MINUTES} دقائق.
  </div>

  <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0"
         style="background-color:{PAGE_BG};padding:24px 12px;">
    <tr>
      <td align="center">
        <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0"
               style="max-width:580px;">

          <!-- الهيدر الأزرق -->
          <tr>
            <td style="background-color:{BLUE_FALLBACK};
                       background-image:linear-gradient(160deg,{BLUE_TOP} 0%,{BLUE_MID} 55%,{BLUE_BOTTOM} 100%);
                       border-radius:20px 20px 0 0;padding:28px 28px 34px;
                       text-align:right;direction:rtl;">

              <table role="presentation" cellpadding="0" cellspacing="0" border="0" style="margin:0 0 26px;">
                <tr>
                  <td valign="middle" style="padding-left:12px;">{mark_html}</td>
                  <td valign="middle" style="text-align:right;">
                    <div style="font-size:22px;font-weight:800;color:#FFFFFF;letter-spacing:1px;line-height:1.2;">
                      {BRAND_NAME}
                    </div>
                    <div style="font-size:11px;color:#DCE6FF;line-height:1.6;">
                      {BRAND_TAGLINE}
                    </div>
                  </td>
                </tr>
              </table>

              <div style="font-size:12px;color:#DCE6FF;margin:0 0 12px;">
                • استعادة آمنة للحساب
              </div>
              <h1 style="margin:0 0 12px;font-size:34px;line-height:1.4;font-weight:800;color:{HEAD_LIGHT};">
                استعد<br>
                <span style="color:{HEAD_ACCENT};">حسابك الطبي.</span>
              </h1>
              <p style="margin:0;font-size:14px;line-height:1.9;color:#DCE6FF;">
                سنرسل رمز تحقق مؤقتًا إلى بريدك الإلكتروني لتعيين كلمة مرور جديدة.
              </p>
            </td>
          </tr>

          <!-- البطاقة الكريمية -->
          <tr>
            <td style="background-color:{CARD_BG};border:1px solid {BORDER_COLOR};border-top:0;
                       border-radius:0 0 20px 20px;padding:28px;text-align:right;direction:rtl;">

              <table role="presentation" width="100%" cellpadding="0" cellspacing="0" border="0">
                <tr>
                  <td width="52" valign="top" style="padding-left:14px;">
                    <div style="width:46px;height:46px;line-height:46px;text-align:center;
                                background-color:{ACCENT_SOFT_BG};border-radius:14px;font-size:22px;">
                      🩺
                    </div>
                  </td>
                  <td valign="top">
                    <div style="font-size:12px;color:{ACCENT_DARK};font-weight:700;margin:0 0 2px;">
                      بوابة الكوادر الطبية
                    </div>
                    <div style="font-size:20px;font-weight:800;color:{TEXT_COLOR};margin:0 0 6px;">
                      إعادة تعيين كلمة المرور
                    </div>
                    <div style="font-size:14px;line-height:1.8;color:{MUTED_COLOR};">
                      أدخل الرمز الذي وصلك عبر البريد.
                    </div>
                  </td>
                </tr>
              </table>

              <!-- رمز التحقق -->
              <div style="text-align:center;margin:26px 0 22px;">
                <div style="font-size:13px;color:{MUTED_COLOR};margin:0 0 8px;">رمز التحقق</div>
                <div dir="ltr"
                     style="display:inline-block;background-color:{ACCENT_SOFT_BG};
                            border:2px solid {ACCENT};border-radius:14px;
                            padding:14px 30px;font-family:'Courier New',Consolas,monospace;
                            font-size:36px;font-weight:700;letter-spacing:12px;
                            color:{ACCENT_DARK};">
                  {safe_otp}
                </div>
              </div>

              <p style="margin:0 0 10px;font-size:14px;line-height:1.9;color:{TEXT_COLOR};">
                ⏱ الرمز صالح لمدة <strong>{OTP_VALID_MINUTES} دقائق</strong> فقط.
              </p>
              <p style="margin:0;font-size:13px;line-height:1.9;color:{MUTED_COLOR};
                        border-top:1px solid {BORDER_COLOR};padding-top:14px;">
                إذا لم تطلب تغيير كلمة المرور، تجاهل هذه الرسالة وسيبقى حسابك آمنًا.
                لا تشارك هذا الرمز مع أي شخص.
              </p>
            </td>
          </tr>

          <tr>
            <td align="center" style="padding:16px 8px;font-size:12px;color:{MUTED_COLOR};">
              © {BRAND_NAME} – رسالة تلقائية، يرجى عدم الرد عليها.
            </td>
          </tr>

        </table>
      </td>
    </tr>
  </table>
</body>
</html>"""


def send_password_reset_otp(recipient: str, otp: str) -> None:
    message = EmailMessage()
    message["Subject"] = f"رمز إعادة تعيين كلمة المرور - {BRAND_NAME}"
    message["From"] = os.environ["SMTP_FROM"]
    message["To"] = recipient

    # نسخة نصية احتياطية
    message.set_content(
        f"""رمز إعادة تعيين كلمة المرور هو:

{otp}

الرمز صالح لمدة {OTP_VALID_MINUTES} دقائق.
إذا لم تطلب تغيير كلمة المرور، تجاهل هذه الرسالة.
"""
    )
    message.add_alternative(_build_html(otp), subtype="html")

    port = int(os.getenv("SMTP_PORT", "465"))
    use_ssl = os.getenv("SMTP_USE_SSL", "1") == "1"
    context = ssl.create_default_context()
    # للتجربة المحلية فقط إذا كانت الشبكة أو Docker يضيف شهادة غير موثوقة
    if os.getenv("SMTP_ALLOW_SELF_SIGNED", "0") == "1":
        context.check_hostname = False
        context.verify_mode = ssl.CERT_NONE

    smtp_class = smtplib.SMTP_SSL if use_ssl else smtplib.SMTP

    with smtp_class(
        os.environ["SMTP_HOST"],
        port,
        timeout=30,
        context=context if use_ssl else None,
    ) as smtp:
        if not use_ssl:
            smtp.starttls(context=context)

        smtp.login(
            os.environ["SMTP_USERNAME"],
            os.environ["SMTP_PASSWORD"],
        )
        smtp.send_message(message)