"""
tools.py — Utility tools used by the LangGraph agent nodes.

Contains:
  • send_alert_email() → sends a beautifully formatted HTML email to the company
  • log_review()       → appends every review + response to a local log file
"""

import smtplib
import logging
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime

from config import EMAIL_SENDER, EMAIL_APP_PASSWORD, COMPANY_EMAIL, COMPANY_NAME, PRODUCT_NAME

# ─────────────────────────────────────────────────────────────
# LOGGING SETUP  (writes to console + review_agent.log file)
# ─────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(message)s",
    handlers=[
        logging.FileHandler("review_agent.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────
# TOOL 1: SEND ALERT EMAIL
# ─────────────────────────────────────────────────────────────
def send_alert_email(
    review_text: str,
    summary: str,
    confidence: str,
    key_issues: str,
    suggested_response: str,
) -> dict:
    """
    Sends a rich HTML alert email to the company when a negative review is detected.

    Args:
        review_text        : The original customer review
        summary            : AI-generated one-line summary
        confidence         : Sentiment confidence ("High" / "Medium" / "Low")
        key_issues         : Bullet points of problems identified
        suggested_response : AI-drafted response to send back to the customer

    Returns:
        dict: {"success": bool, "message": str}
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        msg = MIMEMultipart("alternative")
        msg["Subject"] = (
            f"⚠️  Negative Review Alert — {PRODUCT_NAME} "
            f"| {datetime.now().strftime('%d %b %Y, %H:%M')}"
        )
        msg["From"] = EMAIL_SENDER
        msg["To"]   = COMPANY_EMAIL

        # ── Plain-text fallback ──────────────────────────────
        text_body = f"""
NEGATIVE REVIEW ALERT
Company : {COMPANY_NAME}
Product : {PRODUCT_NAME}
Time    : {timestamp}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
ORIGINAL REVIEW:
{review_text}

AI SUMMARY:
{summary}

CONFIDENCE: {confidence}

KEY ISSUES IDENTIFIED:
{key_issues}

SUGGESTED RESPONSE TO CUSTOMER:
{suggested_response}

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Sent automatically by AI Review Agent
"""

        # ── HTML email body ──────────────────────────────────
        html_body = f"""
<!DOCTYPE html>
<html>
<head>
  <meta charset="UTF-8">
  <style>
    body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #333; background: #f4f4f4; }}
    .container {{ max-width: 680px; margin: 30px auto; background: #fff;
                  border-radius: 10px; overflow: hidden;
                  box-shadow: 0 4px 12px rgba(0,0,0,0.1); }}
    .header {{ background: linear-gradient(135deg, #e53935, #b71c1c);
               color: white; padding: 28px 30px; }}
    .header h1 {{ margin: 0; font-size: 22px; }}
    .header p  {{ margin: 6px 0 0; opacity: 0.85; font-size: 13px; }}
    .section {{ padding: 20px 30px; border-bottom: 1px solid #eee; }}
    .section h3 {{ margin: 0 0 10px; font-size: 14px; text-transform: uppercase;
                   letter-spacing: 0.5px; color: #888; }}
    .review-box {{ background: #fff8e1; border-left: 4px solid #ffc107;
                   padding: 14px 16px; border-radius: 4px;
                   font-style: italic; color: #555; line-height: 1.6; }}
    .issues-box {{ background: #fce4ec; border-left: 4px solid #e53935;
                   padding: 14px 16px; border-radius: 4px; line-height: 1.7; }}
    .response-box {{ background: #e8f5e9; border-left: 4px solid #43a047;
                     padding: 14px 16px; border-radius: 4px; line-height: 1.7; }}
    .badge {{ display: inline-block; padding: 3px 10px; border-radius: 12px;
              font-size: 12px; font-weight: bold; }}
    .badge-red    {{ background: #ffcdd2; color: #b71c1c; }}
    .badge-orange {{ background: #ffe0b2; color: #e65100; }}
    .badge-green  {{ background: #c8e6c9; color: #1b5e20; }}
    .footer {{ padding: 16px 30px; font-size: 12px; color: #aaa;
               background: #fafafa; text-align: center; }}
  </style>
</head>
<body>
<div class="container">

  <div class="header">
    <h1>⚠️  Negative Review Detected</h1>
    <p>{COMPANY_NAME} &nbsp;·&nbsp; {PRODUCT_NAME} &nbsp;·&nbsp; {timestamp}</p>
  </div>

  <div class="section">
    <h3>📋 Original Review</h3>
    <div class="review-box">"{review_text}"</div>
  </div>

  <div class="section">
    <h3>🤖 AI Summary</h3>
    <p style="margin:0;">{summary}</p>
    <p style="margin:8px 0 0;">Confidence:
      <span class="badge {'badge-red' if confidence == 'High' else 'badge-orange' if confidence == 'Medium' else 'badge-green'}">{confidence}</span>
    </p>
  </div>

  <div class="section">
    <h3>🔍 Key Issues Identified</h3>
    <div class="issues-box">{key_issues.replace(' | ', '<br>• ')}</div>
  </div>

  <div class="section">
    <h3>💬 Suggested Response to Customer</h3>
    <div class="response-box">{suggested_response}</div>
  </div>

  <div class="footer">
    Sent automatically by <strong>AI Review Agent</strong> &nbsp;·&nbsp;
    Powered by LangChain + LangGraph + HuggingFace
  </div>

</div>
</body>
</html>
"""

        msg.attach(MIMEText(text_body, "plain"))
        msg.attach(MIMEText(html_body, "html"))

        with smtplib.SMTP_SSL("smtp.gmail.com", 465) as server:
            server.login(EMAIL_SENDER, EMAIL_APP_PASSWORD)
            server.sendmail(EMAIL_SENDER, COMPANY_EMAIL, msg.as_string())

        logger.info(f"✅ Alert email sent to {COMPANY_EMAIL}")
        return {"success": True, "message": f"Alert email sent to {COMPANY_EMAIL}"}

    except smtplib.SMTPAuthenticationError:
        msg_err = (
            "Email authentication failed. "
            "Check EMAIL_SENDER and EMAIL_APP_PASSWORD in your .env file. "
            "Make sure you are using a Gmail App Password, not your login password."
        )
        logger.error(msg_err)
        return {"success": False, "message": msg_err}

    except smtplib.SMTPException as exc:
        msg_err = f"SMTP error while sending email: {exc}"
        logger.error(msg_err)
        return {"success": False, "message": msg_err}

    except Exception as exc:
        msg_err = f"Unexpected error in send_alert_email(): {exc}"
        logger.error(msg_err)
        return {"success": False, "message": msg_err}


# ─────────────────────────────────────────────────────────────
# TOOL 2: LOG REVIEW
# ─────────────────────────────────────────────────────────────
def log_review(review_text: str, sentiment: str, response: str) -> None:
    """
    Appends a formatted entry to reviews_log.txt for record-keeping.
    This creates a simple audit trail of every review processed.
    """
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    entry = (
        f"\n{'═' * 65}\n"
        f"  TIMESTAMP : {timestamp}\n"
        f"  SENTIMENT : {sentiment.upper()}\n"
        f"  REVIEW    : {review_text}\n"
        f"  RESPONSE  : {response}\n"
        f"{'═' * 65}\n"
    )
    with open("reviews_log.txt", "a", encoding="utf-8") as f:
        f.write(entry)
    logger.info(f"Review logged | sentiment={sentiment}")