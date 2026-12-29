"""
Notification service for sending updates via Email.
"""
from __future__ import annotations

import html
import logging
import requests
import resend
from app.config.settings import settings

logger = logging.getLogger(__name__)
resend.api_key = settings.RESEND_API_KEY

# Delivery outcomes are counted so a silently-broken mail setup is
# visible to operators (readiness + logs), not just a passing warning
# while users are told "email sent" (CR2-20).
_delivery_counts = {"sent": 0, "failed": 0, "not_configured": 0}


def mask_email(email: str) -> str:
    """Log-safe form: first char + domain, never the full address (L-05)."""
    local, _, domain = (email or "").partition("@")
    if not domain:
        return "***"
    return f"{local[:1]}***@{domain}"


def email_delivery_status() -> dict:
    return {
        "configured": bool(settings.RESEND_API_KEY),
        **_delivery_counts,
    }


def _record_failure(kind: str, reason: str) -> bool:
    if reason == "not_configured":
        _delivery_counts["not_configured"] += 1
        logger.error(
            "Email delivery not configured: %s email was NOT sent "
            "(RESEND_API_KEY is empty)", kind,
        )
    else:
        _delivery_counts["failed"] += 1
        logger.error(
            "Email delivery failed: %s email was NOT sent (error_type=%s)",
            kind, reason,
        )
    return False


def _record_sent(kind: str) -> bool:
    _delivery_counts["sent"] += 1
    return True


def _send_resend_email(payload: dict) -> None:
    """Send email through Resend with explicit connect/read timeouts."""
    response = requests.post(
        f"{resend.api_url.rstrip('/')}/emails",
        json=payload,
        headers={
            "Accept": "application/json",
            "Authorization": f"Bearer {settings.RESEND_API_KEY}",
            "User-Agent": f"resend-python:{resend.get_version()}",
        },
        timeout=(3.0, 15.0),
    )
    response.raise_for_status()


def send_verification_email(email: str, token: str) -> bool:
    """Send a verification link via Resend."""
    if not settings.RESEND_API_KEY:
        return _record_failure("verification", "not_configured")

    verification_link = f"{settings.APP_BASE_URL}/api/auth/verify-email?token={token}"
    
    html_content = f"""
    <h2>Welcome to {html.escape(settings.APP_NAME)}!</h2>
    <p>Please click the link below to verify your email address and activate your account:</p>
    <a href="{verification_link}" style="padding: 10px 20px; background: #3498db; color: white; text-decoration: none; border-radius: 5px; display: inline-block;">Verify Email</a>
    <p>If you didn't create an account, you can safely ignore this email.</p>
    """
    
    try:
        _send_resend_email({
            "from": f"{settings.EMAIL_FROM_NAME} <{settings.EMAIL_FROM}>",
            "to": email,
            "subject": settings.EMAIL_VERIFY_SUBJECT,
            "html": html_content
        })
        return _record_sent("verification")
    except Exception as exc:
        return _record_failure("verification", type(exc).__name__)

def send_completion_email(email: str, session_id: str, best_model: str) -> bool:
    """Send an email notifying the user that their analysis is ready."""
    if not settings.RESEND_API_KEY:
        return _record_failure("completion", "not_configured")

    html_content = f"""
    <h2>Your Analysis is Ready! 🎉</h2>
    <p>Great news! The AI Agent has finished analyzing your dataset.</p>
    <ul>
        <li><strong>Session ID:</strong> {html.escape(str(session_id))}</li>
        <li><strong>Best Model:</strong> {html.escape(str(best_model))}</li>
    </ul>
    <p>You can now log in to your dashboard to download your PDF report, the reproducible Jupyter Notebook, and the trained model.</p>
    <a href="{settings.FRONTEND_URL}" style="padding: 10px 20px; background: #27ae60; color: white; text-decoration: none; border-radius: 5px; display: inline-block;">Go to Dashboard</a>
    """
    
    try:
        _send_resend_email({
            "from": f"{settings.EMAIL_FROM_NAME} <{settings.EMAIL_FROM}>",
            "to": email,
            "subject": f"Your Melyron Analysis is Ready (Session: {session_id[:8]})",
            "html": html_content
        })
        return _record_sent("completion")
    except Exception as exc:
        return _record_failure("completion", type(exc).__name__)


def send_password_reset_email(email: str, token: str) -> bool:
    if not settings.RESEND_API_KEY:
        return _record_failure("password_reset", "not_configured")
    reset_link = f"{settings.FRONTEND_URL}/login#reset_token={token}"
    html_content = f"""
    <h2>Reset your {html.escape(settings.APP_NAME)} password</h2>
    <p>This link expires soon and can be used once.</p>
    <p><a href="{reset_link}">Reset password</a></p>
    <p>If you did not request this, ignore this email.</p>
    """
    try:
        _send_resend_email({
            "from": f"{settings.EMAIL_FROM_NAME} <{settings.EMAIL_FROM}>",
            "to": email,
            "subject": "Reset your password",
            "html": html_content,
        })
        return _record_sent("password_reset")
    except Exception as exc:
        return _record_failure("password_reset", type(exc).__name__)


def send_email_change_email(email: str, token: str) -> bool:
    """Send a confirmation link to the *new* address for an email change."""
    if not settings.RESEND_API_KEY:
        return _record_failure("email_change", "not_configured")
    link = f"{settings.APP_BASE_URL}/api/auth/verify-email-change?token={token}"
    html_content = f"""
    <h2>Confirm your new email address</h2>
    <p>Click the link below to confirm this address for your {html.escape(settings.APP_NAME)} account.
    Your current email stays active until you confirm.</p>
    <a href="{link}" style="padding: 10px 20px; background: #3498db; color: white; text-decoration: none; border-radius: 5px; display: inline-block;">Confirm Email Change</a>
    <p>If you didn't request this, you can safely ignore this email.</p>
    """
    try:
        _send_resend_email({
            "from": f"{settings.EMAIL_FROM_NAME} <{settings.EMAIL_FROM}>",
            "to": email,
            "subject": "Confirm your new email address",
            "html": html_content,
        })
        return _record_sent("email_change")
    except Exception as exc:
        return _record_failure("email_change", type(exc).__name__)
