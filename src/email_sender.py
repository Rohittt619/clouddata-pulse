"""
email_sender.py
-----------------
Sends Gemini-generated retention campaigns as real emails via SMTP.

Config (add to config/.env):
    SMTP_HOST=smtp.gmail.com
    SMTP_PORT=587
    SMTP_USERNAME=you@example.com
    SMTP_PASSWORD=your_app_password
    SMTP_FROM_EMAIL=retention@yourcompany.com
    SMTP_FROM_NAME=CloudData-Pulse Retention Team
    SMTP_USE_TLS=true

Usage as a library:
    from email_sender import send_campaign_email, EmailConfigError
    send_campaign_email(to_email="customer@example.com", campaign=campaign_dict)

Usage standalone (mainly for testing SMTP config):
    python src/email_sender.py --to test@example.com --subject "Hi" --body "Test" --dry-run
"""

import argparse
import os
import re
import smtplib
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText

from dotenv import load_dotenv

try:
    from logging_config import get_logger
except ImportError:  # pragma: no cover
    import sys
    sys.path.append(os.path.dirname(__file__))
    from logging_config import get_logger

logger = get_logger(__name__)

load_dotenv(os.path.join("config", ".env"))

_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")


class EmailConfigError(EnvironmentError):
    """Raised when required SMTP configuration is missing."""


class EmailSendError(RuntimeError):
    """Raised when the SMTP server rejects or fails to send the message."""


def _get_smtp_config() -> dict:
    host = os.environ.get("SMTP_HOST")
    port = os.environ.get("SMTP_PORT")
    username = os.environ.get("SMTP_USERNAME")
    password = os.environ.get("SMTP_PASSWORD")
    from_email = os.environ.get("SMTP_FROM_EMAIL", username)
    from_name = os.environ.get("SMTP_FROM_NAME", "CloudData-Pulse Retention Team")
    use_tls = os.environ.get("SMTP_USE_TLS", "true").lower() in ("1", "true", "yes")

    missing = [
        name for name, val in [
            ("SMTP_HOST", host), ("SMTP_PORT", port),
            ("SMTP_USERNAME", username), ("SMTP_PASSWORD", password),
        ] if not val
    ]
    if missing:
        raise EmailConfigError(
            "Missing required SMTP settings in config/.env: "
            f"{', '.join(missing)}. See config/.env.example for the full list."
        )

    try:
        port_int = int(port)
    except (TypeError, ValueError):
        raise EmailConfigError(f"SMTP_PORT must be an integer, got: {port!r}")

    return {
        "host": host,
        "port": port_int,
        "username": username,
        "password": password,
        "from_email": from_email,
        "from_name": from_name,
        "use_tls": use_tls,
    }


def send_email(
    to_email: str,
    subject: str,
    body: str,
    dry_run: bool = False,
) -> dict:
    """
    Sends a plain-text email. In dry-run mode, no SMTP config is required and
    no network call is made - the composed message is returned so callers can
    preview it. This makes dry-run safe to use even before .env is set up.
    """
    if not to_email or not _EMAIL_RE.match(to_email):
        raise EmailSendError(f"'{to_email}' does not look like a valid email address.")

    if dry_run:
        logger.info("[dry-run] Would send email to %s: %s", to_email, subject)
        return {
            "sent": False,
            "dry_run": True,
            "to": to_email,
            "subject": subject,
            "body": body,
        }

    config = _get_smtp_config()

    msg = MIMEMultipart()
    msg["From"] = f"{config['from_name']} <{config['from_email']}>"
    msg["To"] = to_email
    msg["Subject"] = subject
    msg.attach(MIMEText(body, "plain"))

    try:
        with smtplib.SMTP(config["host"], config["port"], timeout=15) as server:
            if config["use_tls"]:
                server.starttls()
            server.login(config["username"], config["password"])
            server.sendmail(config["from_email"], [to_email], msg.as_string())
    except smtplib.SMTPAuthenticationError as e:
        logger.error("SMTP auth failed sending to %s: %s", to_email, e)
        raise EmailSendError(f"SMTP authentication failed - check SMTP_USERNAME/SMTP_PASSWORD: {e}") from e
    except smtplib.SMTPRecipientsRefused as e:
        logger.error("SMTP server refused recipient %s: %s", to_email, e)
        raise EmailSendError(f"SMTP server refused recipient {to_email}: {e}") from e
    except (smtplib.SMTPException, OSError, TimeoutError) as e:
        logger.error("Failed to send email to %s via %s:%s: %s", to_email, config["host"], config["port"], e)
        raise EmailSendError(f"Failed to send email via {config['host']}:{config['port']}: {e}") from e

    logger.info("Email sent to %s", to_email)
    return {"sent": True, "dry_run": False, "to": to_email, "subject": subject, "body": body}


def send_campaign_email(to_email: str, campaign: dict, dry_run: bool = False) -> dict:
    """Convenience wrapper: send a Gemini-generated campaign dict as an email."""
    subject = campaign.get("subject_line", "A message about your account")
    body = campaign.get("email_body", "")
    return send_email(to_email, subject, body, dry_run=dry_run)


def main():
    parser = argparse.ArgumentParser(description="Send (or dry-run) a test email via SMTP")
    parser.add_argument("--to", required=True)
    parser.add_argument("--subject", default="CloudData-Pulse test email")
    parser.add_argument("--body", default="This is a test message from email_sender.py")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    result = send_email(args.to, args.subject, args.body, dry_run=args.dry_run)
    if result["dry_run"]:
        print("[DRY RUN] Would send:")
        print(f"  To: {result['to']}")
        print(f"  Subject: {result['subject']}")
        print(f"  Body:\n{result['body']}")
    else:
        print(f"Email sent to {result['to']}")


if __name__ == "__main__":
    try:
        main()
    except (EmailConfigError, EmailSendError) as e:
        print(f"Error: {e}")
        raise SystemExit(1)
