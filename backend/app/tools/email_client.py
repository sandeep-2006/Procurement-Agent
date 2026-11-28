import imaplib
import os
import smtplib
import ssl
from email import message_from_bytes
from email.header import decode_header, make_header
from email.message import EmailMessage
from pathlib import Path
from typing import Any

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None


_PROJECT_ROOT = Path(__file__).resolve().parents[3]
if load_dotenv is not None:
    load_dotenv(_PROJECT_ROOT / ".env")

MOCK_OUTBOX: list[dict[str, str]] = []
MOCK_INBOX: list[dict[str, Any]] = []


def _email_credentials() -> tuple[str, str]:
    return (
        os.getenv("EMAIL_ADDRESS", "").strip(),
        os.getenv("EMAIL_APP_PASSWORD", "").strip(),
    )


def _decode_header_value(value: str | None) -> str:
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except (LookupError, UnicodeDecodeError, ValueError):
        return value


def _plain_text_body(message: Any) -> str:
    parts = message.walk() if message.is_multipart() else [message]
    bodies: list[str] = []
    for part in parts:
        if part.get_content_type() != "text/plain":
            continue
        if part.get_content_disposition() == "attachment":
            continue
        payload = part.get_payload(decode=True)
        if payload is None:
            content = part.get_payload()
            if isinstance(content, str):
                bodies.append(content)
            continue
        charset = part.get_content_charset() or "utf-8"
        try:
            bodies.append(payload.decode(charset, errors="replace"))
        except LookupError:
            bodies.append(payload.decode("utf-8", errors="replace"))
    return "\n".join(body.strip() for body in bodies if body.strip())


def send_email_message(to_email: str, subject: str, body: str) -> dict:
    email_address, app_password = _email_credentials()
    if not email_address or not app_password:
        MOCK_OUTBOX.append(
            {
                "from": email_address,
                "to": to_email,
                "subject": subject,
                "body": body,
            }
        )
        return {"status": "mock_sent", "to": to_email, "subject": subject}

    message = EmailMessage()
    message["From"] = email_address
    message["To"] = to_email
    message["Subject"] = subject
    message.set_content(body)
    try:
        with smtplib.SMTP_SSL(
            os.getenv("SMTP_HOST", "smtp.gmail.com"),
            int(os.getenv("SMTP_PORT", "465")),
            context=ssl.create_default_context(),
        ) as smtp:
            smtp.login(email_address, app_password)
            smtp.send_message(message)
    except (OSError, smtplib.SMTPException, ValueError) as error:
        return {
            "status": "error",
            "to": to_email,
            "subject": subject,
            "error": str(error),
        }
    return {"status": "sent", "to": to_email, "subject": subject}


def fetch_vendor_replies(
    sender_email: str,
    subject_keyword: str | None = None,
    unseen_only: bool = True,
    limit: int = 5,
) -> list[dict]:
    if limit <= 0:
        return []
    email_address, app_password = _email_credentials()
    if not email_address or not app_password:
        sender = sender_email.casefold()
        keyword = subject_keyword.casefold() if subject_keyword else None
        matches: list[dict[str, Any]] = []
        for message in reversed(MOCK_INBOX):
            if sender not in str(message.get("from", "")).casefold():
                continue
            if unseen_only and not message.get("unseen", True):
                continue
            if keyword and keyword not in str(message.get("subject", "")).casefold():
                continue
            matches.append(
                {
                    "from": message.get("from", ""),
                    "subject": message.get("subject", ""),
                    "date": message.get("date", ""),
                    "body": message.get("body", ""),
                }
            )
            if len(matches) >= max(limit, 0):
                break
        return matches

    connection: imaplib.IMAP4_SSL | None = None
    try:
        connection = imaplib.IMAP4_SSL(
            os.getenv("IMAP_HOST", "imap.gmail.com"),
            int(os.getenv("IMAP_PORT", "993")),
        )
        connection.login(email_address, app_password)
        status, _ = connection.select("INBOX")
        if status != "OK":
            raise OSError("Could not select the INBOX.")

        escaped_sender = sender_email.replace("\\", "\\\\").replace('"', '\\"')
        criteria = ["FROM", f'"{escaped_sender}"']
        if unseen_only:
            criteria.insert(0, "UNSEEN")
        status, response = connection.search(None, *criteria)
        if status != "OK" or not response or not response[0]:
            return []

        message_ids = response[0].split()[-max(limit, 0):]
        replies: list[dict[str, str]] = []
        for message_id in reversed(message_ids):
            status, fetched = connection.fetch(message_id, "(RFC822)")
            if status != "OK":
                continue
            raw_bytes = next(
                (
                    part[1]
                    for part in fetched
                    if isinstance(part, tuple) and isinstance(part[1], bytes)
                ),
                None,
            )
            if raw_bytes is None:
                continue
            message = message_from_bytes(raw_bytes)
            subject = _decode_header_value(message.get("Subject"))
            if (
                subject_keyword
                and subject_keyword.casefold() not in subject.casefold()
            ):
                continue
            replies.append(
                {
                    "from": _decode_header_value(message.get("From")),
                    "subject": subject,
                    "date": _decode_header_value(message.get("Date")),
                    "body": _plain_text_body(message),
                }
            )
        return replies
    except (OSError, imaplib.IMAP4.error, ValueError) as error:
        return [{"error": f"IMAP fetch failed: {error}"}]
    finally:
        if connection is not None:
            try:
                connection.logout()
            except (OSError, imaplib.IMAP4.error):
                pass
