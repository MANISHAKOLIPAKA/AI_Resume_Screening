"""Send emails through Gmail SMTP and expose an agent-friendly tool wrapper.

Environment variables (recommended):
- GMAIL_SENDER_EMAIL: Gmail address used as sender.
- GMAIL_APP_PASSWORD: Gmail app password for SMTP auth.
- GMAIL_SMTP_HOST: Optional, defaults to smtp.gmail.com.
- GMAIL_SMTP_PORT: Optional, defaults to 587.
"""

from __future__ import annotations

import argparse
import json
import os
import smtplib
import ssl  
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from typing import Any

from dotenv import load_dotenv


load_dotenv()


class EmailSendError(Exception):
	"""Raised when email sending fails with a user-facing explanation."""


def _normalize_recipients(value: str | list[str] | None) -> list[str]:
	if value is None:
		return []
	if isinstance(value, list):
		return [item.strip() for item in value if item and item.strip()]
	if isinstance(value, str):
		return [item.strip() for item in value.split(",") if item.strip()]
	raise ValueError("Recipient fields must be a string or list of strings.")


def _require_sender_credentials(
	sender_email: str | None,
	app_password: str | None,
) -> tuple[str, str]:
	final_sender = sender_email or os.getenv("GMAIL_SENDER_EMAIL")
	final_password = app_password or os.getenv("GMAIL_APP_PASSWORD")

	if not final_sender:
		raise ValueError(
			"Missing sender email. Pass sender_email or set GMAIL_SENDER_EMAIL in .env."
		)
	if not final_password:
		raise ValueError(
			"Missing Gmail app password. Pass app_password or set GMAIL_APP_PASSWORD in .env."
		)
	return final_sender, final_password


def send_email_via_gmail(
	to_email: str | list[str],
	subject: str,
	body_text: str | None = None,
	body_html: str | None = None,
	sender_email: str | None = None,
	app_password: str | None = None,
	reply_to: str | None = None,
	cc: str | list[str] | None = None,
	bcc: str | list[str] | None = None,
	timeout_seconds: int = 30,
) -> dict[str, Any]:
	"""Send an email through Gmail SMTP using TLS.

	At least one of body_text or body_html must be provided.
	"""
	to_list = _normalize_recipients(to_email)
	cc_list = _normalize_recipients(cc)
	bcc_list = _normalize_recipients(bcc)

	if not to_list:
		raise ValueError("At least one recipient is required in to_email.")
	if not subject or not subject.strip():
		raise ValueError("Email subject cannot be empty.")
	if not body_text and not body_html:
		raise ValueError("Provide body_text and/or body_html.")

	final_sender, final_password = _require_sender_credentials(sender_email, app_password)
	smtp_host = os.getenv("GMAIL_SMTP_HOST", "smtp.gmail.com")
	smtp_port = int(os.getenv("GMAIL_SMTP_PORT", "587"))

	message = MIMEMultipart("alternative")
	message["Subject"] = subject.strip()
	message["From"] = final_sender
	message["To"] = ", ".join(to_list)

	if cc_list:
		message["Cc"] = ", ".join(cc_list)
	if reply_to:
		message["Reply-To"] = reply_to

	if body_text:
		message.attach(MIMEText(body_text, "plain", "utf-8"))
	if body_html:
		message.attach(MIMEText(body_html, "html", "utf-8"))

	recipients = to_list + cc_list + bcc_list

	try:
		context = ssl.create_default_context()
		with smtplib.SMTP(host=smtp_host, port=smtp_port, timeout=timeout_seconds) as smtp:
			smtp.ehlo()
			smtp.starttls(context=context)
			smtp.ehlo()
			smtp.login(final_sender, final_password)
			smtp.sendmail(final_sender, recipients, message.as_string())
	except smtplib.SMTPAuthenticationError as exc:
		raise EmailSendError(
			"SMTP authentication failed. Confirm GMAIL_SENDER_EMAIL and GMAIL_APP_PASSWORD."
		) from exc
	except smtplib.SMTPRecipientsRefused as exc:
		raise EmailSendError("One or more recipients were rejected by SMTP server.") from exc
	except smtplib.SMTPException as exc:
		raise EmailSendError(f"SMTP error while sending email: {exc}") from exc
	except OSError as exc:
		raise EmailSendError(f"Network error while connecting to SMTP server: {exc}") from exc

	return {
		"ok": True,
		"provider": "gmail_smtp",
		"from": final_sender,
		"to": to_list,
		"cc": cc_list,
		"bcc": bcc_list,
		"subject": subject.strip(),
		"recipient_count": len(recipients),
		"message": "Email sent successfully.",
	}


GMAIL_EMAIL_TOOL_SCHEMA: dict[str, Any] = {
	"type": "object",
	"properties": {
		"to_email": {
			"type": ["string", "array"],
			"description": "Recipient email string or list. Comma-separated string is also accepted.",
			"items": {"type": "string"},
		},
		"subject": {"type": "string", "description": "Email subject line."},
		"body_text": {"type": "string", "description": "Plain-text body."},
		"body_html": {"type": "string", "description": "HTML body."},
		"reply_to": {"type": "string", "description": "Optional Reply-To address."},
		"cc": {
			"type": ["string", "array"],
			"description": "Optional CC recipient(s).",
			"items": {"type": "string"},
		},
		"bcc": {
			"type": ["string", "array"],
			"description": "Optional BCC recipient(s).",
			"items": {"type": "string"},
		},
		"sender_email": {
			"type": "string",
			"description": "Optional override. Defaults to GMAIL_SENDER_EMAIL.",
		},
		"app_password": {
			"type": "string",
			"description": "Optional override. Defaults to GMAIL_APP_PASSWORD.",
		},
	},
	"required": ["to_email", "subject"],
	"additionalProperties": False,
}


def get_anthropic_tool_definition() -> dict[str, Any]:
	"""Return tool definition format compatible with Anthropic tools API."""
	return {
		"name": "send_gmail_email",
		"description": "Send an email through Gmail SMTP.",
		"input_schema": GMAIL_EMAIL_TOOL_SCHEMA,
	}


def get_openai_tool_definition() -> dict[str, Any]:
	"""Return tool definition format compatible with OpenAI function tools."""
	return {
		"type": "function",
		"function": {
			"name": "send_gmail_email",
			"description": "Send an email through Gmail SMTP.",
			"parameters": GMAIL_EMAIL_TOOL_SCHEMA,
		},
	}


def run_send_gmail_email_tool(tool_input: dict[str, Any]) -> dict[str, Any]:
	"""Execute the email tool with dictionary input from an agent tool call."""
	try:
		return send_email_via_gmail(
			to_email=tool_input.get("to_email"),
			subject=tool_input.get("subject", ""),
			body_text=tool_input.get("body_text"),
			body_html=tool_input.get("body_html"),
			sender_email=tool_input.get("sender_email"),
			app_password=tool_input.get("app_password"),
			reply_to=tool_input.get("reply_to"),
			cc=tool_input.get("cc"),
			bcc=tool_input.get("bcc"),
		)
	except Exception as exc:
		return {"ok": False, "error": str(exc)}


def _build_cli() -> argparse.ArgumentParser:
	parser = argparse.ArgumentParser(description="Send email using Gmail SMTP.")
	parser.add_argument("--to", required=True, help="Recipient email(s), comma-separated.")
	parser.add_argument("--subject", required=True, help="Email subject")
	parser.add_argument("--text", default=None, help="Plain text body")
	parser.add_argument("--html", default=None, help="HTML body")
	parser.add_argument("--cc", default=None, help="CC email(s), comma-separated")
	parser.add_argument("--bcc", default=None, help="BCC email(s), comma-separated")
	parser.add_argument("--reply-to", default=None, help="Reply-To email")
	parser.add_argument("--sender", default=None, help="Override sender email")
	parser.add_argument("--app-password", default=None, help="Override Gmail app password")
	return parser


if __name__ == "__main__":
	parser = _build_cli()
	args = parser.parse_args()

	result = run_send_gmail_email_tool(
		{
			"to_email": args.to,
			"subject": args.subject,
			"body_text": args.text,
			"body_html": args.html,
			"cc": args.cc,
			"bcc": args.bcc,
			"reply_to": args.reply_to,
			"sender_email": args.sender,
			"app_password": args.app_password,
		}
	)
	print(json.dumps(result, indent=2))


class GoalEmailAgentError(Exception):
	"""Exception raised by the goal email agent."""

	pass


def run_goal_email_agent(email_goal: str) -> dict[str, Any]:
	"""Run the goal-driven email agent to parse and send emails.
	
	Returns a dict with:
	- "ok": bool indicating success
	- "error": error message if failed
	- "final_response": success message if completed
	- "extracted_data": parsed email details
	"""
	try:
		# For now, we'll use a simple approach - parse the goal and send directly
		# In a more advanced implementation, you could use an LLM to parse complex goals
		
		# Simple parsing - look for email patterns
		import re
		
		# Extract email addresses
		email_pattern = r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b'
		emails = re.findall(email_pattern, email_goal)
		
		if not emails:
			return {
				"ok": False,
				"error": "No email address found in the goal. Please include a recipient email.",
				"final_response": None,
			}
		
		recipient = emails[0]  # Use first email found
		
		# Extract subject (look for "subject:" or similar patterns)
		subject_match = re.search(r'subject[:\s]*([^\n\r]+)', email_goal, re.IGNORECASE)
		subject = subject_match.group(1).strip() if subject_match else "Email from AI Assistant"
		
		# Use the rest as body
		body = email_goal
		
		# Send the email
		result = send_email_via_gmail(
			to_email=recipient,
			subject=subject,
			body_text=body
		)
		
		return {
			"ok": True,
			"error": None,
			"final_response": f"Email sent successfully to {recipient}",
			"extracted_data": {
				"recipient": recipient,
				"subject": subject,
				"message": body,
				"status": "sent",
			},
		}
		
	except EmailSendError as e:
		return {
			"ok": False,
			"error": str(e),
			"final_response": None,
		}
	except Exception as e:
		return {
			"ok": False,
			"error": f"Unexpected error: {str(e)}",
			"final_response": None,
		}