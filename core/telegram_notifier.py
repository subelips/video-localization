import os
import re
import time
import traceback

import requests


def redact(message):
    for name, value in os.environ.items():
        if value and any(word in name for word in ("TOKEN", "_KEY", "PASSWORD")):
            message = message.replace(value, "<redacted>")
    return re.sub(r"https://[^\s]+[?][^\s]+", "<signed URL>", message)


def error_text(exc):
    message = "".join(traceback.TracebackException.from_exception(exc).format())
    return redact(message)[-2500:]


def notify(message, required=False):
    """Plain text avoids markup injection. Never log the token-bearing request URL."""
    token, chat = os.getenv("TELEGRAM_BOT_TOKEN"), os.getenv("TELEGRAM_CHAT_ID")
    if token and chat:
        for i in range(4):
            delay = 2**i
            try:
                r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                                  json={"chat_id": chat, "text": message[:3900],
                                        "disable_web_page_preview": True}, timeout=(5, 20))
                if r.ok and r.json().get("ok"):
                    return True
                if r.status_code == 429:
                    delay = r.json().get("parameters", {}).get("retry_after", delay)
                elif r.status_code < 500:
                    break
            except (requests.RequestException, ValueError):
                pass
            if i < 3:
                time.sleep(delay)
    if required:
        raise RuntimeError("Telegram delivery failed. Check bot token, chat and permissions.")
    print("Telegram delivery unavailable.", flush=True)
    return False
