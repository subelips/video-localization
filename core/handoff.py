"""Seal per-run environment values to a Kaggle worker's public key."""
import json
import os

from nacl.encoding import Base64Encoder
from nacl.public import PrivateKey, PublicKey, SealedBox

CREDENTIALS = ("GH_PAT_TOKEN", "TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID")
OPTIONAL_CREDENTIALS = ("HF_TOKEN",)
CONTEXT = ("JOB_ID", "PIPELINE_ATTEMPT", "GITHUB_REPOSITORY")


def seal_env(config, public_key):
    box = SealedBox(PublicKey(public_key.strip(), encoder=Base64Encoder))
    values = {k: os.environ[k] for k in CREDENTIALS}
    if not all(values.values()):
        raise ValueError("Missing GitHub or Telegram worker credentials")
    values.update({k: os.environ[k] for k in OPTIONAL_CREDENTIALS if os.getenv(k)})
    data = {"run": {k: config[k] for k in CONTEXT}, "env": values}
    return box.encrypt(json.dumps(data).encode(), encoder=Base64Encoder).decode()


def open_env():
    ciphertext = os.environ.pop("DUB_SEALED_ENV", None)
    if ciphertext is None:
        return
    key = PrivateKey(os.environ.pop("DUB_WORKER_PRIVATE_KEY").strip(), encoder=Base64Encoder)
    data = json.loads(SealedBox(key).decrypt(ciphertext, encoder=Base64Encoder))
    if (data["run"] != {k: os.environ[k] for k in CONTEXT}
            or not set(CREDENTIALS).issubset(data["env"])
            or set(data["env"]) - set(CREDENTIALS + OPTIONAL_CREDENTIALS)):
        raise ValueError("Worker credential envelope belongs to another run")
    os.environ.update(data["env"])
