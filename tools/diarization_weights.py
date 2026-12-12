"""Package only the files needed for offline pyannote inference on the private worker."""
import os
from zipfile import ZipFile

from perception.diarization import MODEL, REVISION, WEIGHTS


def prepare_checkpoint(path):
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import GatedRepoError

    token = os.getenv("HF_TOKEN")
    if not token:
        raise RuntimeError("Configure the HF_TOKEN repository secret for pyannote")
    try:
        with ZipFile(path, "w") as archive:
            for name in WEIGHTS:
                src = hf_hub_download(MODEL, name, revision=REVISION, token=token)
                archive.write(src, name)
    except GatedRepoError as exc:
        raise RuntimeError(f"HF_TOKEN needs read access and accepted terms at https://huggingface.co/{MODEL}") from exc
