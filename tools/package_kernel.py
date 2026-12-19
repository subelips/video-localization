"""Render one notebook with a source-only snapshot of its task and shared modules."""
import base64
import io
import json
import os
import zipfile
from pathlib import Path

from core.jobs import TASKS

ROOT = Path(__file__).resolve().parents[1]


def render(task, dest, *, config=None, submission=0):
    if task not in TASKS:
        raise ValueError(f"Unknown notebook task: {task}")
    folder = ROOT / task
    metadata = json.loads((folder / "kernel-metadata.json").read_text())
    metadata["id"] = os.environ["KAGGLE_USERNAME"] + "/" + metadata["id"].split("/")[1]
    nb = json.loads((folder / metadata["code_file"]).read_text())
    if config is None:
        nb["cells"] = [nb["cells"][0]]
    else:
        files = [ROOT / "requirements.txt", ROOT / "tools/install_task.py",
                 *sorted((ROOT / "core").glob("*.py")), *sorted(folder.glob("*.py")), folder / "requirements.txt"]
        if task == "perception":
            files.extend(sorted((folder / "light_asd").glob("*.py")))
            files.append(folder / "light_asd/LICENSE")
        archive = io.BytesIO()
        with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
            for file in files:
                z.write(file, file.relative_to(ROOT))
        encoded = base64.b64encode(archive.getvalue()).decode()
        if "DUB_INPUT_DATASET" in config:
            label = f"dub-{task}-{config['PIPELINE_ATTEMPT'][:12]}"
            if submission:
                label += f"-r{submission}"
            metadata["id"] = os.environ["KAGGLE_USERNAME"] + "/" + label
            metadata["title"] = label
            metadata["dataset_sources"] = [config["DUB_INPUT_DATASET"]]
            if task == "perception" and config.get("PERCEPTION_RUNTIME_DATASET"):
                metadata["dataset_sources"].append(config["PERCEPTION_RUNTIME_DATASET"])
            if config.get("PADDLE_WHEEL_DATASET") and task == "perception":
                metadata["dataset_sources"].append(config["PADDLE_WHEEL_DATASET"])
        # Only non-secret run settings may enter notebook source.
        allowed = {"JOB_ID", "PIPELINE_ATTEMPT", "GITHUB_REPOSITORY", "OCR_LANG", "PERCEPTION_VLM_MODEL",
                   "PERCEPTION_ASR_MODEL", "PADDLE_OCR_BATCH", "PADDLE_WHEEL_DATASET", "DUB_INPUT_DATASET",
                   "PERCEPTION_VLM_BATCH", "FACE_SIMILARITY", "PERCEPTION_RUNTIME_DATASET"}
        if set(config) - allowed:
            raise ValueError("Unexpected notebook setting")
        nb["cells"][1]["source"] = [
            "import base64, io, os, tempfile, zipfile\n",
            "from pathlib import Path\n",
            f"os.environ.update({config!r})\n",
            "bundle_dir = tempfile.TemporaryDirectory(prefix='dub-code-')\n",
            "root = Path(bundle_dir.name)\n",
            f"with zipfile.ZipFile(io.BytesIO(base64.b64decode({encoded!r}))) as z:\n",
            "    z.extractall(root)\n",
        ]
    (dest / metadata["code_file"]).write_text(json.dumps(nb, ensure_ascii=False))
    (dest / "kernel-metadata.json").write_text(json.dumps(metadata))
    return metadata["id"]
