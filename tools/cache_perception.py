"""Build relocatable CPython 3.11 site-packages for the two CUDA environments."""
import argparse
import json
import subprocess
import tempfile
import time
from pathlib import Path

from tools.install_task import ROOT, PADDLE_PACKAGES, PERCEPTION_TORCH_PACKAGES, runtime_cache_slug


def build(folder):
    # Build sequentially so the runner only needs one expanded environment at a time.
    folder.mkdir(exist_ok=True, parents=True)
    specs = {
        "perception": (*PERCEPTION_TORCH_PACKAGES, "-r", ROOT / "requirements.txt",
                       "-r", ROOT / "perception/requirements.txt"),
        "paddle": PADDLE_PACKAGES,
    }
    for name, packages in specs.items():
        with tempfile.TemporaryDirectory(prefix="dub-site-") as tmp:
            env = Path(tmp) / "venv"
            subprocess.run(["uv", "venv", "--managed-python", "--python", "3.11", env], check=True)
            python = env / "bin/python"
            subprocess.run(["uv", "--no-cache", "pip", "install", "--python", python, *packages], check=True)
            site = subprocess.check_output(
                [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
            ).strip()
            # The opaque filename keeps Kaggle from unpacking an archive during dataset ingestion.
            subprocess.run(["tar", "-C", site, "-I", "zstd -T2 -1", "-cf", folder / f"{name}.bin", "."],
                           check=True)


def publish(folder):
    from requests.exceptions import HTTPError
    from tools.orchestrate import kaggle_api
    api = kaggle_api("perception")
    slug = runtime_cache_slug()
    dataset = f"{api.get_config_value('username')}/{slug}"
    (folder / "dataset-metadata.json").write_text(json.dumps({
        "id": dataset, "title": slug, "licenses": [{"name": "other"}],
    }))
    result = api.dataset_create_new(str(folder), public=False, quiet=True, convert_to_csv=False)
    if result.error and "already in use" not in result.error:
        raise RuntimeError(result.error)
    for _ in range(90):
        try:
            status = api.dataset_status(dataset)
        except HTTPError as exc:
            if exc.response.status_code not in (403, 404, 429, 502, 503, 504):
                raise
            time.sleep(10)
            continue
        if status == "ready":
            print(f"PERCEPTION_RUNTIME_CACHE={slug}", flush=True)
            return
        if status in ("error", "failed", "deleted"):
            raise RuntimeError(f"{dataset}: {status}")
        time.sleep(10)
    raise TimeoutError(f"Dataset still processing: {dataset}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("operation", choices=("build", "publish"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (build if args.operation == "build" else publish)(args.directory)
