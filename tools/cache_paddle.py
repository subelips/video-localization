"""Publish the upstream Linux CUDA wheel once as a private Kaggle input."""
import json
from pathlib import Path
import subprocess
import tempfile
import zipfile

from tools.install_task import PADDLE_WHEEL, PADDLE_CACHE
from tools.orchestrate import kaggle_api


def main():
    api = kaggle_api("perception")
    dataset = f"{api.get_config_value('username')}/{PADDLE_CACHE}"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        wheel = folder / PADDLE_WHEEL.rsplit("/", 1)[-1]
        subprocess.run(["curl", "--fail", "--location", "--retry", "3",
                        "--output", str(wheel), PADDLE_WHEEL], check=True)
        with zipfile.ZipFile(wheel) as archive:
            if archive.testzip() is not None:
                raise ValueError("Invalid Paddle wheel")
        (folder / "dataset-metadata.json").write_text(json.dumps({
            "id": dataset, "title": PADDLE_CACHE, "licenses": [{"name": "other"}],
        }))
        result = api.dataset_create_new(tmp, public=False, quiet=True, convert_to_csv=False)
        if result.error or result.status.lower() != "ok":
            raise RuntimeError(result.error or result.status)
    print(dataset, flush=True)


if __name__ == "__main__":
    main()
