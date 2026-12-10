"""Install in the current task's Python, keeping Paddle's CUDA libraries separate."""
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def create_runtime(target):
    uv = shutil.which("uv")
    with tempfile.TemporaryDirectory(prefix="dub-uv-") as tools:
        if not uv:
            subprocess.run([sys.executable, "-m", "pip", "install", "--no-deps",
                            "--target", tools, "uv==0.13.13"], check=True)
            uv = str(Path(tools) / "bin" / "uv")
        subprocess.run([uv, "venv", "--python", "3.11", "--managed-python", "--seed", str(target)],
                       env={**os.environ, "UV_NATIVE_TLS": "true"}, check=True)


def install(python, *packages):
    subprocess.run([str(python), "-m", "pip", "install", "--disable-pip-version-check", "--no-cache-dir",
                    *map(str, packages)], check=True, env={**os.environ, "PIP_USER": "false"})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("perception", "translation", "synthesis"))
    parser.add_argument("--create-runtime", type=Path)
    args = parser.parse_args()
    folder = args.task
    if args.create_runtime:
        create_runtime(args.create_runtime)
        python = args.create_runtime / "bin" / "python"
        subprocess.run([str(python), __file__, folder], check=True)
        return
    if not all(shutil.which(tool) for tool in ("ffmpeg", "ffprobe")):
        raise RuntimeError("Install FFmpeg with ffprobe before starting the notebook")
    install(sys.executable, "torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0",
            "--index-url", "https://download.pytorch.org/whl/cu128")
    install(sys.executable, "-r", ROOT / "requirements.txt", "-r", ROOT / folder / "requirements.txt")
    if folder == "perception" and not os.getenv("PADDLE_PYTHON"):
        env = ROOT / ".paddle"
        venv.EnvBuilder(with_pip=True).create(env)
        python = env / "bin" / "python"
        install(python, "paddlepaddle-gpu==3.2.2", "--index-url",
                "https://www.paddlepaddle.org.cn/packages/stable/cu126/")
        install(python, "paddleocr==3.3.2", "paddlex[ocr-core]==3.3.12", "numpy>=1.26,<2")


if __name__ == "__main__":
    main()
