"""Install in the current task's Python, keeping Paddle's CUDA libraries separate."""
import argparse
import os
import shutil
import subprocess
import sys
import time
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def create_runtime(target):
    started = time.perf_counter()
    # Kaggle's Python image does not always ship usable ensurepip wheels.
    # Reuse its CUDA-enabled packages and let the host pip target this venv.
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(target)
    print(f"TIMING bootstrap.python_runtime_create seconds={time.perf_counter() - started:.3f}",
          flush=True)


def has_two_gpu_torch(python):
    started = time.perf_counter()
    result = subprocess.run(
        [str(python), "-c", "import torch; assert torch.cuda.is_available(); "
         "assert torch.cuda.device_count() == 2; print(torch.__version__, torch.version.cuda)"],
        capture_output=True, text=True,
    )
    print(f"TIMING bootstrap.system_torch_probe seconds={time.perf_counter() - started:.3f}",
          flush=True)
    if result.returncode:
        print("Kaggle's preinstalled PyTorch cannot use exactly two CUDA devices; installing CUDA PyTorch.",
              flush=True)
        return False
    print(f"Using Kaggle's preinstalled CUDA PyTorch {result.stdout.strip()}", flush=True)
    return True


def install(python, *packages):
    python = Path(python)
    probe = subprocess.run([str(python), "-m", "pip", "--version"], capture_output=True, text=True)
    if probe.returncode:
        command = [sys.executable, "-m", "pip", "--python", str(python)]
    else:
        command = [str(python), "-m", "pip"]
    subprocess.run([*command, "install", "--disable-pip-version-check", "--no-cache-dir",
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
    if not has_two_gpu_torch(sys.executable):
        started = time.perf_counter()
        install(sys.executable, "--ignore-installed", "torch==2.8.0", "torchvision==0.23.0",
                "torchaudio==2.8.0", "--index-url", "https://download.pytorch.org/whl/cu128")
        print(f"TIMING bootstrap.torch_install seconds={time.perf_counter() - started:.3f}", flush=True)
    started = time.perf_counter()
    install(sys.executable, "-r", ROOT / "requirements.txt", "-r", ROOT / folder / "requirements.txt")
    print(f"TIMING bootstrap.task_dependencies_install seconds={time.perf_counter() - started:.3f}", flush=True)
    if folder == "perception" and not os.getenv("PADDLE_PYTHON"):
        env = ROOT / ".paddle"
        venv.EnvBuilder(with_pip=False).create(env)
        python = env / "bin" / "python"
        started = time.perf_counter()
        install(python, "--no-deps", "paddlepaddle-gpu==3.2.2", "--index-url",
                "https://www.paddlepaddle.org.cn/packages/stable/cu126/")
        install(python, "paddleocr==3.3.2", "paddlex[ocr-core]==3.3.12", "numpy>=1.26,<2")
        print(f"TIMING bootstrap.paddle_install seconds={time.perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
