"""Install in the current task's Python, keeping Paddle's CUDA libraries separate."""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tempfile
from concurrent.futures import ThreadPoolExecutor
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PADDLE_CACHE = "dub-paddle-cu126-cp311-322"
PADDLE_WHEEL = ("https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/"
                "paddlepaddle_gpu-3.2.2-cp311-cp311-linux_x86_64.whl")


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


def prepare_perception(target):
    # Binary wheels for NumPy 1.x and both CUDA stacks are available on CPython 3.11.
    # Keep the two resolvers and dynamic linkers independent.
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="dub-uv-") as temp:
        uv = shutil.which("uv")
        if not uv:
            install(sys.executable, "--target", temp, "uv==0.13.13")
            uv = str(Path(temp) / "bin/uv")
        env = {**os.environ, "UV_NATIVE_TLS": "true"}
        paddle = ROOT / ".paddle"
        def run(*args):
            subprocess.run([uv, *map(str, args)], env=env, check=True)
        run("venv", "--managed-python", "--python", "3.11", target)
        python = target / "bin/python"

        def prefetch_models():
            # A lightweight interpreter can fill the shared Hub cache before CUDA is installed.
            from_env = os.getenv("PERCEPTION_VLM_MODEL") or "Qwen/Qwen3-VL-4B-Instruct"
            if not Path(from_env).exists():
                downloads = [(from_env, ["*.safetensors", "*.json", "*.txt", "*.jinja", "*.model"])]
            else:
                downloads = []
            if (os.getenv("PERCEPTION_ASR_MODEL") or "large-v3-turbo") == "large-v3-turbo":
                downloads.append(("mobiuslabsgmbh/faster-whisper-large-v3-turbo",
                                  ["config.json", "preprocessor_config.json", "model.bin",
                                   "tokenizer.json", "vocabulary.*"]))
            script = ("from huggingface_hub import snapshot_download\n"
                      "import json,sys\n"
                      "for model, patterns in json.loads(sys.argv[1]):\n"
                      "    snapshot_download(model, allow_patterns=patterns)\n")
            try:
                subprocess.run([uv, "run", "--isolated", "--no-project", "--python", str(python),
                                "--with", "huggingface-hub==0.34.6", "python", "-c",
                                script, json.dumps(downloads)], check=True, timeout=160, env=env)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                print("Model prefetch incomplete. The inference libraries will resume downloads.", flush=True)

        def setup_task():
            run("pip", "install", "--python", python, "torch==2.8.0", "torchvision==0.23.0",
                "torchaudio==2.8.0", "-r", ROOT / "requirements.txt",
                "-r", ROOT / "perception/requirements.txt")
            subprocess.run([python, "-c", "from transformers.models.auto.processing_auto import AutoProcessor; "
                            "from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration"],
                           check=True)
        def setup_ocr():
            run("venv", "--python", python, paddle)
            # The official cu126 wheel declares the matching NVIDIA shared libraries.
            wheel = PADDLE_WHEEL
            if os.getenv("PADDLE_WHEEL_DATASET"):
                mounts = Path("/kaggle/input").glob("**/" + PADDLE_CACHE + "/" + wheel.rsplit("/", 1)[-1])
                wheel = next(mounts, PADDLE_WHEEL)
            run("pip", "install", "--python", paddle / "bin/python", wheel, "wrapt",
                "paddleocr==3.3.2", "paddlex[ocr-core]==3.3.12", "numpy>=1.26,<2")
            subprocess.run([paddle / "bin/python", "-c",
                            "import paddle; from paddleocr import PaddleOCR; "
                            "paddle.set_device('gpu:1'); print(paddle.ones([1]).numpy())"], check=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            prefetch = pool.submit(prefetch_models)
            task = pool.submit(setup_task)
            if not os.getenv("PADDLE_PYTHON"):
                pool.submit(setup_ocr).result()
            task.result()
            prefetch.result()
    print(f"TIMING bootstrap.perception_dependencies seconds={time.perf_counter() - started:.3f}",
          flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=("perception", "translation", "synthesis"))
    parser.add_argument("--create-runtime", type=Path)
    args = parser.parse_args()
    folder = args.task
    if args.create_runtime and folder == "perception":
        return prepare_perception(args.create_runtime)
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
        install(python, "paddlepaddle-gpu==3.2.2", "--index-url",
                "https://www.paddlepaddle.org.cn/packages/stable/cu126/")
        install(python, "wrapt", "paddleocr==3.3.2", "paddlex[ocr-core]==3.3.12", "numpy>=1.26,<2")
        print(f"TIMING bootstrap.paddle_install seconds={time.perf_counter() - started:.3f}", flush=True)


if __name__ == "__main__":
    main()
