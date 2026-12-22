"""Install in the current task's Python, keeping Paddle's CUDA libraries separate."""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PADDLE_CACHE = "dub-paddle-cu126-cp311-322"
PADDLE_WHEEL = ("https://paddle-whl.cdn.bcebos.com/stable/cu126/paddlepaddle-gpu/"
                "paddlepaddle_gpu-3.2.2-cp311-cp311-linux_x86_64.whl")
PERCEPTION_TORCH_PACKAGES = ("torch==2.8.0", "torchvision==0.23.0", "torchaudio==2.8.0")

PADDLE_PACKAGES = (PADDLE_WHEEL, "wrapt", "paddleocr==3.3.2", "paddlex[ocr-core]==3.3.12", "numpy>=1.26,<2")

_SHM_LOCK = threading.Lock()
_SHM_PLAN = set()


def runtime_cache_slug():
    spec = [*PERCEPTION_TORCH_PACKAGES, *PADDLE_PACKAGES,
            (ROOT / "requirements.txt").read_text(), (ROOT / "perception/requirements.txt").read_text()]
    key = hashlib.sha256(json.dumps(spec).encode()).hexdigest()[:12]
    return "dub-cp311-sites-" + key


def restore_site(name, python, cache, env):
    # Extract only into a fresh venv. If validation fails the caller clears it.
    started = time.perf_counter()
    site = Path(subprocess.check_output(
        [python, "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"], text=True
    ).strip())
    archive = cache / f"{name}.bin"
    with _SHM_LOCK:
        use_shm = name in _SHM_PLAN
    if use_shm and Path("/dev/shm").is_dir() and not site.is_symlink():
        shm_dir = Path(tempfile.mkdtemp(prefix=f"dub-site-{name}-", dir="/dev/shm"))
        try:
            shutil.rmtree(site)
            site.symlink_to(shm_dir)
            subprocess.run(
                ["tar", "--no-same-owner", "--no-same-permissions", "-C", str(shm_dir), "--zstd", "-xf", str(archive)],
                check=True, env=env,
            )
            print(f"TIMING bootstrap.restore_{name} seconds={time.perf_counter() - started:.3f} backend=shm",
                  flush=True)
            return
        except (OSError, subprocess.CalledProcessError):
            site.unlink(missing_ok=True)
            shutil.rmtree(shm_dir, ignore_errors=True)
            site.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["tar", "--no-same-owner", "--no-same-permissions", "-C", str(site), "--zstd", "-xf", str(archive)],
        check=True, env=env,
    )
    print(f"TIMING bootstrap.restore_{name} seconds={time.perf_counter() - started:.3f} backend=disk", flush=True)


def create_runtime(target):
    started = time.perf_counter()
    # Kaggle's Python image does not always ship usable ensurepip wheels.
    # Reuse its CUDA-enabled packages and let the host pip target this venv.
    venv.EnvBuilder(with_pip=False, system_site_packages=True).create(target)
    print(f"TIMING bootstrap.python_runtime_create seconds={time.perf_counter() - started:.3f}",
          flush=True)


def torch_runtime_info(python, *, perception=False):
    started = time.perf_counter()
    package_probe = (
        "{name:version(name) for name in ('torchvision','torchaudio')}" if perception else "{}"
    )
    result = subprocess.run(
        [str(python), "-c", "import json,sys,torch; "
         "from importlib.metadata import version; "
         "print(json.dumps({'python':list(sys.version_info[:2]), 'torch':torch.__version__, "
         f"**{package_probe}, "
         "'cuda':torch.version.cuda, 'cuda_available':torch.cuda.is_available(), "
         "'devices':torch.cuda.device_count()}))"],
        capture_output=True, text=True,
    )
    print(f"TIMING bootstrap.system_torch_probe seconds={time.perf_counter() - started:.3f}",
          flush=True)
    if result.returncode:
        print("Kaggle PyTorch compatibility probe failed. "
              f"{result.stderr.strip().splitlines()[-1] if result.stderr.strip() else 'unknown error'}",
              flush=True)
        return None
    try:
        return json.loads(result.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        return None


def has_two_gpu_torch(python):
    info = torch_runtime_info(python)
    if not info or not info["cuda_available"] or info["devices"] < 2:
        print("Kaggle's preinstalled PyTorch cannot use two CUDA devices; installing CUDA PyTorch.",
              flush=True)
        return False
    print(f"Using Kaggle's preinstalled CUDA PyTorch {info['torch']} (CUDA {info['cuda']})",
          flush=True)
    return True


def can_reuse_perception_torch(info):
    # pyannote.audio 4.0.3 pins torch and torchaudio to 2.8.0. A newer
    # system torch would be shadowed during install while torchvision kept its old ABI.
    if not info or not info["cuda_available"] or info["devices"] != 2:
        return False
    return (
        (3, 11) <= tuple(info["python"]) <= (3, 13)
        and (info["cuda"] or "").startswith("12.")
        and all(info[name].partition("+")[0] == version for name, version in
                (spec.split("==") for spec in PERCEPTION_TORCH_PACKAGES))
    )


def install(python, *packages):
    python = Path(python)
    if python == Path(sys.executable):
        command = [sys.executable, "-m", "pip"]
    else:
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
    cache = None
    cache_id = os.getenv("PERCEPTION_RUNTIME_DATASET", "")
    if cache_id and cache_id.split("/")[-1] == runtime_cache_slug():
        mounted = Path("/kaggle/input").glob("**/" + runtime_cache_slug() + "/perception.bin")
        archive = next(mounted, None)
        if archive and (archive.parent / "paddle.bin").is_file():
            cache = archive.parent
    with _SHM_LOCK:
        _SHM_PLAN.clear()
        if cache and Path("/dev/shm").is_dir():
            free = shutil.disk_usage("/dev/shm").free
            noexec = bool(os.statvfs("/dev/shm").f_flag & getattr(os, "ST_NOEXEC", 0))
            print(f"TIMING bootstrap.shm_probe free_mib={free // (1024 * 1024)} noexec={noexec}", flush=True)
            if not noexec:
                headroom = 2 * 1024**3
                used = 0
                for name in ("paddle", "perception"):
                    bin_path = cache / f"{name}.bin"
                    if bin_path.is_file():
                        need = int(bin_path.stat().st_size * 2.5)
                        if free - used >= need + headroom:
                            _SHM_PLAN.add(name)
                            used += need
    system_torch = None if cache else torch_runtime_info(sys.executable, perception=True)
    reuse_system_torch = can_reuse_perception_torch(system_torch)
    if system_torch:
        print("Kaggle runtime probe "
              f"Python={'.'.join(map(str, system_torch['python']))} "
              f"torch={system_torch['torch']} torchvision={system_torch['torchvision']} "
              f"torchaudio={system_torch['torchaudio']} CUDA={system_torch['cuda']} "
              f"available={system_torch['cuda_available']} devices={system_torch['devices']}",
              flush=True)
    elif not cache:
        print("Kaggle runtime probe could not import PyTorch and its audio/vision packages",
              flush=True)
    if reuse_system_torch:
        print(f"Reusing Kaggle's Python {'.'.join(map(str, system_torch['python']))} "
              f"and CUDA PyTorch {system_torch['torch']} "
              f"on {system_torch['devices']} GPUs", flush=True)
    elif not cache:
        print("Kaggle's Python/PyTorch does not match the perception runtime; "
              "using the isolated Python 3.11 runtime", flush=True)
    with tempfile.TemporaryDirectory(prefix="dub-uv-") as temp:
        tooling_started = time.perf_counter()
        env = {**os.environ, "UV_NATIVE_TLS": "true"}
        uv = shutil.which("uv")
        need_zstd = bool(cache and not shutil.which("zstd"))
        helpers = []
        if not uv:
            helpers.append("uv==0.13.13")
        if need_zstd:
            helpers.append("zstd-bin==1.5.5")
        if helpers:
            try:
                install(sys.executable, "--target", temp, *helpers)
            except subprocess.CalledProcessError:
                if not need_zstd:
                    raise
                cache = None
                if not uv:
                    install(sys.executable, "--target", temp, "uv==0.13.13")
            env["PATH"] = str(Path(temp) / "bin") + os.pathsep + env["PATH"]
            if not uv:
                uv = str(Path(temp) / "bin/uv")
        paddle = ROOT / ".paddle"
        def run(*args):
            subprocess.run([uv, *map(str, args)], env=env, check=True)
        if cache and not reuse_system_torch and not os.getenv("PADDLE_PYTHON"):
            run("python", "install", "3.11")
        print(f"TIMING bootstrap.tooling seconds={time.perf_counter() - tooling_started:.3f}",
              flush=True)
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
                subprocess.run([uv, "run", "--isolated", "--no-project", "--python", sys.executable,
                                "--with", "huggingface-hub==0.34.6", "python", "-c",
                                script, json.dumps(downloads)], check=True, timeout=160, env=env)
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                print("Model prefetch incomplete. The inference libraries will resume downloads.", flush=True)

        def setup_task():
            env_started = time.perf_counter()
            try:
                requirements = ("-r", ROOT / "requirements.txt", "-r", ROOT / "perception/requirements.txt")
                smoke_test = (
                    "import torch, torchaudio, torchvision; "
                    "from pyannote.audio import Pipeline; "
                    "from transformers.models.auto.processing_auto import AutoProcessor; "
                    "from transformers.models.qwen3_vl import Qwen3VLForConditionalGeneration; "
                    "assert torch.cuda.device_count() == 2; "
                    "torchvision.ops.nms(torch.zeros((1,4),device='cuda:1'),torch.ones(1,device='cuda:1'),0.5)"
                )
                if reuse_system_torch:
                    run("venv", "--python", sys.executable, "--system-site-packages", target)
                    try:
                        # pip sees the inherited packages when resolving the pinned trio.
                        install(python, *PERCEPTION_TORCH_PACKAGES, *requirements)
                        subprocess.run([python, "-c", smoke_test], check=True, env={**env, "MPLBACKEND": "Agg"})
                        print("Perception runtime ready using Kaggle PyTorch", flush=True)
                        return
                    except subprocess.CalledProcessError:
                        print("Inherited runtime failed validation, rebuilding with Python 3.11", flush=True)
                run("venv", *(("--clear",) if reuse_system_torch else ()), "--managed-python", "--python", "3.11", target)
                if cache:
                    try:
                        restore_site("perception", python, cache, env)
                        fast_check = (
                            "import importlib.util, numpy, pathlib; "
                            "s = importlib.util.find_spec('torch'); "
                            "assert s and any((pathlib.Path(s.origin).parent / 'lib').glob('libtorch_cuda*.so*')); "
                            "assert all(importlib.util.find_spec(m) for m in ("
                            "'torchaudio', 'torchvision', 'transformers', 'faster_whisper', 'pyannote.audio'))"
                        )
                        subprocess.run([python, "-c", fast_check], check=True, env={**env, "MPLBACKEND": "Agg"})
                        print("Perception runtime ready from cached site-packages", flush=True)
                        return
                    except (OSError, subprocess.CalledProcessError):
                        print("Cached perception failed validation, installing isolated runtime", flush=True)
                        site_link = target / "lib/python3.11/site-packages"
                        if site_link.is_symlink():
                            shutil.rmtree(site_link.resolve(), ignore_errors=True)
                            site_link.unlink(missing_ok=True)
                        run("venv", "--clear", "--managed-python", "--python", "3.11", target)
                run("pip", "install", "--python", python, *PERCEPTION_TORCH_PACKAGES, *requirements)
                subprocess.run([python, "-c", smoke_test], check=True, env={**env, "MPLBACKEND": "Agg"})
                print("Perception runtime ready using isolated Python 3.11", flush=True)
            finally:
                print(f"TIMING bootstrap.perception_env seconds={time.perf_counter() - env_started:.3f}",
                      flush=True)

        def setup_ocr():
            ocr_started = time.perf_counter()
            try:
                # Paddle's cached GPU wheel is built for CPython 3.11 even when
                # the shared inference runtime reuses Kaggle's newer Python.
                run("venv", "--managed-python", "--python", "3.11", paddle)
                paddle_python = paddle / "bin/python"
                check = [paddle_python, "-c", "import paddle; from paddleocr import PaddleOCR; "
                         "paddle.set_device('gpu:1'); print(paddle.ones([1]).numpy())"]
                if cache:
                    try:
                        restore_site("paddle", paddle_python, cache, env)
                        fast_check = (
                            "import importlib.util, numpy, pathlib; "
                            "s = importlib.util.find_spec('paddle'); "
                            "assert s and any(p.stat().st_size > 10_000_000 for p in pathlib.Path(s.origin).parent.rglob('libpaddle*.so*')); "
                            "assert importlib.util.find_spec('paddleocr')"
                        )
                        subprocess.run([paddle_python, "-c", fast_check], check=True)
                        print("Paddle runtime ready from cached site-packages", flush=True)
                        return
                    except (OSError, subprocess.CalledProcessError):
                        print("Cached Paddle failed validation, installing isolated runtime", flush=True)
                        site_link = paddle / "lib/python3.11/site-packages"
                        if site_link.is_symlink():
                            shutil.rmtree(site_link.resolve(), ignore_errors=True)
                            site_link.unlink(missing_ok=True)
                        run("venv", "--clear", "--managed-python", "--python", "3.11", paddle)
                # The official cu126 wheel declares the matching NVIDIA shared libraries.
                wheel = PADDLE_WHEEL
                if os.getenv("PADDLE_WHEEL_DATASET"):
                    mounts = Path("/kaggle/input").glob("**/" + PADDLE_CACHE + "/" + wheel.rsplit("/", 1)[-1])
                    wheel = next(mounts, PADDLE_WHEEL)
                run("pip", "install", "--python", paddle_python, wheel, *PADDLE_PACKAGES[1:])
                subprocess.run(check, check=True)
            finally:
                print(f"TIMING bootstrap.paddle_env seconds={time.perf_counter() - ocr_started:.3f}",
                      flush=True)
        with ThreadPoolExecutor(max_workers=3) as pool:
            # Cached perception.bin already ships hf-xet==1.8.2; skip the slow plain-HTTP prefetch.
            prefetch = pool.submit(prefetch_models) if (not cache and not reuse_system_torch) else None
            task = pool.submit(setup_task)
            if not os.getenv("PADDLE_PYTHON"):
                pool.submit(setup_ocr).result()
            task.result()
            if prefetch:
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
