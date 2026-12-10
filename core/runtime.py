import argparse
import gc
import os
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from .github_sync import GitHub
from .jobs import TASKS, Jobs
from .telegram_notifier import error_text, notify


def clear_gpu():
    import torch
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def require_gpus():
    import torch
    if torch.cuda.device_count() != 2:
        raise RuntimeError("Select GPU T4 ×2 or expose exactly two CUDA devices.")


def run_task(task, process):
    spec = TASKS[task]
    load_dotenv()
    if os.getenv("DUB_INPUT_DATASET"):
        from .batch import run_mounted
        return run_mounted(task)
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-id", default=os.getenv("JOB_ID"), required=not os.getenv("JOB_ID"))
    parser.add_argument("--attempt", default=os.getenv("PIPELINE_ATTEMPT"))
    parser.add_argument("--local", action="store_true", help="Reserve locally and launch the next task manually")
    args = parser.parse_args()
    hub = GitHub()
    jobs = Jobs(hub, args.job_id)
    attempt = jobs.reserve(task, retry=True) if args.local else args.attempt
    if not attempt:
        raise RuntimeError("No runnable attempt. Check job state or pass --local.")
    if not jobs.start(task, attempt):
        print("Attempt already claimed or superseded.")
        return
    notify(f"{jobs.id} · Đang {spec.activity}")
    try:
        require_gpus()
        with tempfile.TemporaryDirectory(prefix=f"dub-{jobs.id}-", dir=os.getenv("DUB_WORKDIR")) as tmp:
            updates = process(jobs, Path(tmp))
        row = jobs.complete(task, attempt, dispatch=not args.local, **updates)
        if row.get("attempt") != attempt or row["status"] != spec.done_status:
            raise RuntimeError("Job ownership changed before commit")
    except Exception as exc:
        detail = error_text(exc)
        jobs.patch(attempt, ["RUNNING"], status="FAILED", error=detail)
        notify(f"{jobs.id} · Lỗi khi {spec.activity}\n{detail}")
        raise
    finally:
        clear_gpu()

    # The durable commit precedes all callbacks. A dispatch can safely be replayed.
    if row.get("pending_event"):
        hub.dispatch(row["pending_event"], jobs.id)
        jobs.patch(attempt, [spec.done_status], pending_event=None)
    if task != "synthesis":
        notify(f"{jobs.id} · Đã {spec.activity}")
    elif args.local:
        notify(f"{jobs.id} · Đã {spec.activity}\n{row['final']['browser_download_url']}", required=True)
        jobs.patch(attempt, ["COMPLETED"], notified=True)
