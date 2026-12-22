import argparse
import json
import re
import os
import tempfile
import time
from pathlib import Path

from requests.exceptions import HTTPError

from dotenv import load_dotenv

from core.github_sync import GitHub, asset_record, job_id
from tools.kaggle_files import prepare_inputs, publish_outputs
from core.jobs import SUBMITTED_EVENT, TASKS, Jobs
from core.telegram_notifier import error_text, notify, redact
from tools.package_kernel import render
from tools.install_task import PADDLE_CACHE, runtime_cache_slug


def kaggle_api(task):
    prefix = task.upper() + "_KAGGLE_"
    username = os.getenv(prefix + "USER") or os.getenv("KAGGLE_USERNAME")
    key = os.getenv(prefix + "KEY") or os.getenv("KAGGLE_KEY")
    if not username or not key:
        raise RuntimeError(f"Missing {prefix}USER or {prefix}KEY")
    os.environ["KAGGLE_USERNAME"] = username
    if key.startswith("KGAT_"):
        os.environ["KAGGLE_API_TOKEN"] = key
        os.environ.pop("KAGGLE_KEY", None)
    else:
        os.environ["KAGGLE_KEY"] = key
        os.environ.pop("KAGGLE_API_TOKEN", None)
    from kaggle.api.kaggle_api_extended import KaggleApi

    api = KaggleApi()
    try:
        api.authenticate()
    except SystemExit as exc:
        raise RuntimeError(f"Kaggle authentication failed for {prefix}KEY") from exc
    if api.get_config_value("username") != username:
        raise RuntimeError(f"Kaggle credential does not match {prefix}USER")
    return api


def bootstrap(task):
    api = kaggle_api(task)
    with tempfile.TemporaryDirectory() as tmp:
        slug = render(task, Path(tmp))
        result = api.kernels_push(tmp, no_run=True)
        if not result or result.error:
            raise RuntimeError(f"Kaggle quick save failed: {getattr(result, 'error', '')}")
        print(f"https://www.kaggle.com/code/{slug}")


def route(jobs, event):
    jobs.hub.ensure_branch()
    manual_stop = event == "manual" and os.getenv("STOP_AFTER_PERCEPTION") == "true"
    if event in ("manual", SUBMITTED_EVENT):
        source = jobs.hub.asset(jobs.hub.release(jobs.id), "source.mp4")
        if not source or source["state"] != "uploaded":
            raise FileNotFoundError(f"No source.mp4 in release {jobs.id}")
        row = jobs.create(
            asset_record(source),
            public_status=(event == "manual" and os.getenv("SHARE_PUBLIC_STATUS") == "true"),
            stop_after_perception=manual_stop,
        )
    else:
        row = jobs.get()
    perception = TASKS["perception"]
    if row["status"] == perception.done_status and (
        manual_stop or (event == perception.event and row.get("stop_after_perception"))
    ):
        return None
    if row["status"] == "COMPLETED" and event in ("manual", TASKS["synthesis"].event):
        return None if row.get("notified") else "finish"
    if event == "manual" and row["status"] == "FAILED":
        return row["task"]
    for task, spec in TASKS.items():
        if row["status"] == spec.ready_status and event in ("manual", spec.trigger):
            return task
    # A new manual workflow can reattach a monitor to an existing Kaggle version.
    if event == "manual" and row["status"] in ("RUNNING", "SUBMITTED"):
        if not row.get("kernel"):
            raise RuntimeError("Submission has no recorded version. See README recovery instructions.")
        return row["task"]
    return None


def _missing_kernel(exc):
    if isinstance(exc, HTTPError) and exc.response is not None and exc.response.status_code == 404:
        return True
    return isinstance(exc, ValueError) and "Cannot access kernel" in str(exc) and "kernels.get" in str(exc)


def _retry_kaggle(action, label):
    for retry in range(45):
        try:
            return action()
        except HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else None
            limit = 44 if status == 429 else 9
            if status not in (429, 500, 502, 503, 504) or retry >= limit:
                raise
            header = exc.response.headers.get("Retry-After") if exc.response.headers else None
            try:
                retry_after = int(header) if header else 0
            except ValueError:
                retry_after = 0
            delay = max(retry_after, min(60, 15 * (2 ** retry)))
            print(f"Kaggle {label} returned HTTP {status}; retrying in {delay}s", flush=True)
            time.sleep(delay)


def submit_notebook(jobs, api, task, attempt, dataset, submission=0):
    config = {"JOB_ID": jobs.id, "PIPELINE_ATTEMPT": attempt, "DUB_INPUT_DATASET": dataset}
    if task == "perception":
        if os.getenv("PERCEPTION_RUNTIME_CACHE") == runtime_cache_slug():
            config["PERCEPTION_RUNTIME_DATASET"] = f"{os.environ['KAGGLE_USERNAME']}/{runtime_cache_slug()}"
        if os.getenv("USE_PADDLE_CACHE") == "true":
            config["PADDLE_WHEEL_DATASET"] = f"{os.environ['KAGGLE_USERNAME']}/{PADDLE_CACHE}"
        settings = (
            "OCR_LANG",
            "PERCEPTION_VLM_MODEL",
            "PERCEPTION_VLM_BATCH",
            "PERCEPTION_ASR_MODEL",
            "PADDLE_OCR_BATCH",
            "FACE_SIMILARITY",
        )
        config.update({k: os.environ[k] for k in settings if os.getenv(k)})
    with tempfile.TemporaryDirectory() as tmp:
        slug = render(task, Path(tmp), config=config, submission=submission)
        result = _retry_kaggle(lambda: api.kernels_push(tmp, acc="NvidiaTeslaT4", timeout="18000"), "push")
        if not result or result.error or not result.version_number:
            raise RuntimeError(f"Kaggle submit failed: {getattr(result, 'error', '')}")
    version = f"{slug}/{result.version_number}"
    for _ in range(5):
        try:
            if api.kernels_status(version).status.name != "QUEUED":
                break
        except Exception:
            break
        time.sleep(2)
    return version


def replace_queued(jobs, api, task, attempt, row):
    revision = row.get("submission", 0)
    base = f"{os.environ['KAGGLE_USERNAME']}/dub-{task}-{attempt[:12]}"
    expected = base + (f"-r{revision}" if revision else "")
    slug, version = row["kernel"].rsplit("/", 1)
    if slug != expected or version != "1" or not row.get("input_dataset"):
        raise RuntimeError("Only an isolated, single-version job notebook may be replaced")
    pending = row.get("replacing_queued")
    if not pending:
        row = jobs.patch(attempt, ["SUBMITTED"], replacing_queued=True)
        if row.get("attempt") != attempt or not row.get("replacing_queued"):
            raise RuntimeError("Attempt changed before queue replacement")
    next_version = f"{base}-r{revision + 1}/1"
    if pending:
        # Recover if the runner was interrupted after push but before the GitHub commit.
        try:
            api.kernels_status(next_version)
        except (HTTPError, ValueError) as exc:
            if not _missing_kernel(exc):
                raise
        else:
            jobs.patch(attempt, ["SUBMITTED"], kernel=next_version, submission=revision+1, replacing_queued=False)
            return next_version
    try:
        # The queue may advance while the GitHub intent commit is in flight.
        if api.kernels_status(row["kernel"]).status.name != "QUEUED":
            jobs.patch(attempt, ["SUBMITTED"], replacing_queued=False)
            return row["kernel"]
        _retry_kaggle(lambda: api.kernels_delete(slug, no_confirm=True), f"delete {slug}")
    except (HTTPError, ValueError) as exc:
        if not _missing_kernel(exc):
            raise
    new = submit_notebook(jobs, api, task, attempt, row["input_dataset"], revision + 1)
    jobs.patch(attempt, ["SUBMITTED"], kernel=new, submission=revision+1, replacing_queued=False)
    print(f"Replaced queued {slug} with {new}", flush=True)
    return new


def kernel_log_text(raw):
    try:
        events = json.loads(raw)
    except (ValueError, TypeError):
        events = None
    if isinstance(events, list):
        raw = "".join(str(e.get("data", "")) for e in events if isinstance(e, dict))
    return redact(raw or "")


def kernel_failure(log):
    # Child processes emit their exception before multiprocessing and Papermill wrap it.
    lines = [line.strip() for line in log.splitlines()]
    causes = [line for line in lines if re.match(
        r"^(?:[\w.]+(?:Error|Exception):|ERROR:|FatalError:)", line
    ) and not any(wrapper in line.split(":", 1)[0] for wrapper in
                  ("CalledProcessError", "PapermillExecutionError"))]
    return "\n".join(dict.fromkeys(causes))[:1600] or log[-1600:]


def wait_kernel(jobs, api, version, task, attempt):
    spec = TASKS[task]
    terminal = {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}
    errors = 0
    while True:
        row = jobs.get()
        if row.get("attempt") != attempt:
            return
        if row["status"] == spec.done_status:
            if row.get("pending_event"):
                jobs.hub.dispatch(spec.event, jobs.id)
                jobs.patch(attempt, [spec.done_status], pending_event=None)
            return
        if row["status"] == "FAILED":
            raise RuntimeError(row.get("error") or f"Lỗi khi {spec.activity}")
        if row.get("replacing_queued"):
            version = replace_queued(jobs, api, task, attempt, row)
            continue
        try:
            status = api.kernels_status(version)
            errors = 0
        except Exception as exc:
            print(f"Kaggle status query for {version}: {redact(str(exc))[:400]}", flush=True)
            errors += 1
            if errors == 6:
                raise RuntimeError(f"Lost monitor for {version}. Re-run manual dispatch to reconnect.")
            time.sleep(30)
            continue
        state = status.status.name
        print(f"Kaggle {version}: {state}", flush=True)
        if state == "QUEUED" and row["status"] == "SUBMITTED" and row.get("input_dataset"):
            version = replace_queued(jobs, api, task, attempt, row)
            continue
        if state in {"RUNNING", "COMPLETE"} and row["status"] == "SUBMITTED":
            if jobs.start(task, attempt):
                notify(f"{jobs.id} · Đang {spec.activity}")
        if state == "COMPLETE" and row.get("input_dataset"):
            updates = publish_outputs(api, jobs, version, task, attempt)
            committed = jobs.complete(task, attempt, dispatch=True, **updates)
            if committed.get("attempt") == attempt and committed["status"] == spec.done_status:
                if task != "synthesis":
                    notify(f"{jobs.id} · Đã {spec.activity}")
                cleanup_input(api, committed["input_dataset"])
            continue
        if state in terminal:
            try:
                tail = kernel_failure(kernel_log_text(api.kernels_logs(version)))
            except Exception:
                tail = ""
            detail = redact(f"Kaggle {version}: {state}. {status.failure_message or ''}\n{tail}")
            print(detail, flush=True)
            row = jobs.patch(attempt, ["SUBMITTED", "RUNNING"], status="FAILED", error=detail[-2000:])
            if row.get("attempt") == attempt and row["status"] == "FAILED":
                if row.get("input_dataset"):
                    cleanup_input(api, row["input_dataset"])
                notify(f"{jobs.id} · Lỗi khi {spec.activity}\n{detail[-2000:]}")
                raise RuntimeError(detail)
            continue
        time.sleep(10 if task == "perception" else 45)


def cleanup_input(api, dataset):
    owner, slug = dataset.split("/")
    try:
        api.dataset_delete(owner, slug, no_confirm=True)
    except Exception as exc:
        print(f"Could not remove private input dataset {dataset}: {type(exc).__name__}", flush=True)


def launch(jobs, task, manual):
    row = jobs.get()
    if manual and row["task"] == task and row["status"] in ("RUNNING", "SUBMITTED") and row.get("kernel"):
        api = kaggle_api(task)
        active_attempt = row["attempt"]
        try:
            return wait_kernel(jobs, api, row["kernel"], task, active_attempt)
        except HTTPError as exc:
            detail = error_text(exc)
            failed = jobs.patch(active_attempt, ["SUBMITTED"], status="FAILED", error=detail)
            if failed.get("attempt") == active_attempt and failed.get("input_dataset"):
                cleanup_input(api, failed["input_dataset"])
            notify(f"{jobs.id} · Lỗi khi gửi tác vụ {TASKS[task].activity}\n{detail}")
            raise
    failed_retry = manual and row.get("status") == "FAILED"
    delete_stale = failed_retry and (
        "Operator confirmed" in str(row.get("error") or "") or row.get("replacing_queued")
    )
    stale_kernel = row.get("kernel")
    stale_attempt = row.get("attempt")
    stale_submission = row.get("submission", 0)
    stale_dataset = row.get("input_dataset")
    attempt = jobs.reserve(task, retry=manual)
    if not attempt:
        return
    try:
        api = kaggle_api(task)
        if delete_stale:
            candidates = [stale_kernel.rsplit("/", 1)[0]] if stale_kernel else []
            if stale_attempt:
                candidates.append(
                    f"{os.environ['KAGGLE_USERNAME']}/dub-{task}-{stale_attempt[:12]}-r{stale_submission + 1}"
                )
            for slug in dict.fromkeys(candidates):
                try:
                    api.kernels_delete(slug, no_confirm=True)
                except Exception:
                    pass
        if failed_retry and stale_dataset:
            cleanup_input(api, stale_dataset)
        with tempfile.TemporaryDirectory(prefix="dub-input-") as tmp:
            dataset = prepare_inputs(api, jobs, task, attempt, Path(tmp))
        version = submit_notebook(jobs, api, task, attempt, dataset)
    except Exception as exc:
        # Preserve the failed submission and its diagnostic for a fresh attempt.
        detail = error_text(exc)
        failed = jobs.patch(attempt, ["SUBMITTED"], status="FAILED", error=detail)
        if failed.get("attempt") == attempt and failed.get("input_dataset"):
            cleanup_input(api, failed["input_dataset"])
        notify(f"{jobs.id} · Lỗi khi gửi tác vụ {TASKS[task].activity}\n{detail}")
        raise
    jobs.patch(attempt, ["SUBMITTED", "RUNNING"], kernel=version)
    print(f"https://www.kaggle.com/code/{version}", flush=True)
    try:
        wait_kernel(jobs, api, version, task, attempt)
    except HTTPError as exc:
        detail = error_text(exc)
        failed = jobs.patch(attempt, ["SUBMITTED"], status="FAILED", error=detail)
        if failed.get("attempt") == attempt and failed.get("input_dataset"):
            cleanup_input(api, failed["input_dataset"])
        notify(f"{jobs.id} · Lỗi khi gửi tác vụ {TASKS[task].activity}\n{detail}")
        raise


def main():
    load_dotenv()
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("bootstrap", "route", "launch", "finish", "release-attempt"))
    parser.add_argument("--task", choices=TASKS)
    parser.add_argument("--job-id", default=os.getenv("JOB_ID"))
    parser.add_argument("--attempt", help="Exact token of a stopped, orphaned attempt")
    args = parser.parse_args()
    if args.command in ("bootstrap", "launch") and not args.task:
        parser.error("--task is required for bootstrap and launch")
    if args.command == "bootstrap":
        return bootstrap(args.task)
    jobs = Jobs(GitHub(), job_id(args.job_id))
    event = os.environ.get("EVENT_TYPE", "manual")
    if args.command == "route":
        task = route(jobs, event)
        account = task.upper() if task in TASKS else ""
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            print(f"task={task or ''}", f"account={account}", sep="\n", file=f)
    elif args.command == "launch":
        launch(jobs, args.task, event == "manual")
    elif args.command == "release-attempt":
        if not args.attempt:
            parser.error("--attempt is required")
        jobs.patch(args.attempt, ["SUBMITTED", "RUNNING"], status="FAILED",
                   error="Operator confirmed the previous kernel has stopped")
    else:
        row = jobs.get()
        if row["status"] == "COMPLETED" and not row.get("notified"):
            notify(f"{jobs.id} · Đã lồng tiếng video\n{row['final']['browser_download_url']}", required=True)
            jobs.patch(row["attempt"], ["COMPLETED"], notified=True)


if __name__ == "__main__":
    main()
