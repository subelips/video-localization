"""Print a bounded, redacted diagnostic snapshot for a recorded notebook version."""
import argparse
import json

from core.github_sync import GitHub, job_id
from core.jobs import Jobs
from core.telegram_notifier import redact
from tools.orchestrate import kaggle_api


def log_tail(api, version):
    raw = api.kernels_logs(version)
    try:
        events = json.loads(raw)
    except (ValueError, TypeError):
        events = None
    if isinstance(events, list):
        raw = "".join(str(event.get("data", "")) for event in events if isinstance(event, dict))
    return redact(raw or "")[-12000:]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=job_id)
    parser.add_argument("task", choices=("perception", "translation", "synthesis"))
    args = parser.parse_args()
    row = Jobs(GitHub(), args.job).get()
    if args.task != row["task"] or not row.get("kernel"):
        raise ValueError("The job has no recorded kernel for this task")
    api = kaggle_api(args.task)
    version = row["kernel"]
    state = api.kernels_status(version)
    print(f"{version} · {state.status.name}")
    print(redact(state.failure_message or ""))
    print(log_tail(api, version))


if __name__ == "__main__":
    main()
