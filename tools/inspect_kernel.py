"""Print a bounded, redacted diagnostic snapshot for a recorded notebook version."""
import argparse
import signal
from collections import deque
from contextlib import closing

from core.github_sync import GitHub, job_id
from core.jobs import Jobs
from core.telegram_notifier import redact
from tools.orchestrate import kaggle_api, kernel_failure, kernel_log_text


def log_tail(api, version):
    log = kernel_log_text(api.kernels_logs(version))
    if not log:
        return ""
    diagnostics = dict.fromkeys(
        line for line in log.splitlines()
        if line.startswith(("TIMING ", "Kaggle runtime probe ", "Reusing Kaggle's Python",
                            "Perception runtime ready", "Paddle runtime ready", "Cached perception failed", "Cached Paddle failed", "Inherited runtime failed",
                            "Kaggle's Python/PyTorch does not match"))
    )
    return "\n".join([*diagnostics, kernel_failure(log), log[-8000:]])


class SnapshotComplete(Exception):
    pass


def live_snapshot(api, version):
    # The stream replays earlier events, then stays open on a live GPU session.
    events = deque(maxlen=120)
    def end_snapshot(*_):
        raise SnapshotComplete()
    previous = signal.signal(signal.SIGALRM, end_snapshot)
    try:
        signal.alarm(12)
        with closing(api.kernels_logs_stream(version)) as stream:
            for event in stream:
                events.append(str(event.get("data", ""))[-1000:])
    except SnapshotComplete:
        pass
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)
    return redact("".join(events)[-12000:])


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
    output = log_tail(api, version)
    if not output and state.status.name == "RUNNING":
        output = live_snapshot(api, version)
    print(output)


if __name__ == "__main__":
    main()
