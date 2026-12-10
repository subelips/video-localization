"""The jobs index is the commit point for each task."""
from datetime import datetime, timezone
from typing import NamedTuple
from uuid import uuid4

from .github_sync import job_id

INDEX = "state/jobs.json"
SUBMITTED_EVENT = "dub.submitted"


class Task(NamedTuple):
    activity: str
    ready_status: str
    trigger: str
    done_status: str
    event: str


TASKS = {
    "perception": Task("phân tích hình ảnh và âm thanh", "QUEUED", SUBMITTED_EVENT,
                       "PERCEPTION_COMPLETED", "dub.perception.completed"),
    "translation": Task("dịch lời thoại", "PERCEPTION_COMPLETED", "dub.perception.completed",
                        "TRANSLATION_COMPLETED", "dub.translation.completed"),
    "synthesis": Task("lồng tiếng video", "TRANSLATION_COMPLETED", "dub.translation.completed",
                      "COMPLETED", "dub.completed"),
}


def now():
    return datetime.now(timezone.utc).isoformat()


class Jobs:
    def __init__(self, hub, job):
        self.hub = hub
        self.id = job_id(job)

    def get(self):
        return self.hub.read_json(INDEX)[self.id]

    def edit(self, fn, *, create=False):
        def apply(all_jobs):
            index = {} if all_jobs is None else all_jobs
            old = index.get(self.id)
            if old is None and not create:
                raise KeyError(f"Unknown dubbing job {self.id}")
            new = fn(dict(old) if old else {})
            if old != new:
                new["updated_at"] = now()
                index[self.id] = new
            return index
        return self.hub.update_json(INDEX, apply)[self.id]

    def create(self, source, *, public_status=False, stop_after_perception=False):
        def init(row):
            if row and row["source"] != source:
                raise ValueError("This job_id already refers to another source asset")
            row = row or {"job_id": self.id, "status": TASKS["perception"].ready_status,
                           "task": "perception", "source": source}
            if public_status:
                row["public_status"] = True
            if stop_after_perception:
                row["stop_after_perception"] = True
            return row
        return self.edit(init, create=True)

    def reserve(self, task, retry=False):
        attempt = uuid4().hex

        def reserve_if_ready(row):
            failed = retry and row.get("status") == "FAILED" and row["task"] == task
            if row.get("status") == TASKS[task].ready_status or failed:
                row.update(status="SUBMITTED", task=task, attempt=attempt, error=None, kernel=None, pending_event=None)
                row.pop("worker", None)
                row.pop("input_dataset", None)
                row.pop("submission", None)
                row.pop("replacing_queued", None)
            return row
        row = self.edit(reserve_if_ready)
        return attempt if row.get("attempt") == attempt else None

    def start(self, task, attempt):
        worker = uuid4().hex

        def claim(row):
            if row.get("status") == "SUBMITTED" and row["task"] == task and row["attempt"] == attempt:
                row.update(status="RUNNING", worker=worker)
            return row
        return self.edit(claim).get("worker") == worker

    def patch(self, attempt, statuses, **updates):
        def change(row):
            if row.get("attempt") == attempt and row.get("status") in statuses:
                row.update(updates)
            return row
        return self.edit(change)

    def complete(self, task, attempt, *, dispatch, **updates):
        spec = TASKS[task]

        def finish(row):
            if row.get("attempt") == attempt and row.get("status") == "RUNNING":
                stop = task == "perception" and row.get("stop_after_perception") is True
                row.update(status=spec.done_status,
                           pending_event=spec.event if dispatch and not stop else None, **updates)
            return row

        return self.edit(finish)

    def path(self, file):
        return f"state/{self.id}/{file}"
