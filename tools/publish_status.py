"""Project explicitly shared jobs into the public site's managed data directory."""
import argparse
from datetime import datetime
import json
from pathlib import Path

from core.github_sync import job_id
from core.jobs import TASKS

STATES = {"QUEUED", "SUBMITTED", "RUNNING", "FAILED", *(task.done_status for task in TASKS.values())}


def snapshot(index, repository):
    result = {}
    for key, row in index.items():
        if row.get("public_status") is not True:
            continue
        job = job_id(key)
        if job != row["job_id"] or row["status"] not in STATES or row["task"] not in TASKS:
            raise ValueError(f"Invalid public status for {job}")
        updated = datetime.fromisoformat(row["updated_at"])
        if updated.tzinfo is None:
            raise ValueError(f"Missing timezone for {job}")
        record = {"job_id": job, "task": row["task"], "status": row["status"],
                  "updated_at": updated.isoformat()}
        name = f"final_dubbed_{job}.mp4"
        if row["status"] == "COMPLETED" and (row.get("final") or {}).get("name") == name:
            record["download_url"] = f"https://github.com/{repository}/releases/download/{job}/{name}"
        result[job] = record
    return result


def sync(index, directory, repository):
    records = snapshot(index, repository)
    directory.mkdir(parents=True, exist_ok=True)
    for job, record in records.items():
        (directory / f"{job}.json").write_text(
            json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    for path in directory.glob("*.json"):
        if path.stem not in records:
            path.unlink()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("index", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("repository")
    args = parser.parse_args()
    sync(json.loads(args.index.read_text()), args.directory, args.repository)
