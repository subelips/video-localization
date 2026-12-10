import json

from tools.publish_status import sync
from core.jobs import Jobs
from test_pipeline import MemoryHub


def test_repeat_submit_preserves_sharing_choice():
    jobs = Jobs(MemoryHub(), "clip")
    assert not jobs.create({"id": 7}).get("public_status")
    assert jobs.create({"id": 7}, public_status=True)["public_status"]
    assert jobs.create({"id": 7})["public_status"]


def test_only_the_public_projection_is_written(tmp_path):
    row = dict(job_id="shared", task="synthesis", status="COMPLETED", public_status=True,
               updated_at="2026-01-01T00:00:00+00:00", error="private traceback",
               final=dict(name="final_dubbed_shared.mp4", browser_download_url="private signed URL"))
    data = {"shared": row, "legacy": {"job_id": "legacy"}, "hidden": {"public_status": False}}
    sync(data, tmp_path, "owner/private")
    path = tmp_path / "shared.json"
    assert list(tmp_path.iterdir()) == [path]
    assert json.loads(path.read_text()) == dict(job_id="shared", task="synthesis", status="COMPLETED",
        updated_at=row["updated_at"], download_url="https://github.com/owner/private/releases/download/shared/final_dubbed_shared.mp4")
    row.update(status="RUNNING")
    sync(data, tmp_path, "owner/private")
    assert "download_url" not in json.loads(path.read_text())
    row.update(public_status=False)
    sync(data, tmp_path, "owner/private")
    assert not path.exists()
