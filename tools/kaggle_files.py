"""Transfer job-scoped inputs and validated notebook outputs on the Actions runner."""
import json
import os
import tempfile
import time
from pathlib import Path

from requests.exceptions import HTTPError

from core.batch import ref_name, write_json
from core.github_sync import asset_record
from core.script import validate_script


def prepare_inputs(api, jobs, task, attempt, directory):
    row = jobs.get()
    dataset_slug = "dub-input-" + attempt
    dataset = os.environ["KAGGLE_USERNAME"] + "/" + dataset_slug
    write_json(directory / "request.json", {"job_id": jobs.id, "task": task, "attempt": attempt})
    if task == "perception":
        from tools.diarization_weights import prepare_checkpoint
        prepare_checkpoint(directory / "diarization.bin")
    if task in ("perception", "synthesis"):
        jobs.hub.download(row["source"], directory / "source.mp4")
    if task == "translation":
        write_json(directory / "perception.json", jobs.hub.read_json(row["raw_script"]))
    elif task == "synthesis":
        doc = jobs.hub.read_json(row["dub_script"])
        validate_script(doc, jobs.id)
        write_json(directory / "dub_script.json", doc)
        jobs.hub.download(doc["background"], directory / "no_vocals.wav")
        for speaker in {line["speaker_id"] for line in doc["segments"]}:
            jobs.hub.download(doc["speakers"][speaker]["asset"], directory / ref_name(speaker))
    write_json(directory / "dataset-metadata.json", {
        "id": dataset, "title": dataset_slug, "licenses": [{"name": "other"}],
    })
    created = api.dataset_create_new(str(directory), public=False, quiet=True, convert_to_csv=False)
    if created.error or created.status.lower() != "ok":
        raise RuntimeError(f"Kaggle dataset creation failed: {created.error or created.status}")
    jobs.patch(attempt, ["SUBMITTED"], input_dataset=dataset)
    for poll in range(60):
        try:
            status = api.dataset_status(dataset)
        except HTTPError as exc:
            # A newly created private dataset may not be visible to the status endpoint yet.
            if exc.response.status_code not in (403, 404, 429, 502, 503, 504) or poll >= 11:
                raise
            time.sleep(5)
            continue
        if status == "ready":
            return dataset
        if status in {"error", "failed", "deleted"}:
            raise RuntimeError(f"Kaggle input dataset: {status}")
        time.sleep(5)
    raise TimeoutError(f"Kaggle input dataset {dataset} did not become ready")


def publish_outputs(api, jobs, version, task, attempt):
    row = jobs.get()
    if row["attempt"] != attempt or row["status"] != "RUNNING":
        raise RuntimeError("Attempt is no longer active")
    with tempfile.TemporaryDirectory(prefix="dub-output-") as tmp:
        folder = Path(tmp)
        pattern = {"perception": r"perception\.json|character_map\.json|perception_review\.(?:srt|vtt)|perception_text\.srt|no_vocals\.wav|ref_speaker_[0-9]+\.wav",
                   "translation": r"dub_script\.json", "synthesis": r"final\.mp4"}[task]
        api.kernels_output(version, str(folder), file_pattern=f"^(?:result\\.json|{pattern})$", force=True)
        identity = json.loads((folder / "result.json").read_text())
        if identity != {"job_id": jobs.id, "attempt": attempt, "task": task}:
            raise ValueError("Kaggle returned outputs for a different job or attempt")
        if task == "translation":
            doc = json.loads((folder / "dub_script.json").read_text())
            validate_script(doc, jobs.id)
            path = jobs.path("dub_script.json")
            jobs.hub.write_json(path, doc)
            return {"dub_script": path}
        release = jobs.hub.release(jobs.id)
        if task == "synthesis":
            uploaded = jobs.hub.upload(release, folder / "final.mp4", name=f"final_dubbed_{jobs.id}.mp4", replace=True)
            return {"final": asset_record(uploaded)}
        doc = json.loads((folder / "perception.json").read_text())
        character_map = json.loads((folder / "character_map.json").read_text())
        if (doc["segments"] and not character_map) or any("character_id" not in line for line in doc["segments"]):
            raise ValueError("Perception output is missing character labels")
        names = {k: ref_name(k) for k in doc["speakers"]}
        if any(line["voice_cluster"] not in names for line in doc["segments"]):
            raise ValueError("Dialogue has a missing voice reference")
        for key, name in names.items():
            if doc["speakers"][key]["file"] != name or not (folder / name).is_file():
                raise ValueError(f"Missing voice sample {name}")
        background = jobs.hub.upload(release, folder / "no_vocals.wav", replace=True)
        for key, name in names.items():
            doc["speakers"][key]["asset"] = asset_record(jobs.hub.upload(release, folder / name, replace=True))
        doc["review_assets"] = {
            name: asset_record(jobs.hub.upload(release, folder / name, replace=True))
            for name in ("perception_review.srt", "perception_review.vtt", "perception_text.srt", "character_map.json")
        }
        doc["character_map"] = character_map
        doc.update(schema=1, job_id=jobs.id, source=row["source"], background=asset_record(background))
        path = jobs.path("perception.json")
        jobs.hub.write_json(path, doc)
        return {"raw_script": path}
