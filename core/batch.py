"""File contract between the GitHub controller and a private Kaggle batch run."""
import json
import os
import re
import shutil
import tempfile
from pathlib import Path


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False), encoding="utf-8")


def ref_name(speaker):
    if not re.fullmatch(r"speaker_[0-9]+", speaker):
        raise ValueError("Invalid speaker reference")
    return f"ref_{speaker}.wav"


def run_batch(task, inputs, output, job, attempt):
    from .runtime import require_gpus

    context = json.loads((inputs / "request.json").read_text())
    identity = {"job_id": job, "attempt": attempt, "task": task}
    if context != identity:
        raise ValueError("Input dataset does not belong to this attempt")
    require_gpus()
    output.mkdir(exist_ok=True, parents=True)
    work_dir = (
        "/dev/shm"
        if task == "perception" and Path("/dev/shm").is_dir() and shutil.disk_usage("/dev/shm").free >= 4 * 1024**3
        else None
    )
    with tempfile.TemporaryDirectory(prefix="dub-work-", dir=work_dir) as tmp:
        work = Path(tmp)
        if task == "perception":
            from perception.run_perception import analyze
            from .review import write_review_files
            doc = analyze(inputs / "source.mp4", work, checkpoint=inputs / "diarization.bin")
            doc["character_map"] = write_review_files(doc, work)
            names = [
                "no_vocals.wav",
                *(ref_name(s) for s in doc["speakers"]),
                "perception_review.srt",
                "perception_review.vtt",
                "perception_text.srt",
                "character_map.json",
            ]
            for name in names:
                shutil.move(str(work / name), output / name)
            write_json(output / "perception.json", doc)
        elif task == "translation":
            from translation.run_translation import translate
            doc = translate(json.loads((inputs / "perception.json").read_text()), job)
            write_json(output / "dub_script.json", doc)
        elif task == "synthesis":
            from synthesis.run_synthesis import dub
            from .script import validate_script
            doc = json.loads((inputs / "dub_script.json").read_text())
            validate_script(doc, job)
            refs = {s: inputs / ref_name(s) for s in {row["speaker_id"] for row in doc["segments"]}}
            dub(doc, inputs / "source.mp4", inputs / "no_vocals.wav", refs, work, output / "final.mp4")
        else:
            raise ValueError(f"Unknown task {task}")
    write_json(output / "result.json", identity)


def run_mounted(task):
    job, attempt = os.environ["JOB_ID"], os.environ["PIPELINE_ATTEMPT"]
    slug = os.environ["DUB_INPUT_DATASET"].split("/")[-1]
    candidates = [p.parent for p in Path("/kaggle/input").rglob("request.json")
                  if p.parent.name == slug]
    if len(candidates) != 1:
        raise FileNotFoundError(f"Expected one mounted input dataset {slug}, found {len(candidates)}")
    run_batch(task, candidates[0], Path("/kaggle/working"), job, attempt)
