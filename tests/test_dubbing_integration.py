"""Exercise the three public task entry points with synthetic inference on CPU."""
import copy
import hashlib
import json
import re
from pathlib import Path
import shutil
import sys
from concurrent.futures import Future
from types import SimpleNamespace

import pytest
import numpy as np
import soundfile as sf

from core import batch, runtime
from tools.kaggle_files import prepare_inputs, publish_outputs
from core.github_sync import asset_record
from core.jobs import Jobs
from core.media import ffmpeg, probe
from tools import orchestrate
from perception import run_perception as perception
from synthesis import run_synthesis as synthesis
from translation import run_translation as translation


class InlinePool:
    def __init__(self, *args, **kwargs):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        pass

    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


@pytest.mark.parametrize("use_kaggle_files", [False, True])
def test_dubbing_contract_and_final_notice(tmp_path, monkeypatch, use_kaggle_files):
    docs, assets, events, messages = {}, {}, [], []
    job = "dialogue"
    def upload(release, path, **kwargs):
        name = kwargs.get("name", path.name)
        dest = tmp_path / name
        if path != dest:
            shutil.copyfile(path, dest)
        assets[name] = dest
        return {"id": len(assets), "name": name, "size": dest.stat().st_size,
                "digest": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "browser_download_url": "https://example.invalid/" + name}
    def update(path, change):
        docs[path] = change(copy.deepcopy(docs.get(path)))
        return copy.deepcopy(docs[path])
    hub = SimpleNamespace(update_json=update, read_json=lambda path: copy.deepcopy(docs[path]),
                          write_json=lambda path, obj: docs.update({path: obj}), release=lambda _: {},
                          upload=upload, download=lambda rec, dest: shutil.copyfile(assets[rec["name"]], dest),
                          dispatch=lambda event, job: events.append(event))
    mp4 = tmp_path / "source.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=red:size=64x48:rate=25:duration=2", "-f", "lavfi",
           "-i", "sine=frequency=100:duration=2", "-c:v", "libx264", "-threads", 1, "-c:a", "aac", mp4)
    jobs = Jobs(hub, job)
    jobs.create(asset_record(upload({}, mp4)))
    monkeypatch.setattr(runtime, "GitHub", lambda: hub)
    monkeypatch.setattr(runtime, "require_gpus", lambda: None)
    monkeypatch.setattr(runtime, "clear_gpu", lambda: None)
    monkeypatch.setattr(runtime, "notify", lambda message, **kw: messages.append(message))
    monkeypatch.setattr(perception, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setattr(synthesis, "ProcessPoolExecutor", InlinePool)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(
        AutoConfig=SimpleNamespace(from_pretrained=lambda model: {})))
    rows = [{"id": 0, "start": 0.3, "end": 1.3, "asr": "hello", "asr_logprob": -0.2}]
    monkeypatch.setattr(perception, "transcribe", lambda *args: (rows, "en"))
    def fake_stems(rows, audio, work, checkpoint):
        shutil.copyfile(audio, work / "no_vocals.wav")
        sf.write(work / "ref_speaker_1.wav", np.zeros(48000), 16000)
        return [dict(rows[0], speaker_id="speaker_1", voice_cluster="speaker_1")], {"speaker_1": {"file": "ref_speaker_1.wav", "segment_ids": [0]}}, {"backend": "pyannote"}
    monkeypatch.setattr(perception, "audio_branch", fake_stems)
    from perception import face_lock
    from tools import diarization_weights
    monkeypatch.setattr(diarization_weights, "prepare_checkpoint", lambda path: path.touch())
    monkeypatch.setattr(face_lock, "lock_faces", lambda paths: ({p: [] for p in paths}, {}))
    monkeypatch.setattr(perception, "read_dialogue", lambda paths, work: [[] for path in paths])
    monkeypatch.setattr(perception, "load_vision", lambda: None)
    monkeypatch.setattr(perception, "read_frames", lambda paths, detections, model: {
        p: dict(face_id=None, screen_text=[], emotion="", action="greets") for p in paths})
    response = '[{"id":0,"vi":"Chào em.","emotion":"","speaker_id":"speaker_1","corrected_asr":"Hello.","address_note":"anh-em"}]'
    monkeypatch.setattr(translation, "Qwen", lambda *args, **kwargs: SimpleNamespace(
        ask=lambda *a, **kw: response, close=lambda: None))
    def fake_speech(gpu, assigned, refs, work):
        assert "speaker_1" in refs
        for line in assigned:
            assert line["id"] % 2 == gpu
            sf.write(work / f"line-{line['id']}.wav", np.sin(np.arange(48000) * 0.02)*0.1, 48000)
    monkeypatch.setattr(synthesis, "synthesize", fake_speech)
    for task, module in (("perception", perception), ("translation", translation), ("synthesis", synthesis)):
        attempt = jobs.reserve(task)
        monkeypatch.setattr(sys, "argv", ["worker", "--job-id", job, "--attempt", attempt])
        if not use_kaggle_files:
            runtime.run_task(task, module.process)
            continue
        group = tmp_path / task
        inputs, output = group / "inputs", group / "output"
        inputs.mkdir(parents=True)
        def create_dataset(folder, *, public, quiet, convert_to_csv):
            assert Path(folder) == inputs and public is False
            assert json.loads((inputs / "request.json").read_text()) == {
                "attempt": attempt, "task": task, "job_id": job}
            return SimpleNamespace(status="ok", error=None)
        def fetch_outputs(version, folder, *, file_pattern, force):
            assert version == "owner/per-run/1"
            for path in output.iterdir():
                assert re.fullmatch(file_pattern, path.name)
                shutil.copyfile(path, Path(folder) / path.name)
        api = SimpleNamespace(dataset_create_new=create_dataset, dataset_status=lambda _: "ready",
                              kernels_output=fetch_outputs)
        monkeypatch.setenv("KAGGLE_USERNAME", "owner")
        prepare_inputs(api, jobs, task, attempt, inputs)
        assert jobs.start(task, attempt)
        batch.run_batch(task, inputs, output, job, attempt)
        changes = publish_outputs(api, jobs, "owner/per-run/1", task, attempt)
        row = jobs.complete(task, attempt, dispatch=True, **changes)
        hub.dispatch(row["pending_event"], job)
    row = jobs.get()
    assert row["status"] == "COMPLETED" and row["task"] == "synthesis"
    assert events == ["dub.perception.completed", "dub.translation.completed", "dub.completed"]
    assert row["raw_script"] == f"state/{job}/perception.json"
    assert row["dub_script"] == f"state/{job}/dub_script.json"
    assert docs[row["dub_script"]]["segments"][0]["speaker_id"] == "speaker_1"
    assert probe(assets[row["final"]["name"]])["streams"][1]["tags"]["language"] == "vie"
    monkeypatch.setattr(orchestrate, "GitHub", lambda: hub)
    monkeypatch.setattr(orchestrate, "notify", lambda message, **kw: messages.append(message))
    monkeypatch.setattr(sys, "argv", ["control", "finish", "--job-id", job])
    orchestrate.main()
    orchestrate.main()
    if use_kaggle_files:
        assert messages == [f"{job} · Đã lồng tiếng video\n{row['final']['browser_download_url']}"]
        return
    assert messages == [
        f"{job} · Đang phân tích hình ảnh và âm thanh",
        f"{job} · Đã phân tích hình ảnh và âm thanh",
        f"{job} · Đang dịch lời thoại",
        f"{job} · Đã dịch lời thoại",
        f"{job} · Đang lồng tiếng video",
        f"{job} · Đã lồng tiếng video\n{row['final']['browser_download_url']}",
    ]
