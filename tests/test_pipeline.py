"""CPU regression checks for cloud handoffs and timing. No external service calls."""
import base64
import copy
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import soundfile as sf

from core.github_sync import GitHub, asset_record
from core.jobs import INDEX, TASKS, Jobs
from core.media import extract_audio, ffmpeg, probe, video_clock
from tools import orchestrate
from tools import install_task
from core.review import annotate_characters, write_review_files
from tools.orchestrate import route
from tools.package_kernel import render
from synthesis import run_synthesis as synthesis
from translation import run_translation as translation


class MemoryHub:
    def __init__(self):
        self.files = {}
        self.events = []

    def read_json(self, path):
        return copy.deepcopy(self.files[path])

    def update_json(self, path, transform):
        self.files[path] = transform(copy.deepcopy(self.files.get(path)))
        return self.read_json(path)

    def write_json(self, path, value):
        self.files[path] = copy.deepcopy(value)

    def dispatch(self, event, job):
        self.events.append((event, job))

    def ensure_branch(self):
        pass


def test_perception_pins_pyav_with_faster_whisper_api():
    requirements = (Path(__file__).resolve().parents[1] / "perception" / "requirements.txt").read_text()
    assert "av>=16.1,<17" in requirements


def test_kernel_failure_keeps_nested_cause_before_notebook_cleanup(monkeypatch):
    monkeypatch.setenv("SAMPLE_TOKEN", "test-secret")
    events = [{"data": line + "\n"} for line in (
        "ModuleNotFoundError: No module named 'wrapt'",
        "ImportError: libnvrtc.so.12 missing (test-secret)",
        "subprocess.CalledProcessError: OCR exited",
        "papermill.exceptions.PapermillExecutionError:",
        "Notebook cleanup" * 500,
    )]
    summary = orchestrate.kernel_failure(orchestrate.kernel_log_text(json.dumps(events)))
    assert summary.splitlines() == [
        "ModuleNotFoundError: No module named 'wrapt'",
        "ImportError: libnvrtc.so.12 missing (<redacted>)",
    ]


def test_runtime_creation_does_not_depend_on_ensurepip(tmp_path, monkeypatch):
    options = {}

    class FakeBuilder:
        def __init__(self, **kwargs):
            options.update(kwargs)

        def create(self, target):
            assert target == tmp_path / "runtime"

    monkeypatch.setattr(install_task.venv, "EnvBuilder", FakeBuilder)
    install_task.create_runtime(tmp_path / "runtime")

    assert options == {"with_pip": False, "system_site_packages": True}


def test_perception_reuses_only_a_compatible_two_gpu_kaggle_torch():
    installed = {
        "python": [3, 11],
        "torch": "2.8.0+cu128",
        "torchvision": "0.23.0+cu128",
        "torchaudio": "2.8.0+cu128",
        "cuda_available": True,
        "devices": 2,
        "cuda": "12.8",
    }

    assert install_task.can_reuse_perception_torch(installed)
    assert install_task.can_reuse_perception_torch({**installed, "python": [3, 12]})
    assert not install_task.can_reuse_perception_torch({**installed, "python": [3, 10]})
    assert not install_task.can_reuse_perception_torch({**installed, "torch": "2.7.1"})
    assert not install_task.can_reuse_perception_torch({**installed, "devices": 1})
    assert not install_task.can_reuse_perception_torch({**installed, "cuda_available": False})
    assert not install_task.can_reuse_perception_torch({**installed, "cuda": "13.0"})
    kaggle_current = {
        **installed,
        "python": [3, 13],
        "torch": "2.11.0+cu130",
        "torchvision": "0.26.0+cu130",
        "torchaudio": "2.11.0+cu130",
    }
    assert not install_task.can_reuse_perception_torch(kaggle_current)
    assert not install_task.can_reuse_perception_torch(
        {**kaggle_current, "torchvision": "0.25.0+cu130"}
    )
    assert not install_task.can_reuse_perception_torch(
        {**kaggle_current, "python": [3, 14]}
    )


@pytest.mark.parametrize("reuse,broken,isolated", [(False, False, True), (True, True, True), (True, False, False)])
def test_perception_installer_falls_back_after_gpu_import_failure(tmp_path, monkeypatch, reuse, broken, isolated):
    import subprocess
    calls = []
    info = dict(torch="2.8.0", torchvision="0.23.0", torchaudio="2.8.0",
                python=[3, 11], cuda="12.8", cuda_available=True, devices=2)
    monkeypatch.setattr(install_task, "torch_runtime_info", lambda *a, **k: info if reuse else None)
    monkeypatch.setattr(install_task.shutil, "which", lambda _: "uv")
    monkeypatch.setattr(install_task, "install", lambda *a: None)
    monkeypatch.setenv("PADDLE_PYTHON", "/provided/python")
    def run(args, **kwargs):
        calls.append(args)
        if broken and "torchvision.ops.nms" in str(args[-1]):
            if sum("torchvision.ops.nms" in str(c[-1]) for c in calls) == 1:
                raise subprocess.CalledProcessError(1, args)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr(install_task.subprocess, "run", run)
    install_task.prepare_perception(tmp_path / "runtime")
    assert any("--managed-python" in c for c in calls) == isolated
    assert any("--clear" in c for c in calls) == (reuse and broken)
    assert any("--system-site-packages" in c for c in calls) == reuse


def test_perception_cache_metadata_and_runtime_key(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "tester")
    slug = install_task.runtime_cache_slug()
    settings = {"JOB_ID": "episode", "PIPELINE_ATTEMPT": "abc", "DUB_INPUT_DATASET": "tester/video",
                "PERCEPTION_RUNTIME_DATASET": "tester/" + slug}
    render("perception", tmp_path, config=settings)
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["dataset_sources"] == ["tester/video", "tester/" + slug]
    monkeypatch.setattr(install_task, "PERCEPTION_TORCH_PACKAGES", ("torch==2.9.0",))
    assert install_task.runtime_cache_slug() != slug


def test_kernel_inspector_keeps_runtime_probe_before_truncated_log_tail():
    from tools.inspect_kernel import log_tail

    log = "Kaggle runtime probe Python=3.11 torch=2.8.0\n" + "x" * 9000
    api = SimpleNamespace(kernels_logs=lambda _version: log)

    assert "Kaggle runtime probe Python=3.11 torch=2.8.0" in log_tail(api, "owner/kernel/1")


def test_install_uses_host_pip_when_runtime_has_no_pip(monkeypatch):
    calls = []

    def fake_run(command, **kwargs):
        calls.append((command, kwargs))
        return SimpleNamespace(returncode=1 if len(calls) == 1 else 0)

    monkeypatch.setattr(install_task.subprocess, "run", fake_run)
    monkeypatch.setattr(install_task.sys, "executable", "/usr/bin/python3")
    install_task.install("/tmp/runtime/bin/python", "package==1.0")

    assert calls[1][0][:5] == [
        "/usr/bin/python3", "-m", "pip", "--python", "/tmp/runtime/bin/python"
    ]
    assert calls[1][0][5:7] == ["install", "--disable-pip-version-check"]


def test_kaggle_api_token_secret(monkeypatch):
    class FakeKaggleApi:
        def authenticate(self):
            assert os.environ["KAGGLE_API_TOKEN"] == "KGAT_test-token"
            assert "KAGGLE_KEY" not in os.environ

        def get_config_value(self, key):
            assert key == "username"
            return "perception-user"

    modules = {
        "kaggle": ModuleType("kaggle"),
        "kaggle.api": ModuleType("kaggle.api"),
        "kaggle.api.kaggle_api_extended": ModuleType("kaggle.api.kaggle_api_extended"),
    }
    modules["kaggle.api.kaggle_api_extended"].KaggleApi = FakeKaggleApi
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setenv("PERCEPTION_KAGGLE_USER", "perception-user")
    monkeypatch.setenv("PERCEPTION_KAGGLE_KEY", "KGAT_test-token")
    monkeypatch.setenv("KAGGLE_KEY", "stale-legacy-key")

    assert orchestrate.kaggle_api("perception").get_config_value("username") == "perception-user"


def test_durable_handoffs():
    hub = MemoryHub()
    jobs = Jobs(hub, "episode")
    row = jobs.create({"id": 123})
    assert row["status"] == "QUEUED" and row["task"] == "perception"
    assert jobs.reserve("translation") is None
    original = jobs.reserve("perception")
    assert original and jobs.reserve("perception") is None
    assert jobs.start("perception", original) and not jobs.start("perception", original)
    jobs.patch(original, ["RUNNING"], status="FAILED")
    assert jobs.reserve("perception") is None
    assert jobs.reserve("translation", retry=True) is None
    attempt = jobs.reserve("perception", retry=True)
    assert attempt != original and jobs.start("perception", attempt)
    assert jobs.patch(original, ["RUNNING"], status="FAILED")["status"] == "RUNNING"

    for task, next_action in (("perception", "translation"), ("translation", "synthesis"), ("synthesis", "finish")):
        spec = TASKS[task]
        if task != "perception":
            attempt = jobs.reserve(task)
            assert jobs.start(task, attempt)
        assert jobs.get()["task"] == task
        jobs.patch(attempt, ["RUNNING"], status=spec.done_status)
        assert route(jobs, spec.event) == next_action
        assert route(jobs, "unrelated") is None
        assert jobs.reserve(task) is None


def test_perception_pause_is_persisted():
    jobs = Jobs(MemoryHub(), "paused")
    row = jobs.create({"id": 123}, stop_after_perception=True)
    assert row["stop_after_perception"] is True


def test_runtime_pauses_after_perception(monkeypatch, tmp_path):
    from core import runtime

    hub = MemoryHub()
    jobs = Jobs(hub, "paused-runtime")
    source = {"id": 123, "name": "source.mp4", "state": "uploaded", "size": 10}
    jobs.create(asset_record(source), stop_after_perception=True)
    attempt = jobs.reserve("perception")
    monkeypatch.setattr(runtime, "GitHub", lambda: hub)
    monkeypatch.setattr(runtime, "load_dotenv", lambda: None)
    monkeypatch.setattr(runtime, "require_gpus", lambda: None)
    monkeypatch.setattr(runtime, "clear_gpu", lambda: None)
    monkeypatch.setattr(runtime, "notify", lambda *args, **kwargs: None)
    monkeypatch.setenv("JOB_ID", jobs.id)
    monkeypatch.setenv("PIPELINE_ATTEMPT", attempt)
    monkeypatch.setattr(sys, "argv", ["worker"])

    runtime.run_task("perception", lambda _jobs, _work: {})

    row = jobs.get()
    assert row["status"] == TASKS["perception"].done_status
    assert row["pending_event"] is None
    assert not hub.events

    hub.release = lambda _job: {"id": 7}
    hub.asset = lambda _release, _name: source
    monkeypatch.setattr(orchestrate, "GitHub", lambda: hub)
    output = tmp_path / "route-output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("EVENT_TYPE", "dub.perception.completed")
    monkeypatch.setattr(sys, "argv", ["control", "route", "--job-id", jobs.id])
    orchestrate.main()
    assert output.read_text().splitlines() == ["task=", "account="]

    monkeypatch.setenv("EVENT_TYPE", "manual")
    monkeypatch.setenv("STOP_AFTER_PERCEPTION", "false")
    monkeypatch.setattr(sys, "argv", ["control", "route", "--job-id", jobs.id])
    orchestrate.main()
    assert output.read_text().splitlines()[-2:] == [
        "task=translation", "account=TRANSLATION"
    ]


@pytest.mark.parametrize(("status", "event", "output", "account"), [
    ("QUEUED", "dub.submitted", "perception", "PERCEPTION"),
    ("PERCEPTION_COMPLETED", "dub.perception.completed", "translation", "TRANSLATION"),
    ("TRANSLATION_COMPLETED", "dub.translation.completed", "synthesis", "SYNTHESIS"),
    ("FAILED", "manual", "translation", "TRANSLATION"),
    ("RUNNING", "manual", "translation", "TRANSLATION"),
    ("RUNNING", "dub.perception.completed", "", ""),
    ("COMPLETED", "dub.completed", "finish", ""),
])
def test_actions_routing(monkeypatch, tmp_path, status, event, output, account):
    hub = MemoryHub()
    source = {"id": 9, "name": "source.mp4", "state": "uploaded", "size": 85}
    hub.release = lambda job: {"id": 7}
    hub.asset = lambda release, name: source
    jobs = Jobs(hub, "example")
    jobs.create(asset_record(source))
    if status != "QUEUED":
        jobs.edit(lambda row: dict(row, task="translation", status=status, kernel="owner/dub-translation/7"))
    result = tmp_path / "outputs"
    monkeypatch.setattr(orchestrate, "GitHub", lambda: hub)
    monkeypatch.setenv("GITHUB_OUTPUT", str(result))
    monkeypatch.setenv("EVENT_TYPE", event)
    monkeypatch.setattr(sys, "argv", ["control", "route", "--job-id", jobs.id])
    orchestrate.main()
    assert result.read_text().splitlines() == [f"task={output}", f"account={account}"]


def test_contents_conflict_reapplies_update(monkeypatch):
    gh = object.__new__(GitHub)
    state = {}
    puts = []
    def request(method, path, **kwargs):
        if method == "GET":
            data = base64.b64encode(json.dumps(state).encode()).decode()
            return SimpleNamespace(status_code=200, json=lambda: {"sha": str(len(state)),
                                                                  "encoding": "base64", "content": data})
        puts.append(kwargs["json"])
        if len(puts) == 1:
            state["another-job"] = {"status": "RUNNING"}
            return SimpleNamespace(ok=False, status_code=409)
        state.update(json.loads(base64.b64decode(puts[-1]["content"])))
        return SimpleNamespace(ok=True, status_code=200)
    monkeypatch.setattr(gh, "request", request)
    monkeypatch.setattr("core.github_sync.pause", lambda *args: None)
    Jobs(gh, "my-job").create({"id": 7})
    assert set(state) == {"my-job", "another-job"}
    assert [p["sha"] for p in puts] == ["0", "1"]


def test_packaging_all_tasks(tmp_path, monkeypatch):
    import nbformat
    import io
    import zipfile
    monkeypatch.setenv("KAGGLE_USERNAME", "test-owner")
    monkeypatch.setenv("GH_PAT_TOKEN", "sentinel-never-in-notebook")
    for task in TASKS:
        slug = render(task, tmp_path, config={"JOB_ID": "job", "PIPELINE_ATTEMPT": "abc", "DUB_INPUT_DATASET": "test-owner/dub-input-abc"})
        meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
        nb = nbformat.read(tmp_path / meta["code_file"], as_version=4)
        nbformat.validate(nb)
        assert slug.startswith("test-owner/") and meta["machine_shape"] == "NvidiaTeslaT4"
        for cell in nb.cells:
            if cell.cell_type == "code":
                compile(cell.source, meta["code_file"], "exec")
        assert meta["dataset_sources"] == ["test-owner/dub-input-abc"] and meta["is_private"] is True
        assert "kaggle_secrets" not in str(nb) and "sentinel-never-in-notebook" not in str(nb)
        import ast
        tree = ast.parse(nb.cells[1].source)
        payload = max((n.value for n in ast.walk(tree) if isinstance(n, ast.Constant)
                       and isinstance(n.value, str)), key=len)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(payload))) as z:
            assert "core/github_sync.py" in z.namelist()
            assert [k for k in z.namelist() if "/run_" in k] == [f"{task}/run_{task}.py"]
            assert "tools/install_task.py" in z.namelist()
            assert not any(".env" in k for k in z.namelist())


def test_translation_repairs_and_preserves_time():
    rows = [dict(id=0, start=1.25, end=2.75, asr="hello", voice_cluster="speaker_1",
                 scene={"action": "greets"}, ocr=[])]
    raw = dict(segments=rows, speakers={"speaker_1": {"segment_ids": [0]}}, language="en")
    good = dict(id=0, vi="Chào em.", corrected_asr="Hello.", speaker_id="speaker_1", emotion="",
                address_note="anh-em")
    outputs = iter([json.dumps([dict(good, speaker_id="unregistered")]), json.dumps([good])])
    result = translation.localize(raw, SimpleNamespace(ask=lambda *a, **kw: next(outputs)))
    assert result[0]["start"] == 1.25 and result[0]["duration"] == 1.5
    assert result[0]["vi"] == "Chào em."
    with pytest.raises(ValueError):
        translation.check_batch([dict(good, vi="a" * 220)], rows, raw["speakers"])


def test_perception_review_labels_and_subtitle_artifacts(tmp_path):
    doc = {"segments": [
        {"id": 0, "start": 1.25, "end": 2.75, "asr": "你好", "voice_cluster": "speaker_1",
         "ocr": [{"items": [{"text": "你好", "score": 0.99}]}],
         "scene": {"appearance": "man in dark suit with patterned tie and pin",
                   "gender_presentation": "male", "age_band": "40-50", "emotion": "serious", "action": "speaking"}},
        {"id": 1, "start": 3.0, "end": 4.0, "asr": "吃饭", "voice_cluster": "speaker_2",
         "ocr": [], "scene": {"appearance": "woman in beige dress, dark hair", "gender_presentation": "female",
                                "age_band": "20s", "emotion": "neutral", "action": "speaking"}},
    ]}
    mapping = annotate_characters(doc)
    assert doc["segments"][0]["character_id"] == "older_man_dark_suit"
    assert doc["segments"][0]["speaker_label"] == "Nam trung niên vest sẫm"
    assert doc["segments"][1]["character_id"] == "young_woman_beige_dress"
    assert mapping["older_man_dark_suit"]["segment_ids"] == [0]
    write_review_files(doc, tmp_path)
    srt = (tmp_path / "perception_review.srt").read_text()
    vtt = (tmp_path / "perception_review.vtt").read_text()
    assert "Nam trung niên vest sẫm | speaker_1" in srt
    assert "OCR: 你好" in srt and "WEBVTT" in vtt


def test_character_identity_is_locked_to_repeated_pyannote_speaker_evidence():
    rows = [
        {"id": 0, "start": 1, "speaker_id": "speaker_1", "speaker_confidence": "aligned",
         "face_id": "face_1", "frame_time": 1},
        {"id": 1, "start": 2, "speaker_id": "speaker_1", "speaker_confidence": "aligned",
         "face_id": "face_1", "frame_time": 2},
        {"id": 2, "start": 3, "speaker_id": "speaker_1", "speaker_confidence": "aligned",
         "face_id": "face_1", "frame_time": 3},
        {"id": 3, "start": 4, "speaker_id": "speaker_1", "speaker_confidence": "aligned",
         "face_id": "face_2", "frame_time": 4},
        {"id": 4, "start": 5, "speaker_id": "speaker_1", "speaker_confidence": "low",
         "face_id": "face_2", "frame_time": 5},
        {"id": 5, "start": 6, "speaker_id": "speaker_2", "speaker_confidence": "aligned",
         "face_id": "face_3", "frame_time": 6},
        {"id": 6, "start": 7, "speaker_id": "speaker_2", "speaker_confidence": "aligned",
         "face_id": "face_4", "frame_time": 7},
    ]
    rows.extend(
        {"id": 7 + index, "start": 8 + index, "speaker_id": "speaker_3",
         "speaker_confidence": "aligned", "face_id": "face_5", "frame_time": 8 + index}
        for index in range(5)
    )
    rows.extend(
        {"id": 12 + index, "start": 13 + index, "speaker_id": "speaker_3",
         "speaker_confidence": "aligned", "face_id": "face_6", "frame_time": 13 + index}
        for index in range(2)
    )
    doc = {
        "face_model": "YuNet/SFace",
        "segments": rows,
        "face_tracks": {f"face_{index}": {"times": []} for index in range(1, 7)},
        "scene_text": [{"kind": "character", "text": "阿辰", "face_id": "face_1"}],
    }

    annotate_characters(doc)

    assert doc["speaker_character_map"]["speaker_1"]["character_id"] == "face_1"
    assert [row["character_id"] for row in rows[:5]] == ["face_1"] * 5
    assert [row["speaker_face_id"] for row in rows[:5]] == ["face_1"] * 5
    assert doc["speaker_character_map"]["speaker_2"]["character_id"] == "unknown_character"
    assert [row["character_id"] for row in rows[5:7]] == ["unknown_character"] * 2
    assert doc["speaker_character_map"]["speaker_3"]["character_id"] == "unknown_character"
    assert [row["character_id"] for row in rows[7:]] == ["unknown_character"] * 7


def test_pyannote_split_and_multiface_reentry():
    from perception.diarization import split_rows
    from perception.face_lock import match_frame
    turns = [(0, 1, "speaker_1"), (1, 2, "speaker_2")]
    rows = [dict(asr_logprob=-0.2, words=[dict(start=a, end=b, text=t) for a, b, t in
                 [(0, .8, "Xin"), (1.1, 1.9, " chào"), (2.1, 2.3, "!")]])]
    cues = split_rows(rows, turns)
    assert [(r["speaker_id"], r["asr"]) for r in cues] == [("speaker_1", "Xin"), ("speaker_2", "chào!")]
    assert cues[-1]["speaker_confidence"] == "low"
    tracks = []
    a, b = np.eye(2)
    assert [i for i, _ in match_frame([a, b], tracks, .45)] == [0, 1]
    assert [i for i, _ in match_frame([b, a], tracks, .45)] == [1, 0]

    angle = np.deg2rad
    track_a = np.array([1.0, 0.0])
    track_b = np.array([np.cos(angle(65)), np.sin(angle(65))])
    first = np.array([np.cos(angle(26.565)), np.sin(angle(26.565))])
    second = np.array([np.cos(angle(-31.788)), np.sin(angle(-31.788))])
    tracks = [{"sum": vector.copy(), "center": vector.copy(), "times": []}
              for vector in (track_a, track_b)]
    assert [i for i, _ in match_frame([first, second], tracks, .45)] == [1, 0]


def test_pyannote_worker_overrides_notebook_matplotlib_backend(tmp_path, monkeypatch):
    for name in ("soundfile", "torch"):
        monkeypatch.setitem(sys.modules, name, ModuleType(name))
    pyannote = ModuleType("pyannote")
    audio = ModuleType("pyannote.audio")
    audio.Pipeline = object
    pyannote.audio = audio
    monkeypatch.setitem(sys.modules, "pyannote", pyannote)
    monkeypatch.setitem(sys.modules, "pyannote.audio", audio)
    monkeypatch.setenv("MPLBACKEND", "module://matplotlib_inline.backend_inline")

    from perception.diarization import run
    assert run([], tmp_path)[2]["backend"] == "pyannote"
    assert os.environ["MPLBACKEND"] == "Agg"


def test_frame_text_outside_dialogue(tmp_path, monkeypatch):
    from PIL import Image
    from perception import run_perception
    image = tmp_path / "000004.jpg"
    Image.new("RGB", (32, 32)).save(image)
    def ask_batch(system, prompts, tokens):
        return [json.dumps({"speaker": "absent", "screen_text": [{"kind": "time", "text": "翌日"}]})]
    monkeypatch.setattr(run_perception, "Qwen", lambda *a, **kw: SimpleNamespace(
        ask_batch=ask_batch, close=lambda: None))
    data = run_perception.read_frames([image], {image: []})[image]
    assert data["face_id"] is None
    doc = dict(segments=[], duration=2.3, scene_text=[dict(time=2, **data["screen_text"][0])])
    write_review_files(doc, tmp_path)
    assert "00:00:02,000 --> 00:00:02,300\n[time] 翌日" in (tmp_path / "perception_text.srt").read_text()


def test_perception_filters_qwen_subtitles_but_keeps_scene_text():
    from perception.run_perception import remove_dialogue_subtitles

    items = [
        {"kind": "narration", "text": "你就该吃狗的"},
        {"kind": "narration", "text": "我的妻子对餐饮要求"},
        {"kind": "character", "text": "夏明瑶"},
        {"kind": "location", "text": "夏氏用餐区"},
        {"kind": "time", "text": "翌日"},
    ]
    ocr = [{"items": [{"text": "你就该吃狗的"}, {"text": "我的妻子对餐饮要求苛刻到极致"}]}]

    assert remove_dialogue_subtitles(items, ocr) == items[2:]
    silent = [{"kind": "narration", "text": "风暴逼近了"}, {"kind": "narration", "text": "网微剧备字（2026）第412924号"}]
    assert remove_dialogue_subtitles(silent, [{"items": silent}], near_speech=False) == silent[:1]
    prop_and_card = [
        {"kind": "narration", "text": "Iced Latte\nIced Mocha\nIced Cappuccino\nIced Americano"},
        {"kind": "narration", "text": "阿辰 财务总监"},
        {"kind": "narration", "text": "一次次幫公司填窟窿"},
        {"kind": "narration", "text": "那一晚他才明白了一切"},
    ]
    nearby_ocr = [{"items": [{"text": "一次次帮公司填窟窿"}]}]
    assert remove_dialogue_subtitles(prop_and_card, nearby_ocr, card_texts=["阿辰财务总监"]) == prop_and_card[-1:]


def test_active_speaker_evidence_excludes_overlaps_and_listener_cutaways():
    from perception.active_speaker import speech_windows

    turns = [dict(start=.1, end=2.9, speaker_id="speaker_a"), dict(start=1.3, end=1.8, speaker_id="speaker_b")]
    paths = {f"{i:06}.jpg": [dict(face_id="listener")] for i in range(1, 6)}
    windows = speech_windows(paths, turns)
    assert [path for _, _, path, _ in windows] == [f"{i:06}.jpg" for i in (1, 2, 4, 5)]
    assert all(start / 25 >= 1.8 or end / 25 <= 1.3 for start, end, _, _ in windows)
    rows = [dict(id=i, start=i, speaker_id="speaker_a", face_id="listener",
                 frame_time=i, speaker_confidence="aligned") for i in range(4)]
    doc = dict(segments=rows, face_model="YuNet/SFace", active_speaker={"observations": [
        dict(time=stamp, speaker_id="speaker_a", face_id=face) for stamp, face in
        [(1, "speaker_face"), (2, "speaker_face"), (3, None)]
    ]})
    annotate_characters(doc)
    assert doc["speaker_character_map"]["speaker_a"]["candidates"] == {"speaker_face": 2}
    assert all(r["character_id"] == "speaker_face" for r in rows)


def test_perception_kernel_accepts_safe_performance_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("KAGGLE_USERNAME", "tester")
    rendered = tmp_path / "kernel"
    rendered.mkdir()
    render("perception", rendered, config={
        "JOB_ID": "performance-test",
        "PIPELINE_ATTEMPT": "a" * 32,
        "DUB_INPUT_DATASET": "tester/dub-input-test",
        "PERCEPTION_ASR_MODEL": "large-v3-turbo",
        "PADDLE_OCR_BATCH": "4",
        "PERCEPTION_VLM_BATCH": "2",
    })
    notebook = json.loads((rendered / "perception.ipynb").read_text())
    assert "PERCEPTION_ASR_MODEL" in "".join(notebook["cells"][1]["source"])


def tone(seconds, hz, level=0.2):
    samples = np.arange(round(seconds*48000))
    return level*np.sin(2*np.pi*hz*samples/48000)


@pytest.mark.parametrize("silent", [False, True])
def test_real_mux_and_sample_placement(tmp_path, silent):
    video = tmp_path / "source.mp4"
    ffmpeg("-f", "lavfi", "-i", "color=blue:size=96x64:rate=25:duration=3", "-f", "lavfi",
           "-i", "sine=frequency=110:duration=3", "-c:v", "libx264", "-threads", 1,
           "-pix_fmt", "yuv420p", "-c:a", "aac", video)
    origin, duration = video_clock(video)
    bg = tmp_path / "no_vocals.wav"
    extract_audio(video, bg, origin, duration)
    rows = [] if silent else [dict(id=0, start=0.5, end=1.5), dict(id=1, start=1.2, end=2.3)]
    for row, sec in zip(rows, (1.19, 0.35)):
        sf.write(tmp_path / f"line-{row['id']}.wav", tone(sec, 550), 48000)
    dialogue = synthesis.render_timeline(rows, duration, tmp_path)
    samples = np.fromfile(dialogue, dtype="<f4")
    assert len(samples) == 3*48000 and not samples[:24000].any()
    if rows:
        assert np.max(abs(samples[30000:50000])) > 0.15
        assert np.max(abs(samples[58500:63500])) > 0.2
        assert not samples[round(1.8*48000):].any()
    final = tmp_path / "final.mp4"
    synthesis.mux(video, bg, dialogue, duration, final)
    streams = probe(final)["streams"]
    assert [s["codec_name"] for s in streams] == ["h264", "aac"]
    assert streams[1]["tags"]["language"] == "vie"
    assert abs(float(streams[1]["duration"])-duration) < 0.025
    assert abs(float(streams[0]["duration"])-duration) < 0.001


def test_overlong_audio_fails_without_cutting(tmp_path):
    sf.write(tmp_path / "line-0.wav", tone(1.6, 330), 48000)
    with pytest.raises(ValueError, match="atempo"):
        synthesis.render_timeline([{"id": 0, "start": 0, "end": 1}], 1, tmp_path)


def test_monitor_repairs_dispatch_after_commit():
    from tools.orchestrate import wait_kernel
    hub = MemoryHub()
    jobs = Jobs(hub, "episode")
    jobs.create({"id": 9})
    spec = TASKS["perception"]
    token = jobs.reserve("perception")
    jobs.start("perception", token)
    jobs.patch(token, ["RUNNING"], status=spec.done_status, pending_event=spec.event)
    wait_kernel(jobs, None, "owner/slug/1", "perception", token)
    assert hub.events == [(spec.event, "episode")]
    assert not hub.files[INDEX]["episode"]["pending_event"]


@pytest.mark.parametrize("confirmed, replacements", [("QUEUED", 1), ("RUNNING", 0)])
def test_replace_only_confirmed_queue(monkeypatch, confirmed, replacements):
    hub = MemoryHub()
    jobs = Jobs(hub, "queue-test")
    jobs.create({"id": 7})
    attempt = jobs.reserve("perception")
    slug = "owner/dub-perception-" + attempt[:12]
    version = slug + "/1"
    row = jobs.patch(attempt, ["SUBMITTED"], kernel=version, input_dataset="owner/input")
    monkeypatch.setenv("KAGGLE_USERNAME", "owner")
    actions = []
    api = SimpleNamespace(kernels_status=lambda v: SimpleNamespace(status=SimpleNamespace(name=confirmed)),
                          kernels_delete=lambda s, no_confirm: actions.append(("delete", s)))
    def push(_jobs, _api, _task, _attempt, dataset, revision):
        assert dataset == row["input_dataset"] and revision == 1
        actions.append(("push", revision))
        return slug + "-r1/1"
    monkeypatch.setattr(orchestrate, "submit_notebook", push)
    new = orchestrate.replace_queued(jobs, api, "perception", attempt, row)
    assert actions == ([("delete", slug), ("push", 1)] if replacements else [])
    assert jobs.get()["kernel"] == new


def test_queued_replacement_recovers_when_kaggle_hides_missing_revision(monkeypatch):
    hub = MemoryHub()
    jobs = Jobs(hub, "queue-recovery")
    jobs.create({"id": 7})
    attempt = jobs.reserve("perception")
    slug = "owner/dub-perception-" + attempt[:12]
    version = slug + "/1"
    row = jobs.patch(attempt, ["SUBMITTED"], kernel=version, input_dataset="owner/input",
                     replacing_queued=True)
    monkeypatch.setenv("KAGGLE_USERNAME", "owner")
    actions = []

    def status(kernel):
        if kernel == slug + "-r1/1":
            raise ValueError("Cannot access kernel (Permission 'kernels.get' was denied)")
        assert kernel == version
        return SimpleNamespace(status=SimpleNamespace(name="QUEUED"))

    api = SimpleNamespace(kernels_status=status,
                          kernels_delete=lambda name, no_confirm: actions.append(("delete", name)))

    def push(_jobs, _api, _task, _attempt, dataset, revision):
        assert dataset == "owner/input" and revision == 1
        actions.append(("push", revision))
        return slug + "-r1/1"

    monkeypatch.setattr(orchestrate, "submit_notebook", push)
    new = orchestrate.replace_queued(jobs, api, "perception", attempt, row)
    assert new == slug + "-r1/1"
    assert actions == [("delete", slug), ("push", 1)]
    assert jobs.get()["replacing_queued"] is False


def test_monitor_resubmits_queued_versions_without_sleep(monkeypatch):
    jobs = Jobs(MemoryHub(), "queue-test")
    jobs.create({"id": 7}, stop_after_perception=True)
    attempt = jobs.reserve("perception")
    base = "owner/dub-perception-" + attempt[:12]
    jobs.patch(attempt, ["SUBMITTED"], kernel=base + "/1", input_dataset="owner/input")
    # The third submission starts during the final check before deletion.
    states = iter(["QUEUED"] * 5 + ["RUNNING", "RUNNING", "COMPLETE"])
    removed, submissions, sleeps = [], [], []
    def status(version):
        assert version == jobs.get()["kernel"]
        return SimpleNamespace(status=SimpleNamespace(name=next(states)))
    def submit(_jobs, _api, _task, _attempt, dataset, revision):
        assert dataset == "owner/input"
        submissions.append(revision)
        return f"{base}-r{revision}/1"
    api = SimpleNamespace(kernels_status=status,
                          kernels_delete=lambda slug, no_confirm: removed.append(slug))
    monkeypatch.setenv("KAGGLE_USERNAME", "owner")
    monkeypatch.setattr(orchestrate, "submit_notebook", submit)
    monkeypatch.setattr(orchestrate.time, "sleep", lambda _: sleeps.append(jobs.get()["status"]))
    monkeypatch.setattr(orchestrate, "cleanup_input", lambda *args: None)
    monkeypatch.setattr(orchestrate, "publish_outputs", lambda *args: {})
    monkeypatch.setattr(orchestrate, "notify", lambda *args: None)
    orchestrate.wait_kernel(jobs, api, base + "/1", "perception", attempt)
    assert submissions == [1, 2] and removed == [base, base + "-r1"]
    assert sleeps == ["RUNNING"] and jobs.get()["status"] == "PERCEPTION_COMPLETED"


def test_voice_clusters_join_repeated_turns_and_preserve_short_cameo(tmp_path, monkeypatch):
    from perception.run_perception import build_references

    monkeypatch.delenv("SPEAKER_SIMILARITY", raising=False)
    # The first and last embeddings have cosine similarity 0.4. The cameo is orthogonal.
    vectors = iter([[1, 0, 0], [0, 0, 1], [0.4, np.sqrt(0.84), 0]])
    rows = [dict(id=i, start=a, end=b, asr_logprob=-0.1)
            for i, (a, b) in enumerate([(0, 2), (2, 2.5), (2.5, 4)])]
    samples = np.repeat([0.2, -0.2, 0.1], [32000, 8000, 24000])
    sf.write(tmp_path / "vox.wav", samples, 16000)
    sf.write(tmp_path / "bg.wav", np.zeros(len(samples)), 16000)
    with sf.SoundFile(tmp_path / "vox.wav") as vox, sf.SoundFile(tmp_path / "bg.wav") as bg:
        refs = build_references(rows, vox, bg, tmp_path, lambda clip: np.array(next(vectors)))

    assert [r["voice_cluster"] for r in rows] == ["speaker_1", "speaker_2", "speaker_1"]
    assert refs["speaker_1"]["segment_ids"] == [0, 2]
    assert refs["speaker_1"]["source_seconds"] == 3.5 and not refs["speaker_1"]["padded"]
    main, sr = sf.read(tmp_path / refs["speaker_1"]["file"])
    assert sr == 16000
    np.testing.assert_allclose(main, np.r_[samples[:32000], samples[40000:]], atol=1/32768)
    assert refs["speaker_2"]["segment_ids"] == [1]
    assert refs["speaker_2"]["source_seconds"] == 0.5 and refs["speaker_2"]["padded"]
    cameo, sr = sf.read(tmp_path / refs["speaker_2"]["file"])
    assert sr == 16000 and len(cameo) == 48000 and not np.any(cameo[8000:])

    lone = [dict(rows[1])]
    with sf.SoundFile(tmp_path / "vox.wav") as vox, sf.SoundFile(tmp_path / "bg.wav") as bg:
        assert build_references([], vox, bg, tmp_path, None) == {}
        single = build_references(lone, vox, bg, tmp_path, lambda clip: np.ones(2))
    assert lone[0]["voice_cluster"] == "speaker_1" and single["speaker_1"]["segment_ids"] == [1]


def test_hardsub_events_corrections_and_hallucination_filtering():
    from perception import hardsub

    frames = [
        {"time": 1.0, "items": [
            {"text": "夏坤山", "score": 0.99, "box": [0.4, 0.2, 0.5, 0.4]},
            {"text": "我们夏氏集团", "score": 0.99, "box": [0.2, 0.72, 0.8, 0.78]},
            {"text": "（百度）网微剧备字（2026）第412924号", "score": 0.99, "box": [0.1, 0.94, 0.9, 0.98]},
        ]},
        {"time": 1.5, "items": [
            {"text": "我们夏氏集团", "score": 0.99, "box": [0.2, 0.72, 0.8, 0.78]},
        ]},
        {"time": 3.0, "items": [
            {"text": "不知道你的好", "score": 0.98, "box": [0.2, 0.72, 0.8, 0.78]},
        ]},
        {"time": 5.0, "items": [
            {"text": "菜擦洗了几遍", "score": 0.99, "box": [0.2, 0.72, 0.8, 0.78]},
        ]},
        {"time": 7.0, "items": [
            {"text": "我回去拿一下", "score": 0.99, "box": [0.2, 0.72, 0.8, 0.78]},
        ]},
        {"time": 9.0, "items": [
            {"text": "还用果蔬清洁剂", "score": 0.99, "box": [0.2, 0.72, 0.8, 0.78]},
        ]},
    ]
    events = hardsub.subtitle_events(frames)
    assert [e["text"] for e in events] == [
        "我们夏氏集团", "不知道你的好", "菜擦洗了几遍", "我回去拿一下", "还用果蔬清洁剂",
    ]
    rows = [
        {"id": 0, "start": 0.8, "end": 1.7, "asr": "我们下市集团"},
        {"id": 1, "start": 2.7, "end": 3.3, "asr": "我知道你的好"},
        {"id": 2, "start": 4.7, "end": 5.3, "asr": "菜洗了几遍"},
        {"id": 3, "start": 6.7, "end": 7.3, "asr": "我回去拿一下"},
        {"id": 4, "start": 7.3, "end": 7.42, "asr": "我回去拿一下"},
        {"id": 5, "start": 7.42, "end": 7.84, "asr": "中文字幕志愿者 李宗盛"},
        {"id": 6, "start": 8.7, "end": 9.4, "asr": "还用果蔬腥鲜剂"},
    ]
    turns = [
        {"start": 0.8, "end": 1.7, "speaker_id": "speaker_1"},
        {"start": 2.7, "end": 3.3, "speaker_id": "speaker_1"},
        {"start": 4.7, "end": 5.3, "speaker_id": "speaker_2"},
        {"start": 6.7, "end": 7.3, "speaker_id": "speaker_1"},
        {"start": 8.7, "end": 9.4, "speaker_id": "speaker_1"},
    ]
    refined = hardsub.refine(rows, events, turns)
    assert [(r["id"], r["asr"]) for r in refined] == [
        (0, "我们夏氏集团"),
        (1, "不知道你的好"),
        (2, "菜擦洗了几遍"),
        (3, "我回去拿一下"),
        (4, "还用果蔬清洁剂"),
    ]
    assert refined[0]["asr_raw"] == "我们下市集团"
    assert refined[2]["asr_raw"] == "菜洗了几遍"


def test_diarization_coalesces_boundary_jitter_single_word():
    from perception.diarization import split_rows

    turns = [
        (37.088, 39.923, "speaker_1"),
        (39.923, 40.852, "speaker_2"),
        (96.033, 97.298, "speaker_3"),
        (97.450, 97.805, "speaker_1"),
    ]
    rows = [
        {
            "asr_logprob": -0.1,
            "words": [
                {"start": 39.79, "end": 40.03, "text": "菜"},
                {"start": 40.03, "end": 40.75, "text": "洗了几遍"},
            ],
        },
        {
            "asr_logprob": -0.1,
            "words": [
                {"start": 96.03, "end": 97.33, "text": "真的很感激你啊"},
                {"start": 97.33, "end": 97.67, "text": "不用"},
            ],
        },
    ]
    cues = split_rows(rows, turns)
    assert [(c["speaker_id"], c["asr"]) for c in cues] == [
        ("speaker_2", "菜洗了几遍"),
        ("speaker_3", "真的很感激你啊"),
        ("speaker_1", "不用"),
    ]


def test_perception_cache_hit_skips_prefetch_and_keeps_slug(tmp_path, monkeypatch):
    slug = install_task.runtime_cache_slug()
    assert slug == "dub-cp311-sites-9559f3c1cb70"
    cache_dir = tmp_path / slug
    cache_dir.mkdir()
    (cache_dir / "perception.bin").write_bytes(b"p")
    (cache_dir / "paddle.bin").write_bytes(b"d")

    orig_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: iter([cache_dir / "perception.bin"]) if str(self) == "/kaggle/input" else orig_glob(self, pattern),
    )
    monkeypatch.setenv("PERCEPTION_RUNTIME_DATASET", "tester/" + slug)
    monkeypatch.delenv("PADDLE_PYTHON", raising=False)
    monkeypatch.setattr(install_task.shutil, "which", lambda name: "/usr/bin/" + name)

    restored, commands = [], []
    monkeypatch.setattr(install_task, "restore_site", lambda name, *a: restored.append(name))
    monkeypatch.setattr(install_task.subprocess, "run", lambda args, **kw: commands.append(list(map(str, args))) or SimpleNamespace(returncode=0))
    monkeypatch.setattr(install_task, "torch_runtime_info", lambda *a, **k: pytest.fail("Should skip system torch probe on cache hit"))

    install_task.prepare_perception(tmp_path / "runtime")
    assert sorted(restored) == ["paddle", "perception"]
    assert not any("huggingface-hub" in " ".join(cmd) for cmd in commands)
    assert sum(cmd[:4] == ["/usr/bin/uv", "python", "install", "3.11"] for cmd in commands) == 1


def test_submit_retries_429_and_replace_recovers_deleted_kernel(monkeypatch):
    from requests.exceptions import HTTPError

    jobs = Jobs(MemoryHub(), "retry-429-test")
    jobs.create({"id": 9}, stop_after_perception=True)
    attempt = jobs.reserve("perception")
    base = "owner/dub-perception-" + attempt[:12]
    row = jobs.patch(
        attempt,
        ["SUBMITTED"],
        kernel=base + "/1",
        input_dataset="owner/input",
        replacing_queued=True,
    )
    monkeypatch.setenv("KAGGLE_USERNAME", "owner")

    sleeps, pushes = [], []
    def fake_push(*args, **kwargs):
        pushes.append(1)
        if len(pushes) == 1:
            resp = SimpleNamespace(status_code=429, headers={"Retry-After": "2"})
            raise HTTPError("429 Too Many Requests", response=resp)
        return SimpleNamespace(error=None, version_number=1)

    def missing_status(version):
        raise ValueError(f"Cannot access kernel {version}: kernels.get 403")

    api = SimpleNamespace(kernels_status=missing_status, kernels_push=fake_push)
    monkeypatch.setattr(orchestrate.time, "sleep", sleeps.append)

    new = orchestrate.replace_queued(jobs, api, "perception", attempt, row)
    assert new == f"{base}-r1/1"
    assert len(pushes) == 2
    assert sleeps == [15]
    assert jobs.get()["replacing_queued"] is False
    assert jobs.get()["submission"] == 1


def test_monitor_continuously_replaces_queued_versions_past_three_submissions(monkeypatch):
    jobs = Jobs(MemoryHub(), "queue-continuous-test")
    jobs.create({"id": 10}, stop_after_perception=True)
    attempt = jobs.reserve("perception")
    base = f"owner/dub-perception-{attempt[:12]}"
    version = f"{base}-r3/1"
    jobs.patch(attempt, ["SUBMITTED"], kernel=version, input_dataset="owner/input", submission=3)
    states = iter(["QUEUED", "QUEUED", "QUEUED", "QUEUED", "RUNNING", "COMPLETE"])
    removed, submissions, sleeps = [], [], []
    api = SimpleNamespace(
        kernels_status=lambda v: SimpleNamespace(status=SimpleNamespace(name=next(states))),
        kernels_delete=lambda slug, no_confirm: removed.append(slug),
    )

    def submit(_jobs, _api, _task, _attempt, dataset, revision):
        assert dataset == "owner/input"
        submissions.append(revision)
        return f"{base}-r{revision}/1"

    monkeypatch.setenv("KAGGLE_USERNAME", "owner")
    monkeypatch.setattr(orchestrate, "submit_notebook", submit)
    monkeypatch.setattr(orchestrate.time, "sleep", lambda seconds: sleeps.append((seconds, jobs.get()["status"])))
    monkeypatch.setattr(orchestrate, "cleanup_input", lambda *args: None)
    monkeypatch.setattr(orchestrate, "publish_outputs", lambda *args: {})
    monkeypatch.setattr(orchestrate, "notify", lambda *args: None)
    orchestrate.wait_kernel(jobs, api, version, "perception", attempt)
    assert submissions == [4, 5]
    assert removed == [f"{base}-r3", f"{base}-r4"]
    assert sleeps == [(10, "RUNNING")]
    assert jobs.get()["kernel"] == f"{base}-r5/1"
    assert jobs.get()["status"] == "PERCEPTION_COMPLETED"


def test_hardsub_filters_noise_and_fixes_low_support_homophones():
    from perception.hardsub import LICENSE, correct

    row1 = {"id": 18, "start": 47.31, "end": 48.55, "asr": "跟我这带带酒"}
    events1 = [
        {"start": 47.25, "end": 48.75, "text": "跟我这待太久", "score": 0.994},
        {"start": 47.75, "end": 48.25, "text": "bbb", "score": 0.99},
    ]
    fixed1, sup1 = correct(row1, events1)
    assert fixed1["asr"] == "跟我这待太久"
    assert sup1 == 0.5

    row2 = {"id": 36, "start": 85.71, "end": 87.39, "asr": "下市靠路市撑腰"}
    events2 = [{"start": 85.75, "end": 87.25, "text": "夏氏靠陆氏撑腰", "score": 0.994}]
    fixed2, sup2 = correct(row2, events2)
    assert fixed2["asr"] == "夏氏靠陆氏撑腰"
    assert sup2 == 0.429

    assert LICENSE.search("（百度）网盘高德字（2026）第412374号")


def test_remove_dialogue_subtitles_drops_lower_subtitle_character_leak():
    from perception.run_perception import remove_dialogue_subtitles

    items = [
        {"kind": "character", "text": "夏坤山", "face_id": "face_11"},
        {"kind": "character", "text": "夏明瑶父亲", "face_id": "face_11"},
        {"kind": "character", "text": "炎辰", "face_id": "face_11"},
    ]
    ocr_frames = [
        {"items": [
            {"text": "夏坤山", "score": 0.99, "box": [0.1, 0.25, 0.3, 0.32]},
            {"text": "夏明瑶父亲", "score": 0.99, "box": [0.26, 0.41, 0.31, 0.61]},
            {"text": "炎辰", "score": 0.99, "box": [0.4, 0.64, 0.6, 0.68]},
        ]}
    ]
    assert remove_dialogue_subtitles(items, ocr_frames, near_speech=True) == items[:2]


def test_ask_vision_scene_only_returns_emotion_and_action(tmp_path):
    from PIL import Image
    from perception import run_perception

    img = str(tmp_path / "frame.jpg")
    Image.new("RGB", (64, 64), (10, 20, 30)).save(img)
    seen = {}

    def ask_batch(system, prompts, tokens):
        seen["system"] = system
        seen["tokens"] = tokens
        seen["prompts"] = [text for text, _ in prompts]
        return [json.dumps({"emotion": "serious", "action": "looking down"})]

    fake_model = SimpleNamespace(ask_batch=ask_batch)
    result = run_perception._ask_vision([img], {img: [{"face_id": "face_1"}]}, fake_model, scene_only=True)
    assert seen["system"] == run_perception.SCENE_PROMPT
    assert seen["tokens"] == 36
    assert seen["prompts"] == ["{}"]
    assert result[img] == {"face_id": None, "screen_text": [], "emotion": "serious", "action": "looking down"}


def test_submit_notebook_waits_briefly_for_kaggle_startup_transition(monkeypatch):
    jobs = Jobs(MemoryHub(), "startup-wait-test")
    attempt = "abcdef0123456789"
    monkeypatch.setenv("KAGGLE_USERNAME", "owner")
    states = iter(["QUEUED", "QUEUED", "RUNNING"])
    sleeps = []
    api = SimpleNamespace(
        kernels_push=lambda *a, **kw: SimpleNamespace(error=None, version_number=1),
        kernels_status=lambda v: SimpleNamespace(status=SimpleNamespace(name=next(states))),
    )
    monkeypatch.setattr(orchestrate.time, "sleep", sleeps.append)
    version = orchestrate.submit_notebook(jobs, api, "perception", attempt, "owner/input")
    assert version == f"owner/dub-perception-{attempt[:12]}/1"
    assert sleeps == [2, 2]


def test_hardsub_deletes_single_cjk_stutter_without_dropping_leading_word():
    from perception.hardsub import correct

    stutter_row = {"id": 15, "start": 41.29, "end": 43.55, "asr": "还用果树津洁剂剂浸泡了十五分钟"}
    stutter_events = [
        {"start": 41.25, "end": 42.75, "text": "还用果蔬清洁剂", "score": 0.99},
        {"start": 42.75, "end": 43.75, "text": "浸泡了十五分钟", "score": 0.99},
    ]
    fixed, support = correct(stutter_row, stutter_events)
    assert fixed["asr"] == "还用果蔬清洁剂浸泡了十五分钟"
    assert support == 0.8

    leading_row = {"id": 38, "start": 88.71, "end": 90.89, "asr": "二也是对民谣的一种考验吧"}
    leading_events = [{"start": 88.75, "end": 90.75, "text": "也是对明瑶的一种考验吧", "score": 0.99}]
    fixed_leading, _ = correct(leading_row, leading_events)
    assert fixed_leading["asr"] == "二也是对明瑶的一种考验吧"


def test_license_and_remove_dialogue_subtitles_filter_metadata():
    from perception.hardsub import LICENSE
    from perception.run_perception import remove_dialogue_subtitles

    assert LICENSE.search("（百度）网微剧备案（2026）第12345号")
    assert LICENSE.search("百度）风微剧备字")
    assert LICENSE.search("（百度网得剧照（2026）35412574号")
    assert not LICENSE.search("风暴逼近了")

    items = [
        {"kind": "narration", "text": "夏氏用餐区"},
        {"kind": "narration", "text": "（百度）网微剧备案（2026）第12345号"},
        {"kind": "narration", "text": "百度）风微剧备字"},
        {"kind": "narration", "text": "（日期：2020年1月21日20:24）"},
        {"kind": "narration", "text": "二十分钟前"},
        {"kind": "narration", "text": "风暴逼近了"},
    ]
    kept = remove_dialogue_subtitles(items, [], near_speech=False)
    assert kept == [items[0], items[4], items[5]]

    english_leak = [
        {"kind": "narration", "text": "Three men sit at a table, engaged in conversation."},
        {"kind": "narration", "text": "二十分钟前"},
    ]
    assert remove_dialogue_subtitles(english_leak, [], near_speech=False, lang="zh") == [english_leak[1]]


def test_ask_vision_card_mode_uses_672px_and_160_tokens(tmp_path):
    from PIL import Image
    from perception import run_perception

    img = str(tmp_path / "card.jpg")
    Image.new("RGB", (540, 960), (10, 20, 30)).save(img)
    seen = {}

    def ask_batch(system, prompts, tokens):
        seen["system"] = system
        seen["tokens"] = tokens
        seen["image_size"] = prompts[0][1][0].size
        return [json.dumps({"emotion": "serious", "action": "standing", "screen_text": []})]

    fake_model = SimpleNamespace(ask_batch=ask_batch)
    run_perception._ask_vision([img], {img: []}, fake_model, scene_only=False)
    assert seen["system"] == run_perception.VISION_PROMPT
    assert seen["tokens"] == 160
    assert max(seen["image_size"]) == 672


def test_prepare_perception_skips_noexec_shm(tmp_path, monkeypatch):
    slug = install_task.runtime_cache_slug()
    cache_dir = tmp_path / slug
    cache_dir.mkdir()
    (cache_dir / "perception.bin").write_bytes(b"p" * 1024)
    (cache_dir / "paddle.bin").write_bytes(b"d" * 1024)

    orig_glob = Path.glob
    monkeypatch.setattr(
        Path,
        "glob",
        lambda self, pattern: iter([cache_dir / "perception.bin"]) if str(self) == "/kaggle/input" else orig_glob(self, pattern),
    )
    monkeypatch.setenv("PERCEPTION_RUNTIME_DATASET", "tester/" + slug)
    monkeypatch.setenv("PADDLE_PYTHON", "/usr/bin/python3")
    monkeypatch.setattr(install_task.shutil, "which", lambda name: "/usr/bin/" + name)
    monkeypatch.setattr(install_task.shutil, "disk_usage", lambda p: SimpleNamespace(free=14 * 1024**3))
    monkeypatch.setattr(install_task.os, "statvfs", lambda p: SimpleNamespace(f_flag=getattr(install_task.os, "ST_NOEXEC", 8)))
    monkeypatch.setattr(install_task, "restore_site", lambda *a: None)
    monkeypatch.setattr(install_task.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=0))
    install_task.prepare_perception(tmp_path / "runtime")
    assert install_task._SHM_PLAN == set()


