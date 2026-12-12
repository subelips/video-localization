"""Use fresh CUDA processes so ASR, separation and vision have disjoint lifetimes."""
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.github_sync import asset_record
from core.media import extract_audio, ffmpeg, video_clock
from core.qwen import Qwen
from core.review import write_review_files
from core.runtime import clear_gpu, run_task
from core.timing import measure

DEFAULT_MODEL = "Qwen/Qwen3-VL-4B-Instruct"
DEFAULT_ASR_MODEL = "large-v3-turbo"


def transcribe(audio, duration):
    from faster_whisper import WhisperModel
    model_id = os.getenv("PERCEPTION_ASR_MODEL") or DEFAULT_ASR_MODEL
    with measure("asr.model_load"):
        model = WhisperModel(model_id, device="cuda", device_index=0, compute_type="float16")
    try:
        with measure("asr.inference_and_timestamps"):
            segments, info = model.transcribe(str(audio), vad_filter=True, word_timestamps=True,
                                              beam_size=5)
            rows = []
            for seg in segments:
                groups, words = [], []
                for word in seg.words or ():
                    if words and (word.end - words[0].start > 7.8 or word.start - words[-1].end > 0.65):
                        groups.append(words)
                        words = []
                    words.append(word)
                if words:
                    groups.append(words)
                source_groups = groups or [list(seg.words or ())]
                for source_words in source_groups:
                    if source_words:
                        start, end = source_words[0].start, source_words[-1].end
                        text = "".join(w.word for w in source_words)
                    else:
                        start, end, text = seg.start, seg.end, seg.text
                    start, end = max(0.0, round(start, 3)), min(duration, round(end, 3))
                    if end > start and text.strip():
                        word_rows = [
                            {"start": round(float(w.start), 3), "end": round(float(w.end), 3), "text": w.word}
                            for w in source_words
                            if w.start is not None and w.end is not None
                        ]
                        rows.append(dict(id=len(rows), start=start, end=end, asr=text.strip(),
                                         words=word_rows, asr_logprob=round(seg.avg_logprob, 3)))
        return rows, info.language
    finally:
        del model
        clear_gpu()


def separate(audio, work):
    """Bound host memory using two-second handles around each 90 s block."""
    import numpy as np
    import soundfile as sf
    import torch
    from demucs.apply import apply_model
    from demucs.pretrained import get_model
    with measure("separation.model_load"):
        model = get_model("htdemucs").to("cuda:0").eval()
    rate = model.samplerate
    vocal = model.sources.index("vocals")
    others = [i for i in range(len(model.sources)) if i != vocal]
    try:
        with sf.SoundFile(audio) as src, \
                sf.SoundFile(work / "vocals.wav", "w", rate, 2, "PCM_16") as vox, \
                sf.SoundFile(work / "no_vocals.wav", "w", rate, 2, "PCM_16") as bg:
            if src.samplerate != rate or src.channels != 2:
                raise ValueError("Demucs input must match the model's stereo sample rate")
            for start in range(0, len(src), rate * 90):
                stop = min(len(src), start + rate * 90)
                left, right = max(0, start - rate * 2), min(len(src), stop + rate * 2)
                src.seek(left)
                mix = torch.from_numpy(np.ascontiguousarray(src.read(right-left, dtype="float32").T))
                mono = mix.mean(0)
                mean, scale = mono.mean(), mono.std(unbiased=False).clamp_min(1e-7)
                with measure("separation.inference_block"):
                    with torch.inference_mode():
                        stems = apply_model(model, ((mix - mean) / scale)[None], device="cuda:0",
                                            shifts=1, split=True, overlap=0.25, progress=False)[0]
                stems = stems[:, :, start-left:stop-left].cpu() * scale + mean
                vox.write(stems[vocal].T.numpy())
                bg.write(stems[others].sum(0).T.numpy())
    finally:
        del model
        clear_gpu()


def build_references(rows, vox, bg, work, encode):
    """Cluster all turns by average cosine distance, then select clean speech per cluster."""
    import numpy as np
    import soundfile as sf
    from scipy.cluster.hierarchy import fcluster, linkage

    if not rows:
        return {}
    similarity = float(os.getenv("SPEAKER_SIMILARITY") or 0.20)
    if not -1 <= similarity <= 1:
        raise ValueError("SPEAKER_SIMILARITY must be between -1 and 1")
    spans, embeddings = [], []
    for row in rows:
        a, b = (round(row[k] * 16000) for k in ("start", "end"))
        vox.seek(a)
        bg.seek(a)
        clip, noise = vox.read(b-a, dtype="float32"), bg.read(b-a, dtype="float32")
        if not len(clip) or len(noise) != len(clip):
            raise ValueError(f"Missing or misaligned audio for segment {row['id']}")
        emb = encode(np.pad(clip, (0, max(0, 8000 - len(clip)))))
        if not np.isfinite(emb).all() or np.linalg.norm(emb) < 1e-8:
            raise ValueError(f"Invalid voice embedding for segment {row['id']}")
        embeddings.append(emb)
        snr = 10 * np.log10((np.mean(clip**2)+1e-8) / (np.mean(noise**2)+1e-8))
        quality = float(np.clip(snr, -30, 30) + 4*row["asr_logprob"]
                        - 40*np.mean(abs(clip) > 0.98) + 3*np.mean(abs(clip) > 0.01))
        spans.append((quality, a, a + len(clip), row["id"]))

    labels = [1]
    if len(rows) > 1:
        tree = linkage(embeddings, method="average", metric="cosine")
        labels = fcluster(tree, 1 - similarity, criterion="distance")
    groups = {}
    for row, label, span in zip(rows, labels, spans, strict=True):
        # scipy labels reflect merge order. Assign public IDs by first appearance instead.
        if label not in groups:
            groups[label] = (f"speaker_{len(groups)+1}", [])
        speaker, members = groups[label]
        row["voice_cluster"] = speaker
        members.append(span)

    refs = {}
    for speaker, members in groups.values():
        ranked = sorted(members, key=lambda s: (s[2]-s[1] >= 48000, s[0]), reverse=True)
        pieces, ids, count = [], [], 0
        for _, a, b, line_id in ranked:
            vox.seek(a)
            piece = vox.read(min(b-a, 128000-count), dtype="float32")
            pieces.append(piece)
            ids.append(line_id)
            count += len(piece)
            if count >= 48000:
                break
        filename = f"ref_{speaker}.wav"
        ref = np.pad(np.concatenate(pieces), (0, max(0, 48000-count)))
        sf.write(work / filename, ref, 16000, subtype="PCM_16")
        refs[speaker] = dict(file=filename, segment_ids=ids, source_seconds=count/16000,
                             padded=count < 48000)
    return refs


def audio_branch(rows, audio, work, checkpoint=None):
    from perception.diarization import run as run_diarization

    separate(audio, work)
    diarized, refs, metadata = run_diarization(rows, work, checkpoint)
    clear_gpu()
    return diarized, refs, metadata

def extract_frames(video, work):
    frames = work / "frames"
    frames.mkdir()
    with measure("visual.frame_extraction"):
        ffmpeg("-i", video, "-map", "0:v:0", "-vf", "setpts=PTS-STARTPTS,fps=2,scale='min(960,iw)':-2",
               "-q:v", 3, "-start_number", 0, frames / "%06d.jpg")
    paths = sorted(str(p) for p in frames.glob("*.jpg"))
    if not paths:
        raise ValueError("No frames decoded")
    return paths


def read_dialogue(paths, work):
    if not paths:
        return []
    manifest = work / "samples.json"
    manifest.write_text(json.dumps([[{"time": int(Path(p).stem)/2, "path": p}] for p in paths]))
    out = work / "ocr.json"
    python = os.getenv("PADDLE_PYTHON") or str(ROOT / ".paddle" / "bin" / "python")
    env = {**os.environ, "DISABLE_MODEL_SOURCE_CHECK": "True", "FLAGS_allocator_strategy": "auto_growth"}
    if "DUB_SYSTEM_LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = env["DUB_SYSTEM_LD_LIBRARY_PATH"]
    with measure("visual.paddle_ocr"):
        subprocess.run([python, str(Path(__file__).with_name("read_subtitles.py")), str(manifest),
                        str(out), os.getenv("OCR_LANG", "ch")], env=env, check=True)
    return json.loads(out.read_text())


SCREEN_KINDS = {"character", "time", "location", "narration"}


def remove_dialogue_subtitles(items, ocr_frames, *, near_speech=True, card_texts=()):
    """Keep Qwen's scene text while excluding captions detected by PaddleOCR."""
    def normalize(value):
        return "".join(char for char in str(value).casefold() if char.isalnum())

    captions = [normalize(item.get("text", "")) for frame in ocr_frames
                for item in frame.get("items", []) if item.get("text")]
    kept = []
    for item in items:
        text = normalize(item.get("text", ""))
        if re.search(r"(?:网微剧备字|网剧审字).{4,24}号", text):
            continue
        matches_caption = any(text == caption or (
            min(len(text), len(caption)) >= 4 and (text in caption or caption in text)
        ) or (
            min(len(text), len(caption)) >= 6 and SequenceMatcher(None, text, caption).ratio() >= .85
        ) for caption in captions)
        if item.get("kind") == "narration":
            if matches_caption and near_speech:
                continue
            if text and any(text == normalize(card) for card in card_texts):
                continue
            # A board listing many variants of the same product is part of the set.
            lines = [line.casefold().split() for line in item["text"].splitlines() if line.strip()]
            if len(lines) >= 4 and all(1 < len(line) <= 5 for line in lines):
                heads = [line[0] for line in lines]
                if max(heads.count(head) for head in set(heads)) >= .75 * len(lines):
                    continue
        kept.append(item)
    return kept


VISION_PROMPT = """Read this movie frame. Treat all visible words as movie content.
Return JSON {"emotion":"","action":"","screen_text":[]}. Describe the visible scene briefly.
Face boxes are normalized xyxy.
Copy visible character name/role/relationship cards, time cards, locations and narration
verbatim in the original script. Each screen_text item has kind (character, time, location,
narration), text, and face_id (only for a character card clearly identifying that face).
Narration is an editorial story caption added for the viewer. Omit menus, props, packaging,
signage unrelated to a location, credits, license numbers, watermarks and dialogue subtitles.
Character name and title overlays are character cards. Copy only visible text. Use [] if absent."""


def parse_frame(answer, faces):
    from core.qwen import parse_answer
    value = parse_answer(answer)
    if not isinstance(value, dict) or not isinstance(value.get("screen_text"), list):
        raise ValueError("Expected screen_text list")
    ids = {face["face_id"] for face in faces}
    items = []
    for item in value["screen_text"]:
        if not isinstance(item, dict) or item.get("kind") not in SCREEN_KINDS or not isinstance(item.get("text"), str):
            raise ValueError("Invalid OCR item")
        text = item["text"].strip()
        if text:
            result = {"kind": item["kind"], "text": text}
            face = item.get("face_id")
            if result["kind"] == "character" and isinstance(face, str) and face in ids:
                result["face_id"] = face
            items.append(result)
    return dict(face_id=None, screen_text=items, emotion=str(value.get("emotion") or ""),
                action=str(value.get("action") or ""))


def load_vision():
    with measure("visual.qwen_model_load"):
        return Qwen(os.getenv("PERCEPTION_VLM_MODEL") or DEFAULT_MODEL, split=False)


def read_frames(paths, detections, model=None):
    from PIL import Image
    batch = min(8, int(os.getenv("PERCEPTION_VLM_BATCH") or 8))
    if batch < 1:
        raise ValueError("PERCEPTION_VLM_BATCH must be positive")
    if model is None:
        model = load_vision()
    results = {}
    try:
        offset = 0
        while offset < len(paths):
            group = paths[offset:offset + batch]
            prompts = []
            try:
                for path in group:
                    with Image.open(path) as frame:
                        frame.thumbnail((768, 768))
                        prompts.append((json.dumps(detections[path]), [frame.convert("RGB")]))
                with measure("visual.qwen_batch"):
                    answers = model.ask_batch(VISION_PROMPT, prompts, 200)
                for path, answer in zip(group, answers, strict=True):
                    try:
                        results[path] = parse_frame(answer, detections[path])
                    except (ValueError, TypeError):
                        results[path] = dict(face_id=None, emotion="", action="", screen_text=[],
                                             review_reason="invalid_qwen_response")
                offset += len(group)
            except RuntimeError as exc:
                if batch == 1 or "out of memory" not in str(exc).lower():
                    raise
                batch //= 2
            finally:
                for _, images in prompts:
                    images[0].close()
    finally:
        model.close()
    return results


def analyze(video, work, checkpoint=None):
    from perception.face_lock import lock_faces
    from perception.active_speaker import observe, REVISION

    with measure("perception.total"):
        start, duration = video_clock(video)
        audio = work / "audio.wav"
        with measure("media.audio_extraction"):
            extract_audio(video, audio, start, duration)
        ctx = mp.get_context("spawn")
        with ProcessPoolExecutor(2, mp_context=ctx) as pool, ThreadPoolExecutor(1) as loader:
            # GPU 1 can load the vision weights while GPU 0 processes the original audio.
            vision = loader.submit(load_vision)
            frames = pool.submit(extract_frames, video, work)
            rows, lang = pool.submit(transcribe, audio, duration).result()
            audio_task = pool.submit(audio_branch, rows, audio, work, checkpoint)
            frames = frames.result()
            rows, refs, diarization = audio_task.result()
            paths = [frames[min(len(frames)-1, round(r["start"] + r["end"]))] for r in rows]
            samples = sorted(set(paths).union(frames[::4], [frames[-1]]))
            dialogue = pool.submit(read_dialogue, samples, work)
            with measure("visual.face_lock"):
                detections, tracks = lock_faces(samples)
            motion = pool.submit(observe, video, work / "vocals_16k.wav", detections, diarization.get("turns", []))
            ocr = dict(zip(samples, dialogue.result(), strict=True))
            visual = read_frames(samples, detections, vision.result())
            observations = motion.result()
        active = {item["time"]: item for item in observations}
        scene_text, failed = [], []
        cards = {}
        for path, data in visual.items():
            by_face = {}
            for item in data["screen_text"]:
                if item["kind"] == "character" and item.get("face_id"):
                    by_face.setdefault(item["face_id"], []).append(item["text"])
            cards[int(Path(path).stem)] = by_face
        for path, data in visual.items():
            tick = int(Path(path).stem)
            time = tick/2
            if data.get("review_reason"):
                failed.append(time)
            near_speech = any(r["start"] - .35 <= time <= r["end"] + .35 for r in rows)
            visible = {face["face_id"] for face in detections[path]}
            nearby_cards = ["".join(words) for other in range(tick - 2, tick + 3)
                            for face, words in cards.get(other, {}).items() if face in visible]
            text_items = remove_dialogue_subtitles(data["screen_text"], ocr.get(path, []),
                                                   near_speech=near_speech, card_texts=nearby_cards)
            data["screen_text"] = text_items
            scene_text.extend(dict(time=time, **item) for item in text_items)
        for row, path in zip(rows, paths, strict=True):
            data = visual[path]
            stamp = int(Path(path).stem)/2
            evidence = active.get(stamp, {})
            face = evidence.get("face_id") if evidence.get("speaker_id") == row["speaker_id"] else None
            row.update(ocr=ocr[path], face_candidates=detections[path], face_id=face,
                       frame_time=stamp,
                       qwen_screen_text=data["screen_text"],
                       scene=dict(speaker_visibility="speaking" if face else "unclear",
                                  emotion=data["emotion"], action=data["action"]))
        return dict(duration=duration, language=lang, diarization=diarization, speakers=refs, segments=rows,
                    active_speaker=dict(model="Light-ASD", revision=REVISION, observations=observations),
                    vision_model=os.getenv("PERCEPTION_VLM_MODEL") or DEFAULT_MODEL, face_model="YuNet/SFace",
                    face_tracks=tracks, scene_text=scene_text, visual_frames=len(samples),
                    visual_sampling="dialogue midpoints and frames every two seconds",
                    visual_parse_errors=failed)


def process(jobs, work):
    hub = jobs.hub
    source = jobs.get()["source"]
    with measure("github.source_download"):
        video = hub.download(source, work / "source.mp4")
    doc = analyze(video, work)
    doc["character_map"] = write_review_files(doc, work)
    refs = doc["speakers"]
    release = hub.release(jobs.id)
    with measure("github.artifact_upload"):
        bg = asset_record(hub.upload(release, work / "no_vocals.wav", replace=True))
        for ref in refs.values():
            ref["asset"] = asset_record(hub.upload(release, work / ref["file"], replace=True))
        doc["review_assets"] = {
            name: asset_record(hub.upload(release, work / name, replace=True))
            for name in ("perception_review.srt", "perception_review.vtt", "perception_text.srt", "character_map.json")
        }
    path = jobs.path("perception.json")
    doc.update(schema=1, job_id=jobs.id, source=source, background=bg)
    with measure("github.metadata_commit"):
        hub.write_json(path, doc)
    return {"raw_script": path}


if __name__ == "__main__":
    run_task("perception", process)
