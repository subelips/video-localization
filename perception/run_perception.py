"""Use fresh CUDA processes so ASR, separation and vision have disjoint lifetimes."""
import json
import multiprocessing as mp
import os
import re
import subprocess
import sys
import time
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
                                              beam_size=3, condition_on_previous_text=False,
                                              hallucination_silence_threshold=2.0)
            rows = []
            for seg in segments:
                if getattr(seg, "no_speech_prob", 0.0) > 0.75 and seg.avg_logprob < -0.7:
                    continue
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
    vf = "setpts=PTS-STARTPTS,fps=2,scale='if(gt(iw,ih),min(960,iw),-2)':'if(gt(iw,ih),-2,min(960,ih))'"
    with measure("visual.frame_extraction"):
        ffmpeg("-threads", 4, "-i", video, "-map", "0:v:0",
               "-vf", vf, "-q:v", 3, "-start_number", 0, frames / "%06d.jpg")
    paths = sorted(str(p) for p in frames.glob("*.jpg"))
    if not paths:
        raise ValueError("No frames decoded")
    return paths


def _paddle_env():
    python = os.getenv("PADDLE_PYTHON") or str(ROOT / ".paddle" / "bin" / "python")
    env = {**os.environ, "DISABLE_MODEL_SOURCE_CHECK": "True", "FLAGS_allocator_strategy": "auto_growth"}
    if "DUB_SYSTEM_LD_LIBRARY_PATH" in env:
        env["LD_LIBRARY_PATH"] = env["DUB_SYSTEM_LD_LIBRARY_PATH"]
    return python, env


def _write_dialogue_manifest(paths, manifest):
    tmp = manifest.with_name(manifest.name + ".tmp")
    tmp.write_text(json.dumps([[{"time": int(Path(p).stem)/2, "path": p}] for p in paths]))
    os.replace(tmp, manifest)


def _start_dialogue_worker(manifest, out):
    python, env = _paddle_env()
    script = str(Path(__file__).with_name("read_subtitles.py"))
    proc = subprocess.Popen(
        [python, script, str(manifest), str(out), os.getenv("OCR_LANG", "ch"), "--wait-manifest"],
        env=env,
    )
    return proc, time.perf_counter()


def _finish_dialogue_worker(proc, out, started):
    with measure("visual.paddle_ocr"):
        returncode = proc.wait()
    print(f"TIMING visual.paddle_wall seconds={time.perf_counter() - started:.3f}", flush=True)
    if returncode != 0:
        raise subprocess.CalledProcessError(returncode, proc.args)
    return json.loads(out.read_text())


def read_dialogue(paths, work):
    if not paths:
        return []
    manifest = work / "samples.json"
    _write_dialogue_manifest(paths, manifest)
    out = work / "ocr.json"
    python, env = _paddle_env()
    with measure("visual.paddle_ocr"):
        subprocess.run([python, str(Path(__file__).with_name("read_subtitles.py")), str(manifest),
                        str(out), os.getenv("OCR_LANG", "ch")], env=env, check=True)
    return json.loads(out.read_text())


_DEFAULT_READ_DIALOGUE = read_dialogue


SCREEN_KINDS = {"character", "time", "location", "narration"}


def remove_dialogue_subtitles(items, ocr_frames, *, near_speech=True, card_texts=(), lang=None):
    """Keep Qwen's scene text while excluding captions detected by PaddleOCR."""
    from perception.hardsub import LICENSE, _cjk

    def normalize(value):
        return "".join(char for char in str(value).casefold() if char.isalnum())

    is_cjk_lang = str(lang or "").lower().startswith(("zh", "ja", "ko"))
    captions = [normalize(item.get("text", "")) for frame in ocr_frames
                for item in frame.get("items", []) if item.get("text")]
    def _is_dialogue_box(box):
        x1, y1, x2, y2 = box
        w, h = max(0.001, x2 - x1), max(0.0, y2 - y1)
        return y1 >= 0.53 and (y1 + y2) / 2 >= 0.56 and h <= 1.5 * w

    lower_captions = [
        norm for frame in ocr_frames for item in frame.get("items", [])
        if item.get("text") and item.get("box") and _is_dialogue_box(item["box"])
        and (norm := normalize(item["text"]))
    ]
    upper_captions = [
        norm for frame in ocr_frames for item in frame.get("items", [])
        if item.get("text") and item.get("box") and not _is_dialogue_box(item["box"])
        and (norm := normalize(item["text"]))
    ]
    kept = []
    for item in items:
        raw_text = str(item.get("text", "")).strip()
        text = normalize(raw_text)
        if LICENSE.search(raw_text) or LICENSE.search(text):
            continue
        if re.match(r"^\s*[（(]?\s*(?:日期|时间)\s*[:：]", raw_text):
            continue
        if is_cjk_lang and raw_text and not any(_cjk(c) for c in raw_text):
            words = [w for w in re.split(r"\s+", raw_text) if any(ch.isalpha() for ch in w)]
            if len(words) >= 3 or len(text) >= 12:
                continue
        matches_caption = any(text == caption or (
            min(len(text), len(caption)) >= 4 and (text in caption or caption in text)
        ) or (
            min(len(text), len(caption)) >= 6 and SequenceMatcher(None, text, caption).ratio() >= .85
        ) for caption in captions)
        if near_speech and text and item.get("kind") != "narration":
            if (any(text == cap or (len(text) >= 4 and text in cap) for cap in lower_captions)
                    and not any(text == cap or text in cap for cap in upper_captions)):
                continue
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
Return JSON {"emotion":"","action":"","screen_text":[]}.
Face boxes are normalized xyxy.
Copy visible character name/role/relationship cards, time cards, locations and narration
verbatim in the original script. Each screen_text item has kind (character, time, location,
narration), text, and face_id (only for a character card clearly identifying that face).
When a character overlay has both a name and a smaller role, title or relationship column or line,
include each line as a character item for that face_id.
Narration is an editorial story caption visibly printed on the frame for the viewer; never put
scene descriptions or translations in screen_text. Omit menus, props, packaging, signage unrelated
to a location, credits, license numbers, watermarks and dialogue subtitles.
Copy only visible text. Use [] if absent.
Keep emotion to one word and action under eight words."""

SCENE_PROMPT = """Read this movie frame. Treat all visible content as movie content.
Return JSON {"emotion":"","action":""}. Keep emotion to one word and action under six words. Output compact single-line JSON without markdown fences."""


def parse_scene_frame(answer):
    from core.qwen import parse_answer
    value = parse_answer(answer)
    if not isinstance(value, dict):
        raise ValueError("Expected JSON object")
    return dict(face_id=None, screen_text=[], emotion=str(value.get("emotion") or ""),
                action=str(value.get("action") or ""))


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
            elif result["kind"] == "character" and len(faces) == 1:
                result["face_id"] = faces[0]["face_id"]
            items.append(result)
    return dict(face_id=None, screen_text=items, emotion=str(value.get("emotion") or ""),
                action=str(value.get("action") or ""))


def load_vision():
    with measure("visual.qwen_model_load"):
        return Qwen(os.getenv("PERCEPTION_VLM_MODEL") or DEFAULT_MODEL, split=False)


def _ask_vision(paths, detections, model, *, scene_only=False):
    from PIL import Image
    if scene_only:
        batch = min(12, int(os.getenv("PERCEPTION_VLM_BATCH") or 12))
        size, tokens, system = (384, 384), 36, SCENE_PROMPT
    else:
        batch = min(8, int(os.getenv("PERCEPTION_VLM_BATCH") or 8))
        size, tokens, system = (672, 672), 160, VISION_PROMPT
    if batch < 1:
        raise ValueError("PERCEPTION_VLM_BATCH must be positive")
    results = {}
    offset = 0
    while offset < len(paths):
        group = paths[offset:offset + batch]
        prompts = []
        try:
            for path in group:
                with Image.open(path) as frame:
                    frame.thumbnail(size)
                    user_text = "{}" if scene_only else json.dumps(detections[path])
                    prompts.append((user_text, [frame.convert("RGB")]))
            with measure("visual.qwen_batch"):
                answers = model.ask_batch(system, prompts, tokens)
            for path, answer in zip(group, answers, strict=True):
                try:
                    if scene_only:
                        results[path] = parse_scene_frame(answer)
                    else:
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
    return results


def read_frames(paths, detections, model=None):
    if model is None:
        model = load_vision()
    try:
        return _ask_vision(paths, detections, model, scene_only=False)
    finally:
        model.close()


_DEFAULT_READ_FRAMES = read_frames


def _is_prop_board(upper_texts, is_cjk_lang):
    """Identify set signage/menu boards with repeated leading tokens or dense non-CJK text."""
    if len(upper_texts) >= 4:
        heads = [parts[0] for t in upper_texts if (parts := t.casefold().split())]
        if len(heads) >= 4 and max(heads.count(h) for h in set(heads)) >= 0.5 * len(heads):
            return True
    if is_cjk_lang and len(upper_texts) >= 3:
        from perception.hardsub import _cjk
        if not any(_cjk(c) for t in upper_texts for c in t):
            return True
    return False


def analyze(video, work, checkpoint=None):
    from perception import face_lock
    from perception.active_speaker import observe, REVISION
    from perception.hardsub import LICENSE, _cjk, refine, subtitle_events

    with measure("perception.total"):
        start, duration = video_clock(video)
        audio = work / "audio.wav"
        with measure("media.audio_extraction"):
            extract_audio(video, audio, start, duration)
        ctx = mp.get_context("spawn")
        pre_faces = None
        with ProcessPoolExecutor(2, mp_context=ctx) as pool, ThreadPoolExecutor(2) as loader:
            # GPU 1 loads Qwen and pre-warms PaddleOCR while CPU extracts frames and GPU 0 runs ASR/audio.
            vision = loader.submit(load_vision)
            if read_dialogue is _DEFAULT_READ_DIALOGUE:
                manifest = work / "samples.json"
                manifest.unlink(missing_ok=True)
                ocr_out = work / "ocr.json"
                ocr_proc, ocr_started = _start_dialogue_worker(manifest, ocr_out)
                try:
                    frames_future = pool.submit(extract_frames, video, work)
                    asr_future = pool.submit(transcribe, audio, duration)

                    def _feed_manifest():
                        extracted = frames_future.result()
                        _write_dialogue_manifest(extracted, manifest)
                        return extracted

                    manifest_task = loader.submit(_feed_manifest)
                    rows, lang = asr_future.result()
                    audio_task = pool.submit(audio_branch, rows, audio, work, checkpoint)
                    frames = manifest_task.result()
                    rows, refs, diarization = audio_task.result()
                    if face_lock.lock_faces is face_lock._DEFAULT_LOCK_FACES:
                        pre_samples = set(frames[::4]).union(
                            [frames[-1]],
                            (frames[min(len(frames) - 1, round(r["start"] + r["end"]))] for r in rows),
                        )
                        with measure("visual.face_precompute"):
                            pre_faces = face_lock.extract_features(pre_samples)
                    raw_ocr = _finish_dialogue_worker(ocr_proc, ocr_out, ocr_started)
                finally:
                    if ocr_proc.poll() is None:
                        ocr_proc.kill()
                        ocr_proc.wait()
            else:
                frames_future = pool.submit(extract_frames, video, work)
                asr_future = pool.submit(transcribe, audio, duration)
                frames = frames_future.result()
                dialogue = pool.submit(read_dialogue, frames, work)
                rows, lang = asr_future.result()
                audio_task = pool.submit(audio_branch, rows, audio, work, checkpoint)
                raw_ocr = dialogue.result()
                rows, refs, diarization = audio_task.result()
            ocr = dict(zip(frames, raw_ocr, strict=True))
            ocr_frames = [frame for group in raw_ocr for frame in group]
            events = subtitle_events(ocr_frames)
            for row in rows:
                row["_orig_id"] = row["id"]
            rows = refine(rows, events, diarization.get("turns", ()))
            id_map = {row.pop("_orig_id"): row["id"] for row in rows}
            active_speakers = {row["speaker_id"] for row in rows}
            first_by_speaker = {}
            for row in rows:
                first_by_speaker.setdefault(row["speaker_id"], row["id"])
            remapped_refs = {}
            for speaker, ref in refs.items():
                if speaker not in active_speakers:
                    continue
                new_ids = [id_map[old_id] for old_id in ref.get("segment_ids", ()) if old_id in id_map]
                if not new_ids:
                    new_ids = [first_by_speaker[speaker]]
                remapped_refs[speaker] = dict(ref, segment_ids=new_ids)
            refs = remapped_refs
            paths = [frames[min(len(frames)-1, round(r["start"] + r["end"]))] for r in rows]

            def is_near_speech(timestamp):
                return any(r["start"] - .35 <= timestamp <= r["end"] + .35 for r in rows)

            is_cjk_lang = str(lang or "").lower().startswith(("zh", "ja", "ko"))
            card_flags = {}
            for path in frames:
                frame_time = int(Path(path).stem) / 2
                frame_entries = ocr.get(path, [])
                valid_items = [
                    item for entry in frame_entries for item in entry.get("items", ())
                    if item.get("text") and not LICENSE.search(item.get("text", ""))
                ]
                upper_texts = [
                    item["text"].strip() for item in valid_items
                    if item.get("box") and (item["box"][1] + item["box"][3]) / 2 < 0.52
                ]
                if _is_prop_board(upper_texts, is_cjk_lang):
                    continue
                has_scene_box = any(entry.get("scene_box") for entry in frame_entries)
                silent_texts = [item["text"].strip() for item in valid_items] if not is_near_speech(frame_time) else []
                if is_cjk_lang:
                    silent_texts = [t for t in silent_texts if any(_cjk(c) for c in t)]
                has_silent_text = bool(silent_texts)
                if has_scene_box or has_silent_text:
                    key_texts = upper_texts if has_scene_box else silent_texts
                    card_flags[path] = tuple(sorted(key_texts))
            all_card_set = set(card_flags)
            card_paths = []
            last_card_tick = -99
            last_card_text = None
            for idx, path in enumerate(frames):
                if path not in card_flags:
                    continue
                tick = int(Path(path).stem)
                card_text = card_flags[path]
                next_path = frames[idx + 1] if idx + 1 < len(frames) else None
                if (
                    tick - last_card_tick >= 2
                    or (card_text and last_card_text and card_text != last_card_text)
                    or next_path not in all_card_set
                ):
                    card_paths.append(path)
                    last_card_tick = tick
                    last_card_text = card_text
            covered_ticks = {int(Path(p).stem) for p in card_paths}
            for p in paths:
                if p in all_card_set:
                    t = int(Path(p).stem)
                    if not ({t - 1, t, t + 1} & covered_ticks):
                        card_paths.append(p)
                        covered_ticks.add(t)
            card_paths = sorted(set(card_paths))
            samples = sorted(set(paths).union(frames[::4], card_paths, [frames[-1]]))
            with measure("visual.face_lock"):
                if pre_faces is not None and face_lock.lock_faces is face_lock._DEFAULT_LOCK_FACES:
                    detections, tracks = face_lock.lock_faces(samples, precomputed=pre_faces)
                else:
                    detections, tracks = face_lock.lock_faces(samples)
            non_card_dialogue = sorted({p for p in paths if p not in all_card_set})
            scene_only_paths, scene_reuse = [], {}
            prev_tick, prev_faces, prev_path = -99, None, None
            for p in non_card_dialogue:
                tick = int(Path(p).stem)
                face_ids = tuple(sorted(f["face_id"] for f in detections[p]))
                if face_ids and face_ids == prev_faces and tick - prev_tick <= 4:
                    scene_reuse[p] = prev_path
                else:
                    scene_only_paths.append(p)
                    prev_tick, prev_faces, prev_path = tick, face_ids, p
            qwen_paths = sorted(set(card_paths).union(scene_only_paths))
            print(f"TIMING visual.counts frames={len(frames)} samples={len(samples)} "
                  f"cards={len(card_paths)} scene={len(scene_only_paths)} qwen={len(qwen_paths)} segments={len(rows)}",
                  flush=True)
            motion = pool.submit(observe, video, work / "vocals_16k.wav", detections, diarization.get("turns", []))
            if read_frames is not _DEFAULT_READ_FRAMES:
                visual_qwen = read_frames(sorted(set(paths).union(card_paths)), detections, vision.result())
            else:
                vlm = vision.result()
                try:
                    visual_qwen = _ask_vision(card_paths, detections, vlm, scene_only=False)
                    visual_qwen.update(_ask_vision(scene_only_paths, detections, vlm, scene_only=True))
                finally:
                    vlm.close()
                for p, src in scene_reuse.items():
                    visual_qwen[p] = dict(visual_qwen[src])
            observations = motion.result()
        visual = {path: visual_qwen.get(path, dict(face_id=None, emotion="", action="", screen_text=[]))
                  for path in samples}
        active = {item["time"]: item for item in observations}
        scene_text, failed = [], []
        cards = {}
        for path, data in visual.items():
            by_face = {}
            for item in data["screen_text"]:
                if item["kind"] == "character" and item.get("face_id"):
                    by_face.setdefault(item["face_id"], []).append(item["text"])
            cards[int(Path(path).stem)] = by_face
        editorial_kinds = {"narration", "location", "time"}
        for path in sorted(visual):
            data = visual[path]
            tick = int(Path(path).stem)
            time = tick/2
            if data.get("review_reason"):
                failed.append(time)
            near_speech = is_near_speech(time)
            visible = {face["face_id"] for face in detections[path]}
            nearby_cards = ["".join(words) for other in range(tick - 2, tick + 3)
                            for face, words in cards.get(other, {}).items() if face in visible]
            text_items = remove_dialogue_subtitles(data["screen_text"], ocr.get(path, []),
                                                   near_speech=near_speech, card_texts=nearby_cards, lang=lang)
            data["screen_text"] = text_items
            for item in text_items:
                match = next(
                    (prev for prev in reversed(scene_text)
                     if prev["text"] == item["text"]
                     and (prev["kind"] == item["kind"] or {prev["kind"], item["kind"]} <= editorial_kinds)
                     and prev.get("end_time", prev["time"] + 0.5) >= time - 0.6),
                    None,
                )
                if match:
                    match["end_time"] = round(time + 0.5, 3)
                    if match["kind"] == "narration" and item["kind"] in {"location", "time"}:
                        match["kind"] = item["kind"]
                    if item.get("face_id") and not match.get("face_id"):
                        match["face_id"] = item["face_id"]
                else:
                    scene_text.append(dict(time=time, end_time=round(time + 0.5, 3), **item))
        for row, path in zip(rows, paths, strict=True):
            data = visual[path]
            stamp = int(Path(path).stem)/2
            evidence = active.get(stamp, {})
            face = evidence.get("face_id") if evidence.get("speaker_id") == row["speaker_id"] else None
            visible_ids = {f["face_id"] for f in detections[path]}
            if face is None:
                for obs in observations:
                    if (row["start"] <= obs["time"] <= row["end"]
                            and obs.get("speaker_id") == row["speaker_id"]
                            and obs.get("face_id") in visible_ids):
                        face = obs["face_id"]
                        break
            row_ocr = []
            seen_ocr = set()
            for frame_entry in ocr.get(path, []):
                kept_items = [
                    item for item in frame_entry.get("items", ())
                    if item.get("text")
                    and not LICENSE.search(item.get("text", ""))
                    and (not item.get("box") or (item["box"][1] + item["box"][3]) / 2 >= 0.50)
                ]
                if kept_items:
                    row_ocr.append({"time": frame_entry["time"], "items": kept_items})
                    seen_ocr.update(item["text"] for item in kept_items)
            missing_hardsub = [text for text in row.get("hardsub", ()) if text and text not in seen_ocr]
            if missing_hardsub:
                row_ocr.append({"time": stamp, "items": [{"text": t, "score": 1.0} for t in missing_hardsub]})
            row.update(ocr=row_ocr, face_candidates=detections[path], face_id=face,
                       frame_time=stamp,
                       qwen_screen_text=data["screen_text"],
                       scene=dict(speaker_visibility="speaking" if face else "unclear",
                                  emotion=data["emotion"], action=data["action"]))
        return dict(duration=duration, language=lang, diarization=diarization, speakers=refs, segments=rows,
                    active_speaker=dict(model="Light-ASD", revision=REVISION, observations=observations),
                    vision_model=os.getenv("PERCEPTION_VLM_MODEL") or DEFAULT_MODEL, face_model="YuNet/SFace",
                    face_tracks=tracks, scene_text=scene_text, visual_frames=len(qwen_paths),
                    visual_sampling="dialogue midpoints, upper-card frames, and frames every two seconds",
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
