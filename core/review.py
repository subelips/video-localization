"""Character labels and human-readable subtitle artifacts for perception QA."""
import html
import json
import re
from pathlib import Path


PROFILES = {
    "young_man_blue_shirt": {
        "display_name": "Nam trẻ áo xanh/xám",
        "description": "nam trẻ, trang phục xanh hoặc xám, gồm các cảnh áo bếp",
    },
    "young_woman_beige_dress": {
        "display_name": "Nữ trẻ váy be",
        "description": "nữ trẻ, váy hoặc áo màu be, tóc buộc hoặc chải gọn",
    },
    "young_woman_beige_blazer": {
        "display_name": "Nữ trẻ blazer be",
        "description": "nữ trẻ, blazer hoặc vest màu be, trang sức vàng",
    },
    "older_man_dark_suit": {
        "display_name": "Nam trung niên vest sẫm",
        "description": "nam trung niên, vest sẫm, cà vạt họa tiết và ghim ve áo",
    },
    "man_glasses_white_shirt": {
        "display_name": "Nam đeo kính áo trắng",
        "description": "nam đeo kính, áo trắng",
    },
    "unresolved_female": {
        "display_name": "Nữ chưa xác định",
        "description": "nữ, chưa đủ dấu hiệu hình ảnh để đặt tên nhân vật",
    },
    "unresolved_male": {
        "display_name": "Nam chưa xác định",
        "description": "nam, chưa đủ dấu hiệu hình ảnh để đặt tên nhân vật",
    },
    "unknown_character": {
        "display_name": "Nhân vật chưa xác định",
        "description": "chưa đủ dấu hiệu hình ảnh để đặt tên nhân vật",
    },
}
MIN_FACE_OBSERVATIONS = 2
MIN_FACE_SHARE = 0.7
MIN_FACE_MARGIN = 2
MIN_FACE_DOMINANCE = 3


def _text(row):
    scene = row.get("scene") or {}
    return " ".join(str(scene.get(key, "")) for key in
                    ("appearance", "gender_presentation", "age_band", "action")).lower()


def identify_character(row):
    """Return a stable visual identity without overwriting the acoustic cluster."""
    scene = row.get("scene") or {}
    if "speaker_visibility" in scene and scene["speaker_visibility"].lower() != "speaking":
        return "unknown_character", "low"
    text = _text(row)
    gender = str((row.get("scene") or {}).get("gender_presentation", "")).lower()
    if gender == "male" and ("glasses" in text or "kính" in text) and "white" in text:
        return "man_glasses_white_shirt", "high"
    if gender == "male" and ("dark suit" in text or "vest sẫm" in text or "patterned tie" in text) and (
            any(word in text for word in ("40-50", "40s", "50s", "middle-aged", "trung niên"))):
        return "older_man_dark_suit", "high"
    if gender == "female" and any(w in text for w in ("beige blazer", "beige suit", "blazer be")):
        return "young_woman_beige_blazer", "high"
    if gender == "female" and ("beige dress" in text or "váy be" in text):
        return "young_woman_beige_dress", "high"
    if gender == "female" or "woman" in text or "nữ" in text:
        return "unresolved_female", "low"
    if ("male" in text or "man" in text or "nam" in text) and any(
            token in text for token in ("blue shirt", "grey shirt", "gray shirt", "apron")):
        return "young_man_blue_shirt", "medium"
    if gender == "male" or "man" in text or "nam" in text:
        return "unresolved_male", "low"
    return "unknown_character", "low"


def annotate_characters(doc):
    """Lock character names to pyannote speakers when repeated visual evidence agrees."""
    from collections import defaultdict

    aliases = defaultdict(list)
    for item in doc.get("scene_text", []):
        face = item.get("face_id")
        if face and item["kind"] == "character" and item["text"] not in aliases[face]:
            aliases[face].append(item["text"])
    mapping = {face: dict(segment_ids=[], count=0, times=track["times"], screen_labels=aliases[face])
               for face, track in doc.get("face_tracks", {}).items()}

    votes = defaultdict(lambda: defaultdict(set))
    for row in doc["segments"]:
        speaker = row.get("speaker_id") or row.get("voice_cluster")
        if speaker:
            votes[speaker]
        face = row.get("face_id")
        if "active_speaker" not in doc and speaker and face and row.get("speaker_confidence") == "aligned":
            votes[speaker][face].add(row.get("frame_time", row["start"]))
    for observation in doc.get("active_speaker", {}).get("observations", []):
        speaker, face = observation["speaker_id"], observation["face_id"]
        if face and speaker in votes:
            votes[speaker][face].add(observation["time"])

    speaker_faces = {}
    for speaker, candidates in votes.items():
        ranked = sorted(candidates.items(), key=lambda item: len(item[1]), reverse=True)
        if not ranked:
            speaker_faces[speaker] = dict(character_id="unknown_character", confidence="low",
                                          observations=0, candidates={})
            continue
        face, times = ranked[0]
        runner_up = len(ranked[1][1]) if len(ranked) > 1 else 0
        count = len(times)
        total = sum(len(candidate_times) for candidate_times in candidates.values())
        ratio = count / total
        locked = (count >= MIN_FACE_OBSERVATIONS and ratio >= MIN_FACE_SHARE
                  and count - runner_up >= MIN_FACE_MARGIN
                  and count >= runner_up * MIN_FACE_DOMINANCE)
        speaker_faces[speaker] = {
            "character_id": face if locked else "unknown_character",
            "confidence": "high" if locked else "low",
            "observations": total,
            "candidates": {candidate: len(candidate_times)
                           for candidate, candidate_times in candidates.items()},
        }
    doc["speaker_character_map"] = speaker_faces

    for row in doc["segments"]:
        speaker = row.get("speaker_id") or row.get("voice_cluster")
        locked = speaker_faces.get(speaker, {})
        face = locked.get("character_id")
        confidence = locked.get("confidence", "low")
        row["speaker_face_id"] = face if face and face != "unknown_character" else None
        if row["speaker_face_id"]:
            label = " / ".join(aliases[face]) or ("Nhân vật " + face.removeprefix("face_"))
            key = face
        elif doc.get("face_model"):
            key, label = "unknown_character", PROFILES["unknown_character"]["display_name"]
        else:
            key, confidence = identify_character(row)
            label = PROFILES[key]["display_name"]
        row.update(character_id=key, speaker_label=label, character_label=label, character_confidence=confidence)
        entry = mapping.setdefault(key, dict(segment_ids=[], count=0))
        entry.update(display_name=label, count=entry["count"]+1)
        entry["segment_ids"].append(row["id"])
    return mapping


def _clock(seconds, decimal):
    seconds = max(0.0, float(seconds))
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    remainder = seconds - hours * 3600 - minutes * 60
    return f"{hours:02d}:{minutes:02d}:{remainder:06.3f}".replace(".", decimal)


def _ocr_text(row):
    values = []
    for frame in row.get("ocr") or []:
        for item in frame.get("items") or []:
            value = str(item.get("text", "")).strip()
            if value and value not in values:
                values.append(value)
    return " / ".join(values)


def review_text(row):
    scene = row.get("scene") or {}
    label = row.get("character_label", "Nhân vật chưa xác định")
    confidence = row.get("character_confidence", "low")
    details = "; ".join(filter(None, (
        scene.get("gender_presentation"), scene.get("age_band"),
        scene.get("emotion"), scene.get("action"),
    )))
    lines = [f"[{label} | {row.get('speaker_id', row.get('voice_cluster', 'voice_unknown'))} | {confidence}]",
             f"ASR: {row.get('asr', '').strip()}"]
    if row.get("asr_raw") and row["asr_raw"] != row.get("asr"):
        lines.append(f"ASR gốc: {row['asr_raw']}")
    if "face_candidates" in row:
        visible = ", ".join(f["face_id"] for f in row["face_candidates"]) or "không thấy mặt"
        lines.append(f"Mặt trong hình: {visible} · Mặt khớp tiếng: {row.get('face_id') or 'chưa xác nhận'}")
    ocr = _ocr_text(row)
    if row.get("speaker_confidence") == "low":
        lines.append("Kiểm tra giọng tại ranh giới lượt nói")
    if ocr:
        lines.append(f"OCR: {ocr}")
    if details:
        lines.append(f"Scene: {details}")
    qwen_text = [f"{item.get('kind', 'other')}={item.get('text', '')}"
                 for item in row.get("qwen_screen_text") or [] if item.get("text")]
    if qwen_text:
        lines.append("Qwen text: " + " / ".join(qwen_text))
    scene_text = [
        f"{item.get('kind', 'other')}={item.get('text', '')}"
        for item in row.get("scene_text") or []
        if item.get("text")
    ]
    if scene_text:
        lines.append("Scene text: " + " / ".join(scene_text))
    return "\n".join(lines)


def write_review_files(doc, folder):
    """Write SRT, WebVTT and a machine-readable character map."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    character_map = annotate_characters(doc)
    srt, vtt = [], ["WEBVTT", ""]
    for index, row in enumerate(doc.get("segments", []), 1):
        text = review_text(row)
        srt.extend((str(index), f"{_clock(row['start'], ',')} --> {_clock(row['end'], ',')}", text, ""))
        vtt.extend((f"{row['id']}", f"{_clock(row['start'], '.')} --> {_clock(row['end'], '.')}",
                    html.escape(text), ""))
    (folder / "perception_review.srt").write_text("\n".join(srt), encoding="utf-8")
    (folder / "perception_review.vtt").write_text("\n".join(vtt), encoding="utf-8")
    text_srt = []
    for index, item in enumerate(doc.get("scene_text") or [], 1):
        start = float(item.get("time", 0))
        end = min(doc["duration"], float(item.get("end_time", start + 0.5)))
        label = item.get("kind", "other")
        text_srt.extend((str(index), f"{_clock(start, ',')} --> {_clock(end, ',')}",
                         f"[{label}] {item.get('text', '')}", ""))
    (folder / "perception_text.srt").write_text("\n".join(text_srt), encoding="utf-8")
    (folder / "character_map.json").write_text(
        json.dumps(character_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return character_map
