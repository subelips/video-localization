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
    """Annotate every dialogue row and return a compact review map."""
    members = {key: [] for key in PROFILES}
    for row in doc.get("segments", []):
        character_id, confidence = identify_character(row)
        profile = PROFILES[character_id]
        row["character_id"] = character_id
        row["character_label"] = profile["display_name"]
        row["speaker_label"] = profile["display_name"]
        row["character_confidence"] = confidence
        members[character_id].append(row["id"])
    return {
        key: {
            **profile,
            "segment_ids": members[key],
            "count": len(members[key]),
        }
        for key, profile in PROFILES.items() if members[key]
    }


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
    lines = [f"[{label} | {row.get('voice_cluster', 'voice_unknown')} | {confidence}]",
             f"ASR: {row.get('asr', '').strip()}"]
    ocr = _ocr_text(row)
    if ocr:
        lines.append(f"OCR: {ocr}")
    if details:
        lines.append(f"Scene: {details}")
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
    (folder / "character_map.json").write_text(
        json.dumps(character_map, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return character_map
