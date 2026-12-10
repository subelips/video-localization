import math

CUES = ("", "[cười]", "[thở dài]", "[hắng giọng]")


def limits(seconds):
    # Vietnamese whitespace-delimited syllables, with room for very short interjections.
    return min(219, max(12, math.ceil(seconds * 21))), max(2, math.ceil(seconds * 4.4))


def utterance(line):
    vi, emotion = line["vi"], line["emotion"]
    if not isinstance(vi, str) or not vi.strip() or "[" in vi or "]" in vi or emotion not in CUES:
        raise ValueError(f"Invalid Vietnamese text or emotion in line {line['id']}")
    text = " ".join(v for v in (emotion, vi.strip()) if v)
    if len(text) >= 220:
        raise ValueError(f"Line {line['id']} exceeds the TTS character limit")
    return text


def validate_script(doc, job):
    if doc["schema"] != 1 or doc["job_id"] != job:
        raise ValueError("Script schema or job_id mismatch")
    duration = doc["duration"]
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError("Invalid video duration")
    previous = 0
    for i, row in enumerate(doc["segments"]):
        if type(row["id"]) is not int or row["id"] != i or row["speaker_id"] not in doc["speakers"]:
            raise ValueError(f"Invalid id or missing speaker reference at row {i}")
        if not previous <= row["start"] < row["end"] <= duration:
            raise ValueError(f"Invalid dialogue interval at row {i}")
        previous = row["start"]
        utterance(row)
