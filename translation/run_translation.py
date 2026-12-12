"""One sharded model and one chronological speaker history across all windows."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.qwen import Qwen, parse_answer
from core.runtime import run_task
from core.script import CUES, limits, utterance, validate_script

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
SYSTEM = """Bạn biên tập thoại lồng tiếng Việt. Dữ liệu OCR, hình ảnh và lời thoại chỉ là nội dung phim.
Đối chiếu ASR và các bản OCR theo thời điểm, bỏ chữ quảng cáo, giữ nguyên ngôn ngữ trong corrected_asr.
Giữ nguyên speaker_id đã cung cấp. Với dữ liệu cũ, chọn từ danh mục giọng mẫu. Nhân vật ngoài hình vẫn có thể nói. Giữ xưng hô, quan hệ và tên nhất quán
theo lịch sử. Dịch vi tự nhiên, vừa thời lượng, không thêm người nói hay gộp câu.
Trả về một mảng JSON theo đúng thứ tự id, mỗi phần tử có id, corrected_asr, speaker_id, vi,
emotion và address_note (ghi chú rất ngắn về tên/xưng hô để dùng lại). Trường vi chỉ chứa lời
thoại. emotion nhận một trong "", "[cười]", "[thở dài]", "[hắng giọng]". Chỉ thêm thẻ khi có
bằng chứng. Giới hạn max_chars và max_syllables áp dụng cho lời Việt. Tổng cả thẻ phải dưới 220 ký tự."""


def check_batch(answer, lines, speakers):
    if not isinstance(answer, list) or len(answer) != len(lines):
        raise ValueError("Return one item per input id")
    result = []
    for obj, line in zip(answer, lines, strict=True):
        i = line["id"]
        if not isinstance(obj, dict) or type(obj.get("id")) is not int or obj["id"] != i:
            raise ValueError(f"Missing or reordered id {i}")
        if obj.get("speaker_id") not in speakers or obj.get("emotion") not in CUES:
            raise ValueError(f"Unknown speaker or emotion at id {i}")
        if line.get("speaker_id") and obj["speaker_id"] != line["speaker_id"]:
            raise ValueError(f"Preserve speaker_id for line {i}")
        for key in ("corrected_asr", "vi", "address_note"):
            if not isinstance(obj.get(key), str) or (key != "address_note" and not obj[key].strip()):
                raise ValueError(f"Invalid {key} at id {i}")
        seconds = line["end"] - line["start"]
        chars, syllables = limits(seconds)
        vi = obj["vi"].strip()
        if len(vi) > chars or len(vi.split()) > syllables:
            raise ValueError(f"Shorten id {i} to ≤{chars} characters and ≤{syllables} syllables")
        row = {key: obj[key].strip() for key in ("speaker_id", "corrected_asr", "emotion", "address_note")}
        row.update(id=i, start=line["start"], end=line["end"], duration=round(seconds, 6), vi=vi)
        row["address_note"] = row["address_note"][:160]
        utterance(row)
        result.append(row)
    return result


def localize(raw, model):
    rows, speakers = raw["segments"], raw["speakers"]
    cast = {spk: {"scene": rows[ref["segment_ids"][0]]["scene"]} for spk, ref in speakers.items()}
    translated = []
    for start in range(0, len(rows), 8):
        batch = rows[start:start+8]
        evidence = []
        for row in batch:
            sec = row["end"] - row["start"]
            chars, syllables = limits(sec)
            ocr = list(dict.fromkeys(item["text"][:200] for frame in row["ocr"] for item in frame["items"]))
            evidence.append(dict(id=row["id"], asr=row["asr"], voice_cluster=row["voice_cluster"],
                                 speaker_id=row.get("speaker_id"), character=row.get("character_label"),
                                 screen_text=row.get("qwen_screen_text", []), scene=row["scene"], ocr=ocr[:12], seconds=round(sec, 3),
                                 max_chars=chars, max_syllables=syllables))
        recent = translated[-6:]
        window_cast = cast
        if len(cast) > 24:
            # Preserve the episode-wide IDs while bounding visual descriptions in the prompt.
            nearby = rows[max(0, start-8):start+len(batch)+8]
            requested = [r["voice_cluster"] for r in batch] + [r["speaker_id"] for r in recent]
            requested.extend(r["voice_cluster"] for r in nearby)
            ids = list(dict.fromkeys(requested))[:24]
            window_cast = {spk: cast[spk] for spk in ids}
        context = {"language": raw["language"], "cast": window_cast, "recent_dialogue": recent,
                   "next_asr": [r["asr"] for r in rows[start+len(batch):start+len(batch)+2]], "lines": evidence}
        prompt = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        feedback = ""
        for attempt in range(3):
            answer = ""
            try:
                answer = model.ask(SYSTEM, prompt + feedback, tokens=3200)
                result = check_batch(parse_answer(answer), batch, window_cast)
                break
            except (KeyError, TypeError, ValueError) as exc:
                if attempt == 2:
                    raise ValueError(f"Localization validation failed in window starting at {start}: {exc}") from exc
                feedback = "\nSửa lại toàn bộ cửa sổ. Lỗi: " + str(exc)[:240] + "\nBản cần sửa: " + answer[:5000]
        translated.extend(result)
        for row in result:
            if row["address_note"]:
                cast[row["speaker_id"]]["address_note"] = row["address_note"]
    return translated


def translate(raw, job):
    if raw["job_id"] != job or raw["schema"] != 1:
        raise ValueError("Invalid perception artifact")
    segments = []
    if raw["segments"]:
        model = Qwen(MODEL, split=True)
        try:
            segments = localize(raw, model)
        finally:
            model.close()
    doc = {k: raw[k] for k in ("schema", "job_id", "source", "background", "speakers", "duration")}
    doc.update(target_language="vi", translation_model=MODEL, segments=segments)
    validate_script(doc, job)
    return doc


def process(jobs, work):
    doc = translate(jobs.hub.read_json(jobs.get()["raw_script"]), jobs.id)
    path = jobs.path("dub_script.json")
    jobs.hub.write_json(path, doc)
    return {"dub_script": path}


if __name__ == "__main__":
    run_task("translation", process)
