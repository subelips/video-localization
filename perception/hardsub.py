"""Use burned-in subtitles as evidence for ASR wording, without replacing ASR timing."""
import re
import unicodedata
from difflib import SequenceMatcher

LICENSE = re.compile(
    r"(?:[网风]微剧备[字案]?|网剧审[字案]?|网盘.{0,4}[字备]|"
    r"[（(]?\s*百度.{0,10}(?:剧|备|盘|字)|"
    r"[（(]\s*20\d{2}\s*[）)]\s*第?\s*\d{4,10}\s*号|"
    r"备案号|许可证号?).{0,24}号?"
)
HALLUCINATIONS = re.compile(
    r"字幕志愿者|字幕由.{0,12}提供|中文字幕|请不吝点赞|点赞.{0,4}订阅|订阅.{0,4}转发|打赏支持|明镜与点点|"
    r"谢谢观看|感谢观看|感谢收看|amara\.org|subtitles? by|thanks for watching",
    re.IGNORECASE,
)
MAX_REPLACEMENT = 4
MIN_SCORE = 0.85


def _cjk(char):
    name = unicodedata.name(char, "")
    return name.startswith(("CJK UNIFIED", "CJK COMPATIBILITY", "HIRAGANA", "KATAKANA", "HANGUL"))


def tokens(text):
    """Return (normalized, start, end) tokens: CJK characters and Latin words/numbers."""
    out, i = [], 0
    while i < len(text):
        char = text[i]
        if _cjk(char):
            out.append((char, i, i + 1))
            i += 1
        elif char.isalnum():
            j = i
            while j < len(text) and text[j].isalnum() and not _cjk(text[j]):
                j += 1
            out.append((text[i:j].casefold(), i, j))
            i = j
        else:
            i += 1
    return out


def normalize(text):
    return "".join(token for token, _, _ in tokens(str(text)))


def _band(items):
    """Vertical centre of the dialogue subtitle track among changing text."""
    centres = sorted((box[1] + box[3]) / 2 for item in items if (box := item.get("box")))
    return centres[len(centres) // 2] if centres else None


def subtitle_events(frames, step=0.5):
    """Merge consecutive frames showing the same dialogue caption into timed events."""
    counts = {}
    for frame in frames:
        for key in {normalize(item.get("text", "")) for item in frame.get("items") or []}:
            counts[key] = counts.get(key, 0) + 1
    persistent = {key for key, count in counts.items() if len(frames) >= 8 and count >= .4 * len(frames)}

    def usable(item):
        key = normalize(item.get("text", ""))
        if not key or key in persistent or LICENSE.search(item.get("text", "")):
            return False
        if float(item.get("score", 1)) < .5:
            return False
        box = item.get("box")
        if box:
            y_centre = (box[1] + box[3]) / 2
            if not (0.50 <= y_centre <= 0.93):
                return False
        return True

    centre = _band([item for frame in frames for item in frame.get("items") or [] if usable(item)])
    events = []
    for frame in sorted(frames, key=lambda f: f["time"]):
        kept = [item for item in frame.get("items") or [] if usable(item)]
        if centre is not None:
            kept = [item for item in kept if not item.get("box")
                    or abs((item["box"][1] + item["box"][3]) / 2 - centre) <= .10]
        kept.sort(key=lambda item: (round(item["box"][1], 2), item["box"][0]) if item.get("box") else (0, 0))
        text = "".join(item["text"].strip() for item in kept)
        key = normalize(text)
        if not key:
            continue
        score = min(float(item.get("score", 1)) for item in kept)
        last = events[-1] if events else None
        if last and frame["time"] - last["last"] <= step * 1.5 and (
            key == last["key"] or SequenceMatcher(None, key, last["key"]).ratio() >= .8
        ):
            last["last"] = frame["time"]
            last["variants"][text] = last["variants"].get(text, 0) + 1
            last["score"] = max(last["score"], score)
            continue
        events.append(dict(first=frame["time"], last=frame["time"], key=key, score=score, variants={text: 1}))
    return [dict(start=round(max(0.0, e["first"] - step / 2), 3), end=round(e["last"] + step / 2, 3),
                 text=max(e["variants"], key=e["variants"].get), score=round(e["score"], 3))
            for e in events]


def _evidence(row, events):
    out = []
    for e in events:
        overlap = min(e["end"], row["end"]) - max(e["start"], row["start"])
        dur = max(0.001, e["end"] - e["start"])
        mid = (e["start"] + e["end"]) / 2
        if overlap >= max(0.15, 0.35 * dur) or row["start"] - 0.05 <= mid <= row["end"] + 0.05:
            out.append(e)
    return out


def correct(row, events):
    """Replace short, aligned substitutions where reliable hardsub text clearly disagrees."""
    found = [e for e in _evidence(row, events) if e["score"] >= MIN_SCORE]
    asr = row["asr"]
    source = tokens(asr)
    has_cjk = any(_cjk(c) for c in asr)
    if has_cjk:
        found = [e for e in found if any(_cjk(c) for c in e["text"])]
    caption = "".join(e["text"] for e in found)
    target = tokens(caption)
    support = 0.0
    if not source or not target:
        return row, support
    matcher = SequenceMatcher(None, [t[0] for t in source], [t[0] for t in target], autojunk=False)
    blocks = matcher.get_opcodes()
    matched = sum(i2 - i1 for tag, i1, i2, _, _ in blocks if tag == "equal")
    support = matched / len(source)
    ratio = len(source) / len(target)
    all_equal_replace = (
        len(source) == len(target)
        and min(e["score"] for e in found) >= 0.90
        and all(tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1) for tag, i1, i2, j1, j2 in blocks)
    )
    if matched < 2 or not (
        support >= .5
        or (support >= .45 and .75 <= ratio <= 1.35)
        or (support >= .40 and all_equal_replace)
    ):
        return row, round(support, 3)
    edits = []
    for index, (tag, i1, i2, j1, j2) in enumerate(blocks):
        before = index > 0 and blocks[index - 1][0] == "equal"
        after = index + 1 < len(blocks) and blocks[index + 1][0] == "equal"
        src_len, tgt_len = i2 - i1, j2 - j1
        if tag == "replace" and src_len == tgt_len and 1 <= src_len <= MAX_REPLACEMENT and (before or after):
            for (_, a, b), (_, c, d) in zip(source[i1:i2], target[j1:j2], strict=True):
                edits.append((a, b, caption[c:d]))
        elif (
            tag == "replace"
            and src_len >= 1
            and tgt_len >= 1
            and abs(src_len - tgt_len) == 1
            and max(src_len, tgt_len) <= MAX_REPLACEMENT
            and before
            and after
            and support >= .6
        ):
            edits.append((source[i1][1], source[i2 - 1][2], caption[target[j1][1]:target[j2 - 1][2]]))
        elif (
            tag == "insert"
            and 1 <= tgt_len <= 2
            and before
            and after
            and support >= .75
            and all(_cjk(t[0]) for t in target[j1:j2])
        ):
            pos = source[i1 - 1][2]
            edits.append((pos, pos, caption[target[j1][1]:target[j2 - 1][2]]))
        elif (
            tag == "delete"
            and src_len == 1
            and before
            and after
            and _cjk(source[i1][0])
            and (
                support >= .85
                or (
                    support >= .75
                    and (
                        source[i1][0] == source[i1 - 1][0]
                        or (i2 < len(source) and source[i1][0] == source[i2][0])
                    )
                )
            )
        ):
            edits.append((source[i1][1], source[i2 - 1][2], ""))
    if not edits:
        return row, round(support, 3)
    text, changes = asr, []
    for a, b, value in sorted(edits, reverse=True):
        changes.append({"from": asr[a:b], "to": value})
        text = text[:a] + value + text[b:]
    changes.reverse()
    return dict(row, asr=text, asr_raw=asr, ocr_corrections=changes), round(support, 3)


def refine(rows, events, turns=()):
    """Correct ASR wording, then remove unsupported hallucinations and boundary echoes."""
    output = []
    for row in rows:
        fixed, support = correct(row, events)
        fixed["hardsub"] = [e["text"] for e in _evidence(row, events)]
        fixed["hardsub_support"] = support
        speech = any(t["end"] > row["start"] and t["start"] < row["end"] for t in turns) if turns else True
        if support < .5 and HALLUCINATIONS.search(row["asr"]):
            continue
        if not speech and support == 0 and not fixed["hardsub"]:
            continue
        previous = output[-1] if output else None
        if previous and row["end"] - row["start"] < .3 and normalize(row["asr"]) == normalize(previous["asr"]):
            continue
        output.append(fixed)
    for index, row in enumerate(output):
        row["id"] = index
    return output
