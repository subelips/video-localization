"""Align Whisper words and reference clips to pyannote speaker turns."""
from itertools import groupby
import os
from pathlib import Path
from zipfile import ZipFile

from core.media import ffmpeg
from core.timing import measure

MODEL = "pyannote/speaker-diarization-community-1"
REVISION = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"
WEIGHTS = ("config.yaml", "segmentation/pytorch_model.bin", "embedding/pytorch_model.bin",
           "plda/plda.npz", "plda/xvec_transform.npz")


def split_rows(rows, turns):
    output = []
    if rows and not turns:
        raise ValueError("Whisper detected words but pyannote detected no speakers")
    for row in rows:
        words = row.get("words") or [dict(start=row["start"], end=row["end"], text=row["asr"])]
        assigned = []
        for word in words:
            start, end = word["start"], word["end"]
            def rank(turn):
                return (max(0, min(end, turn[1]) - max(start, turn[0])),
                        -max(0, turn[0] - end, start - turn[1]))
            best = max(turns, key=rank)
            assigned.append((best[2], word, rank(best)[0] / max(0.001, end-start)))
        runs = []
        for speaker, group in groupby(assigned, key=lambda x: x[0]):
            items = list(group)
            if "".join(item[1]["text"] for item in items).strip():
                runs.append([speaker, items])
        if len(runs) > 1:
            merged = []
            i = 0
            while i < len(runs):
                speaker, items = runs[i]
                if len(items) == 1:
                    w = items[0][1]
                    w_start, w_end = w["start"], w["end"]
                    w_dur = w_end - w_start
                    if w_dur <= 0.35:
                        # Prefer next run for leading prefix, previous run for trailing suffix.
                        candidates = []
                        if i + 1 < len(runs):
                            candidates.append(("next", runs[i + 1]))
                        if merged:
                            candidates.append(("prev", merged[-1]))
                        target = None
                        for side, cand in candidates:
                            c_speaker, c_items = cand
                            c_start, c_end = c_items[0][1]["start"], c_items[-1][1]["end"]
                            gap = (c_start - w_end) if side == "next" else (w_start - c_end)
                            c_dur = c_end - c_start
                            overlaps = any(
                                min(w_end, t[1]) - max(w_start, t[0]) >= 0.05
                                for t in turns if t[2] == c_speaker
                            )
                            if gap <= 0.08 and c_dur >= max(0.45, 2.0 * w_dur) and overlaps:
                                target = (side, cand)
                                break
                        if target:
                            side, cand = target
                            c_speaker, c_items = cand
                            speaker_turns = [t for t in turns if t[2] == c_speaker]
                            def rank_c(turn):
                                return (max(0, min(w_end, turn[1]) - max(w_start, turn[0])),
                                        -max(0, turn[0] - w_end, w_start - turn[1]))
                            best_c = max(speaker_turns, key=rank_c)
                            reassigned = (c_speaker, w, rank_c(best_c)[0] / max(0.001, w_dur))
                            if side == "next":
                                c_items.insert(0, reassigned)
                            else:
                                c_items.append(reassigned)
                            i += 1
                            continue
                merged.append([speaker, items])
                i += 1
            runs = merged
        for speaker, items in runs:
            text = "".join(item[1]["text"] for item in items).strip()
            if not text:
                continue
            output.append(dict(id=len(output), start=items[0][1]["start"], end=items[-1][1]["end"],
                               asr=text, asr_logprob=row["asr_logprob"], speaker_id=speaker,
                               voice_cluster=speaker, speaker_confidence="low" if min(i[2] for i in items)<0.5 else "aligned"))
    return output


def run(rows, work, checkpoint=None):
    # Kaggle notebooks may export an IPython-only backend that fails when
    # Lightning imports matplotlib from a headless worker process.
    os.environ["MPLBACKEND"] = "Agg"

    import soundfile as sf
    import torch
    from pyannote.audio import Pipeline

    meta = {"backend": "pyannote", "model": MODEL, "revision": REVISION, "turns": []}
    if not rows:
        return [], {}, meta
    voice, background = (work / f"{stem}_16k.wav" for stem in ("vocals", "no_vocals"))
    for stem, target in (("vocals", voice), ("no_vocals", background)):
        ffmpeg("-i", work / f"{stem}.wav", "-ac", 1, "-ar", 16000, target)
    with measure("diarization.model_load"):
        if checkpoint:
            model_dir = work / "diarization-model"
            with ZipFile(checkpoint) as archive:
                for name in WEIGHTS:
                    archive.extract(name, model_dir)
            pipeline = Pipeline.from_pretrained(model_dir)
        else:
            pipeline = Pipeline.from_pretrained(MODEL, revision=REVISION, token=os.getenv("HF_TOKEN"))
        if pipeline is None:
            raise RuntimeError(f"Check model access at https://huggingface.co/{MODEL}")
        pipeline.to(torch.device("cuda:0"))
        pipeline.segmentation_batch_size = 8
        pipeline.embedding_batch_size = 8
    with measure("diarization.inference"):
        wave, rate = sf.read(voice, dtype="float32")
        result = pipeline({"waveform": torch.from_numpy(wave)[None], "sample_rate": rate, "uri": "vocals"})
    regular = [(r.start, r.end, s) for r, _, s in result.speaker_diarization.itertracks(yield_label=True)]
    names = {s: f"speaker_{i+1}" for i, s in enumerate(dict.fromkeys(x[2] for x in sorted(regular)))}
    turns = [(r.start, r.end, names[s]) for r, _, s in result.exclusive_speaker_diarization.itertracks(yield_label=True)]
    rows = split_rows(rows, turns)
    regular = [(a, b, names[s]) for a, b, s in regular]
    meta["turns"] = [dict(start=round(a, 3), end=round(b, 3), speaker_id=s) for a, b, s in regular]
    return rows, references(rows, regular, voice, background, work), meta


def references(rows, turns, vocals, background, work):
    import numpy as np
    import soundfile as sf

    # Rank stretches of a single voice first. Explicitly flag references that need overlap.
    boundaries = sorted({t for a, b, _ in turns for t in (a, b)})
    spans = []
    for a, b in zip(boundaries, boundaries[1:]):
        active = {s for start, end, s in turns if start < b and end > a}
        if active:
            spans.append((a, b, active))
    refs = {}
    with sf.SoundFile(vocals) as vox, sf.SoundFile(background) as bg:
        for speaker in dict.fromkeys(row["speaker_id"] for row in rows):
            lines = [r for r in rows if r["speaker_id"] == speaker]
            candidates = []
            for a, b, active in spans:
                if speaker not in active:
                    continue
                start, stop = round(a*16000), min(len(vox), len(bg), round(b*16000))
                if stop <= start:
                    continue
                vox.seek(start)
                bg.seek(start)
                n = min(stop-start, 128000)
                clip, noise = vox.read(n, dtype="float32"), bg.read(n, dtype="float32")
                quality = float(10*np.log10((np.mean(clip**2)+1e-8)/(np.mean(noise**2)+1e-8)))
                nearest = max(lines, key=lambda r: min(r["end"], b)-max(r["start"], a))
                candidates.append((len(active)==1, n>=48000, quality, start, n, nearest["id"]))
            pieces, ids, count, overlap = [], [], 0, False
            for clean, _, _, start, n, cue in sorted(candidates, reverse=True):
                vox.seek(start)
                piece = vox.read(min(n, 128000-count), dtype="float32")
                pieces.append(piece)
                ids.append(cue)
                count += len(piece)
                overlap |= not clean
                if count >= 48000:
                    break
            if not count:
                raise ValueError(f"No voice samples for {speaker}")
            filename = f"ref_{speaker}.wav"
            sf.write(work / filename, np.pad(np.concatenate(pieces), (0, max(0, 48000-count))), 16000)
            refs[speaker] = dict(file=filename, segment_ids=list(dict.fromkeys(ids)), source_seconds=count/16000,
                                 padded=count<48000, overlapping_speech=overlap)
    return refs
