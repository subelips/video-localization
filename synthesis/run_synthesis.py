"""Batched cloning on isolated GPUs, sample-accurate timeline on disk."""
import multiprocessing as mp
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from core.github_sync import asset_record
from core.media import ffmpeg, probe, video_clock
from core.runtime import clear_gpu, run_task
from core.script import utterance, validate_script

RATE = 48000


def trim_edges(wav):
    import numpy as np
    wav = np.asarray(wav, dtype="float32").reshape(-1)
    if not len(wav) or not np.isfinite(wav).all():
        raise ValueError("TTS returned an empty or non-finite waveform")
    active = np.flatnonzero(abs(wav) > max(0.0005, abs(wav).max()*0.003))
    if not len(active):
        raise ValueError("TTS returned silence")
    margin = round(0.012*RATE)
    return wav[max(0, active[0]-margin):active[-1]+margin+1]


def synthesize(gpu, rows, refs, work):
    if not rows:
        return
    # The SDK and auxiliary codec sometimes use the current/default CUDA device.
    # Remap the assigned physical GPU to logical cuda:0 BEFORE importing either.
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    os.environ["CUDA_VISIBLE_DEVICES"] = visible.split(",")[gpu] if visible else str(gpu)
    import soundfile as sf
    from vieneu import Vieneu
    model = Vieneu(mode="v3turbo", backend="pytorch", device="cuda:0", dtype="float16", max_batch_size=4)
    try:
        if model.sample_rate != RATE:
            raise ValueError("Unexpected VieNeu v3 Turbo sample rate")
        groups = defaultdict(list)
        for row in rows:
            groups[row["speaker_id"]].append(row)
        for spk in groups:
            model.add_voice(spk, str(refs[spk]))
        for spk, lines in groups.items():
            for start in range(0, len(lines), 4):
                batch = lines[start:start+4]
                pending = batch
                for attempt in range(3):
                    audio = model.infer_batch([utterance(row) for row in pending], voice=spk, batch_size=4)
                    retry = []
                    for row, wav in zip(pending, audio, strict=True):
                        clip = trim_edges(wav)
                        duration = row["end"] - row["start"]
                        if len(clip) > round(duration * RATE * 1.25):
                            if attempt == 2:
                                raise ValueError(f"Shorten vi at id {row['id']}: audio {len(clip)/RATE:.2f}s "
                                                 f"exceeds the {duration:.2f}s slot at 1.25x")
                            retry.append(row)
                        else:
                            sf.write(work / f"line-{row['id']}.wav", clip, RATE, subtype="FLOAT")
                    pending = retry
                    if not pending:
                        break
    finally:
        model.close()
        del model
        clear_gpu()


def render_timeline(rows, duration, work):
    import numpy as np
    import soundfile as sf
    path = work / "dialogue.f32"
    timeline = np.memmap(path, mode="w+", dtype="<f4", shape=(round(duration*RATE),))
    try:
        for row in rows:
            start, end = (round(row[k]*RATE) for k in ("start", "end"))
            count = end-start
            line = work / f"line-{row['id']}.wav"
            info = sf.info(line)
            ratio = (info.frames/info.samplerate) / (count/RATE)
            if ratio > 1.25 + 2/count:
                raise ValueError(f"Line {row['id']} needs atempo={ratio:.3f}")
            tempo = max(0.85, min(1.25, ratio))
            fitted = work / "fitted.wav"
            ffmpeg("-i", line, "-af",
                   f"apad=pad_dur=0.05,atempo={tempo:.9f},aresample={RATE},apad,atrim=end_sample={count}",
                   "-ac", 1, "-c:a", "pcm_f32le", fitted)
            samples, sr = sf.read(fitted, dtype="float32")
            if len(samples) != count or sr != RATE:
                raise ValueError(f"Failed to align line {row['id']}")
            timeline[start:end] += samples
            line.unlink()
        timeline.flush()
    finally:
        del timeline
    return path


def mux(video, background, dialogue, duration, output):
    start, video_length = video_clock(video)
    if abs(video_length-duration) > 0.001:
        raise ValueError("Script and source video timelines differ")
    count = round(duration * RATE)
    graph = (
        f"[1:a]aresample=48000,apad,atrim=end_sample={count},asetpts=N/SR/TB[bg];"
        "[2:a]pan=stereo|c0=c0|c1=c0,asplit=2[key][voice];"
        "[bg][key]sidechaincompress=threshold=0.035:ratio=2:attack=15:release=230:makeup=1[duck];"
        "[voice][duck]amix=inputs=2:duration=first:normalize=0,"
        "alimiter=limit=0.95:level=0:latency=1[out]"
    )
    ffmpeg("-copyts", "-itsoffset", -start, "-i", video, "-i", background,
           "-f", "f32le", "-ar", RATE, "-ac", 1, "-i", dialogue,
           "-filter_complex_threads", min(8, os.cpu_count() or 1), "-filter_complex", graph,
           "-map", "0:v:0", "-map", "[out]", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-metadata:s:a:0", "language=vie", "-movflags", "+faststart", output)
    streams = probe(output)["streams"]
    for stream in streams:
        if abs(float(stream["duration"]) - duration) > 0.025:
            raise ValueError(f"Final {stream['codec_type']} track has incorrect duration")


def dub(doc, video, bg, refs, work, out):
    if refs:
        with ProcessPoolExecutor(2, mp_context=mp.get_context("spawn"), max_tasks_per_child=1) as pool:
            tasks = [pool.submit(synthesize, gpu, doc["segments"][gpu::2], refs, work) for gpu in range(2)]
            for task in tasks:
                task.result()
    timeline = render_timeline(doc["segments"], doc["duration"], work)
    mux(video, bg, timeline, doc["duration"], out)


def process(jobs, work):
    hub = jobs.hub
    doc = hub.read_json(jobs.get()["dub_script"])
    validate_script(doc, jobs.id)
    video = hub.download(doc["source"], work / "source.mp4")
    bg = hub.download(doc["background"], work / "no_vocals.wav")
    refs = {}
    used = {row["speaker_id"] for row in doc["segments"]}
    for index, spk in enumerate(sorted(used)):
        refs[spk] = hub.download(doc["speakers"][spk]["asset"], work / f"ref-{index}.wav")
    out = work / f"final_dubbed_{jobs.id}.mp4"
    dub(doc, video, bg, refs, work, out)
    return {"final": asset_record(hub.upload(hub.release(jobs.id), out, replace=True))}


if __name__ == "__main__":
    run_task("synthesis", process)
