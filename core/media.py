import json
import math
import subprocess


def ffmpeg(*args):
    subprocess.run(["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    *map(str, args)], check=True)


def probe(path):
    return json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", str(path)
    ]))


def video_clock(path):
    meta = probe(path)
    video = next(s for s in meta["streams"] if s["codec_type"] == "video")
    duration = float(video["duration"])
    start = float(video.get("start_time", 0))
    if not math.isfinite(duration) or duration <= 0 or not math.isfinite(start):
        raise ValueError("Input MP4 needs a finite video timeline")
    return start, duration


def extract_audio(video, path, start, duration):
    ffmpeg("-copyts", "-i", video, "-map", "0:a:0",
           "-af", f"asetpts=PTS-({start})/TB,aresample=44100:async=1:first_pts=0,apad",
           "-t", duration, "-ac", 2, "-c:a", "pcm_s16le", path)
