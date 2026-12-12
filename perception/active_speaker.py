"""Compare face motion and speech on short, single-speaker intervals."""
import math
import subprocess
from collections import deque
from pathlib import Path

import numpy as np

from core.timing import measure

REVISION = "ed38c232de5efe0261dbd68627c0ade7cdfe14eb"
WEIGHTS = f"https://raw.githubusercontent.com/Junhua-Liao/Light-ASD/{REVISION}/weight/pretrain_AVA_CVPR.model"
WEIGHT_SHA = "d44bc3ea7baa8e0946fa3921311714a630ed8b90a1928fab0dbe30d918909317"
FPS = 25


def speech_windows(detections, turns):
    windows = []
    for path, faces in sorted(detections.items()):
        stamp = int(Path(path).stem) / 2
        current = [turn for turn in turns if turn["start"] <= stamp < turn["end"]]
        if not faces or len(current) != 1:
            continue
        turn = current[0]
        left = max(stamp - .48, turn["start"])
        right = min(stamp + .48, turn["end"])
        for other in turns:
            if other["speaker_id"] == turn["speaker_id"]:
                continue
            if other["end"] <= stamp:
                left = max(left, other["end"])
            if other["start"] > stamp:
                right = min(right, other["start"])
        first, stop = math.ceil(left * FPS), math.floor(right * FPS)
        if stop - first >= 10:
            windows.append((first, stop, path, turn["speaker_id"]))
    return sorted(windows, key=lambda window: window[1])


def clips(video, windows, width, height):
    """Decode once on a zero-based 25 fps clock, retaining at most a second of frames."""
    vf = f"setpts=PTS-STARTPTS,fps={FPS},scale={width}:{height}"
    command = ["ffmpeg", "-nostdin", "-loglevel", "error", "-i", str(video), "-map", "0:v:0",
               "-vf", vf, "-frames:v", str(windows[-1][1]), "-threads", "2",
               "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    history = deque(maxlen=FPS + 1)
    frame_index = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as process:
        try:
            for first, stop, path, speaker in windows:
                while frame_index < stop:
                    data = process.stdout.read(width * height)
                    if not data:
                        if process.wait():
                            raise RuntimeError("Could not decode video for active speaker detection")
                        return  # The final diarization timestamp may round beyond the last video frame.
                    if len(data) != width * height:
                        raise ValueError("Incomplete grayscale frame in active speaker analysis")
                    history.append(np.frombuffer(data, np.uint8).reshape(height, width))
                    frame_index += 1
                yield first, path, speaker, list(history)[-(stop - first):]
            if process.wait():
                raise RuntimeError("Could not decode video for active speaker detection")
        finally:
            if process.poll() is None:
                process.terminate()
            process.stdout.close()


def stable_face_clip(frames, bbox, anchor_index, anchor):
    """Keep a contiguous crop around the anchor. Shot changes invalidate its box."""
    import cv2

    height, width = frames[0].shape
    x1, y1, x2, y2 = np.asarray(bbox) * [width, height, width, height]
    size = max(x2-x1, y2-y1)
    if size < 12:
        return None
    center = ((x1+x2)/2, (y1+y2)/2 + .20*size)
    side = max(8, round(.9*size))
    def crop(frame):
        face = cv2.getRectSubPix(frame, (side, side), center)
        return cv2.resize(face, (112, 112))
    anchor = crop(anchor)
    crops = [crop(frame) for frame in frames]
    same_shot = [cv2.matchTemplate(face, anchor, cv2.TM_CCOEFF_NORMED)[0, 0] >= .50
                 for face in crops]
    if not same_shot[anchor_index]:
        return None
    left, right = anchor_index, anchor_index + 1
    while left and same_shot[left - 1]:
        left -= 1
    while right < len(crops) and same_shot[right]:
        right += 1
    if right - left >= 10:
        return left, np.stack(crops[left:right])
    return None


def observe(video, voice, detections, turns, device="cuda:0"):
    windows = speech_windows(detections, turns)
    if not windows:
        return []

    import cv2
    import soundfile as sf
    import torch
    from python_speech_features import mfcc
    from perception.light_asd.Model import ASD_Model

    with measure("visual.active_speaker"):
        state = torch.hub.load_state_dict_from_url(WEIGHTS, map_location="cpu", check_hash=True,
                                                   weights_only=True, file_name=f"light-asd-{WEIGHT_SHA}.pt")
        model = ASD_Model()
        model.load_state_dict({k.removeprefix("model."): v for k, v in state.items() if k.startswith("model.")})
        model.to(device).eval()
        classifier = torch.nn.Linear(128, 2)
        classifier.load_state_dict({k.removeprefix("lossAV.FC."): v for k, v in state.items()
                                    if k.startswith("lossAV.FC.")})
        classifier.to(device).eval()
        image = cv2.imread(str(windows[0][2]), cv2.IMREAD_GRAYSCALE)
        height, width = image.shape
        scale = min(1., 512 / max(height, width))
        width, height = round(width * scale), round(height * scale)
        observations = []
        with sf.SoundFile(voice) as audio, torch.inference_mode():
            if audio.samplerate != 16000 or audio.channels != 1:
                raise ValueError("Light-ASD expects aligned mono speech at 16 kHz")
            for first, path, speaker, frames in clips(video, windows, width, height):
                stamp = int(Path(path).stem) / 2
                anchor = cv2.resize(cv2.imread(str(path), cv2.IMREAD_GRAYSCALE), (width, height))
                index = min(len(frames)-1, max(0, round(stamp*FPS) - first))
                scores = {}
                for face in detections[path]:
                    clip = stable_face_clip(frames, face["bbox"], index, anchor)
                    if clip is None:
                        continue
                    offset, images = clip
                    start = (first + offset) * 640
                    if start >= len(audio):
                        continue
                    audio.seek(start)
                    wave = audio.read(len(images) * 640, dtype="int16")
                    if len(wave) != len(images) * 640:
                        continue
                    features = mfcc(np.pad(wave, (0, 240)), 16000)[:len(images)*4]
                    speech = torch.as_tensor(features, dtype=torch.float32, device=device)[None]
                    faces = torch.as_tensor(images, dtype=torch.float32, device=device)[None]
                    joint, _ = model(speech, faces)
                    probability = classifier(joint).softmax(-1)[:, 1].median().item()
                    scores[face["face_id"]] = round(probability, 4)
                ranked = sorted(scores, key=scores.get, reverse=True)
                face_id = None
                if ranked and scores[ranked[0]] >= .8 and (
                    len(ranked) == 1 or scores[ranked[0]] - scores[ranked[1]] >= .2
                ):
                    face_id = ranked[0]
                observations.append(dict(time=stamp, speaker_id=speaker, face_id=face_id, scores=scores))
        return observations
