"""Detect faces with YuNet and associate SFace embeddings within this video."""
import os

import numpy as np


def match_frame(vectors, tracks, threshold):
    """Match detections to existing identities with a one-to-one global assignment."""
    vectors = [v / max(float(np.linalg.norm(v)), 1e-8) for v in vectors]
    assigned = {}
    if vectors and tracks:
        from scipy.optimize import linear_sum_assignment

        similarities = np.asarray(vectors) @ np.asarray([track["center"] for track in tracks]).T
        assignment_scores = np.where(similarities >= threshold, similarities, -2.0)
        detections, identities = linear_sum_assignment(-assignment_scores)
        assigned = {
            int(detection): (int(identity), float(similarities[detection, identity]))
            for detection, identity in zip(detections, identities, strict=True)
            if similarities[detection, identity] >= threshold
        }
    result = []
    for i, vector in enumerate(vectors):
        if i in assigned:
            j, score = assigned[i]
            tracks[j]["sum"] += vector
        else:
            j, score = len(tracks), None
            tracks.append({"sum": vector.copy(), "times": []})
        total = tracks[j]["sum"]
        tracks[j]["center"] = total / max(float(np.linalg.norm(total)), 1e-8)
        result.append((j, score))
    return result


def extract_features(samples, existing=None):
    import cv2
    from huggingface_hub import hf_hub_download

    out = dict(existing) if existing else {}
    missing = [path for path in sorted(samples) if path not in out]
    if not missing:
        return out
    detector_path = hf_hub_download("opencv/face_detection_yunet", "face_detection_yunet_2023mar.onnx",
                                    revision="3cc26e7f1014a5ee5d74a42acee58bafc9d0a310")
    encoder_path = hf_hub_download("opencv/face_recognition_sface", "face_recognition_sface_2021dec.onnx",
                                   revision="3d7082438a6e4551e840c9b2bb60b71e8da4b524")
    cv2.setNumThreads(2)
    detector = cv2.FaceDetectorYN.create(detector_path, "", (320, 320), 0.85)
    encoder = cv2.FaceRecognizerSF.create(encoder_path, "")
    for path in missing:
        frame = cv2.imread(str(path))
        height, width = frame.shape[:2]
        detector.setInputSize((width, height))
        _, detected = detector.detect(frame)
        faces = [] if detected is None else detected
        vectors = [encoder.feature(encoder.alignCrop(frame, face)).flatten() for face in faces]
        out[path] = (width, height, faces, vectors)
    return out


def lock_faces(samples, precomputed=None):
    from pathlib import Path

    threshold = float(os.getenv("FACE_SIMILARITY") or 0.45)
    if not 0 < threshold < 1:
        raise ValueError("FACE_SIMILARITY must be between zero and one")
    features = extract_features(samples, precomputed)
    tracks, seen = [], {}
    for path in sorted(samples):
        width, height, faces, vectors = features[path]
        candidates = []
        stamp = int(Path(path).stem) / 2
        for face, (idx, score) in zip(faces, match_frame(vectors, tracks, threshold), strict=True):
            x, y, w, h = map(float, face[:4])
            tracks[idx]["times"].append(stamp)
            candidates.append({"face_id": f"face_{idx+1}", "similarity": None if score is None else round(score, 3),
                               "bbox": [round(x/width, 3), round(y/height, 3),
                                        round((x+w)/width, 3), round((y+h)/height, 3)]})
        seen[path] = candidates
    return seen, {f"face_{i+1}": {"times": track["times"]} for i, track in enumerate(tracks)}


_DEFAULT_LOCK_FACES = lock_faces
