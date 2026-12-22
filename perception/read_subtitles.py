"""Run Paddle in its own interpreter and CUDA allocator."""
import json
import os
import sys
import time
from pathlib import Path


def _norm_box(box, width, height):
    x1, y1, x2, y2 = (float(v) for v in box)
    return [round(max(0.0, min(1.0, x1 / width)), 3),
            round(max(0.0, min(1.0, y1 / height)), 3),
            round(max(0.0, min(1.0, x2 / width)), 3),
            round(max(0.0, min(1.0, y2 / height)), 3)]


def _poly_box(poly, width, height):
    xs = [float(pt[0]) for pt in poly]
    ys = [float(pt[1]) for pt in poly]
    return _norm_box((min(xs), min(ys), max(xs), max(ys)), width, height)


def main():
    import_started = time.perf_counter()
    import cv2
    import numpy as np
    import paddle
    from paddleocr import PaddleOCR
    print(f"TIMING visual.paddle_import seconds={time.perf_counter() - import_started:.3f}", flush=True)
    manifest, target, language = sys.argv[1:4]
    wait_manifest = "--wait-manifest" in sys.argv[4:]
    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("PaddleOCR requires the CUDA wheel")
    batch_size = max(1, int(os.getenv("PADDLE_OCR_BATCH", "32")))
    started = time.perf_counter()
    engine = PaddleOCR(device="gpu:1", lang=language,
                       use_doc_orientation_classify=False, use_doc_unwarping=False,
                       use_textline_orientation=False)
    print(f"TIMING visual.paddle_model_load seconds={time.perf_counter() - started:.3f}", flush=True)
    results = []
    try:
        if wait_manifest:
            wait_started = time.perf_counter()
            manifest_path = Path(manifest)
            while not manifest_path.is_file():
                if time.perf_counter() - wait_started > 180:
                    raise TimeoutError(f"Timed out waiting for OCR manifest: {manifest}")
                time.sleep(0.05)
        read_started = time.perf_counter()
        frames = [group[0] if group else None for group in json.loads(Path(manifest).read_text())]
        crops, indexes, dims = [], [], {}
        reuse_of = {}
        prev_thumb, prev_mask, prev_dilated, prev_index, reuse_streak = None, None, None, None, 0
        glyph_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        valid_indexes = []
        for index, frame in enumerate(frames):
            if not frame:
                continue
            img = cv2.imread(frame["path"])
            if img is None:
                continue
            h, w = img.shape[:2]
            if max(h, w) > 640:
                scale = 640 / max(h, w)
                img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))),
                                 interpolation=cv2.INTER_AREA)
            valid_indexes.append(index)
            dims[index] = (img.shape[1], img.shape[0])
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            thumb = cv2.resize(gray, (90, 160)).astype(np.int16)
            gh, gw = gray.shape[:2]
            if max(gh, gw) > 320:
                ms = 320 / max(gh, gw)
                gray_s = cv2.resize(gray, (max(1, round(gw * ms)), max(1, round(gh * ms))),
                                    interpolation=cv2.INTER_AREA)
            else:
                gray_s = gray
            tophat = cv2.morphologyEx(gray_s, cv2.MORPH_TOPHAT, glyph_kernel)
            mask = ((gray_s > 200) & (tophat > 42)).astype(np.uint8)
            dilated = cv2.dilate(mask, dilate_kernel)
            same_luma = (prev_thumb is not None and thumb.shape == prev_thumb.shape
                         and np.percentile(np.abs(thumb - prev_thumb), 99.5) < 8)
            same_glyph = (
                prev_mask is not None
                and mask.shape == prev_mask.shape
                and float(np.mean((mask & (1 - prev_dilated)) | (prev_mask & (1 - dilated)))) < 0.0016
            )
            if reuse_streak < 8 and (same_luma or same_glyph):
                reuse_of[index] = prev_index
                reuse_streak += 1
            else:
                crops.append(img)
                indexes.append(index)
                prev_thumb, prev_mask, prev_dilated, prev_index = thumb, mask, dilated, index
                reuse_streak = 0
        print(f"TIMING visual.paddle_read seconds={time.perf_counter() - read_started:.3f}", flush=True)
        ocr_items = [[] for _ in frames]
        upper_boxes = [[] for _ in frames]
        started = time.perf_counter()
        for offset in range(0, len(crops), batch_size):
            batch = crops[offset:offset + batch_size]
            batch_indexes = indexes[offset:offset + batch_size]
            pages = engine.predict(batch)
            for index, page in zip(batch_indexes, pages, strict=True):
                width, height = dims[index]
                texts = page.get("rec_texts") if "rec_texts" in page else []
                scores = page.get("rec_scores") if "rec_scores" in page else []
                raw_boxes = page.get("rec_boxes") if "rec_boxes" in page else None
                raw_polys = page.get("dt_polys") if "dt_polys" in page else None
                text_boxes = None
                if raw_boxes is not None and len(raw_boxes) == len(texts):
                    text_boxes = [_norm_box(b, width, height) for b in raw_boxes]
                elif raw_polys is not None and len(raw_polys) == len(texts):
                    text_boxes = [_poly_box(p, width, height) for p in raw_polys]
                predictions = []
                for pos, (text, score) in enumerate(zip(texts, scores)):
                    if text.strip() and score >= 0.5:
                        entry = {"text": text, "score": round(float(score), 3)}
                        if text_boxes is not None:
                            entry["box"] = text_boxes[pos]
                        predictions.append(entry)
                ocr_items[index] = predictions
                # Record all detected boxes regardless of rec_score so vertical cards are flagged.
                all_boxes = []
                if raw_boxes is not None and len(raw_boxes) > 0:
                    all_boxes = [_norm_box(b, width, height) for b in raw_boxes]
                elif raw_polys is not None and len(raw_polys) > 0:
                    all_boxes = [_poly_box(p, width, height) for p in raw_polys]
                upper = []
                for x1, y1, x2, y2 in all_boxes:
                    if y1 < 0.50 and (y1 + y2) / 2 < 0.52:
                        upper.append((round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)))
                upper_boxes[index] = upper
        for index, source in reuse_of.items():
            ocr_items[index] = ocr_items[source]
            upper_boxes[index] = upper_boxes[source]
        print(f"TIMING visual.paddle_inference seconds={time.perf_counter() - started:.3f} unique={len(crops)} reused={len(reuse_of)}", flush=True)
        box_counts = {}
        for index in valid_indexes:
            for key in set(upper_boxes[index]):
                box_counts[key] = box_counts.get(key, 0) + 1
        persistent = {key for key, count in box_counts.items()
                      if len(valid_indexes) >= 12 and count >= 0.3 * len(valid_indexes)}
        for index, (frame, predictions) in enumerate(zip(frames, ocr_items, strict=True)):
            if frame:
                scene_box = any(key not in persistent for key in upper_boxes[index])
                results.append([{"time": frame["time"], "items": predictions, "scene_box": scene_box}])
            else:
                results.append([])
        Path(target).write_text(json.dumps(results, ensure_ascii=False))
    finally:
        del engine
        paddle.device.cuda.empty_cache()


if __name__ == "__main__":
    main()
