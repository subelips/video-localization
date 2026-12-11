"""Run Paddle in its own interpreter and CUDA allocator."""
import json
import os
import sys
import time
from pathlib import Path


def main():
    import cv2
    import paddle
    from paddleocr import PaddleOCR
    manifest, target, language = sys.argv[1:]
    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("PaddleOCR requires the CUDA wheel")
    batch_size = max(1, int(os.getenv("PADDLE_OCR_BATCH", "4")))
    config = {"batch_size": batch_size}
    started = time.perf_counter()
    engine = PaddleOCR(device="gpu:1", lang=language, paddlex_config=config,
                       use_doc_orientation_classify=False, use_doc_unwarping=False,
                       use_textline_orientation=False)
    print(f"TIMING visual.paddle_model_load seconds={time.perf_counter() - started:.3f}", flush=True)
    results = []
    try:
        frames = [group[0] if group else None for group in json.loads(Path(manifest).read_text())]
        crops, indexes = [], []
        for index, frame in enumerate(frames):
            if frame:
                img = cv2.imread(frame["path"])
                if img is not None:
                    crops.append(img[int(img.shape[0] * 0.55):])
                    indexes.append(index)
        ocr_items = [[] for _ in frames]
        started = time.perf_counter()
        for offset in range(0, len(crops), batch_size):
            batch = crops[offset:offset + batch_size]
            batch_indexes = indexes[offset:offset + batch_size]
            pages = engine.predict(batch)
            for index, page in zip(batch_indexes, pages, strict=True):
                predictions = []
                predictions.extend({"text": text, "score": round(float(score), 3)}
                                   for text, score in zip(page["rec_texts"], page["rec_scores"])
                                   if text.strip() and score >= 0.5)
                ocr_items[index] = predictions
        print(f"TIMING visual.paddle_inference seconds={time.perf_counter() - started:.3f}", flush=True)
        for frame, predictions in zip(frames, ocr_items, strict=True):
            results.append([{"time": frame["time"], "items": predictions}] if frame else [])
        Path(target).write_text(json.dumps(results, ensure_ascii=False))
    finally:
        del engine
        paddle.device.cuda.empty_cache()


if __name__ == "__main__":
    main()
