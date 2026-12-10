"""Run Paddle in its own interpreter and CUDA allocator."""
import json
import sys
from pathlib import Path


def main():
    import cv2
    import paddle
    from paddleocr import PaddleOCR
    manifest, target, language = sys.argv[1:]
    if not paddle.is_compiled_with_cuda():
        raise RuntimeError("PaddleOCR requires the CUDA wheel")
    engine = PaddleOCR(device="gpu:1", lang=language, use_doc_orientation_classify=False,
                       use_doc_unwarping=False, use_textline_orientation=False)
    results = []
    try:
        for frames in json.loads(Path(manifest).read_text()):
            line = []
            for frame in frames:
                img = cv2.imread(frame["path"])
                crop = img[int(img.shape[0] * 0.55):]
                predictions = []
                for page in engine.predict(crop):
                    predictions.extend({"text": text, "score": round(float(score), 3)}
                                       for text, score in zip(page["rec_texts"], page["rec_scores"])
                                       if text.strip() and score >= 0.5)
                line.append({"time": frame["time"], "items": predictions})
            results.append(line)
        Path(target).write_text(json.dumps(results, ensure_ascii=False))
    finally:
        del engine
        paddle.device.cuda.empty_cache()


if __name__ == "__main__":
    main()
