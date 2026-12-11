"""Small machine-readable timing events for notebook and worker logs."""
import json
import os
import time
from contextlib import contextmanager


@contextmanager
def measure(name):
    started = time.perf_counter()
    try:
        yield
    finally:
        event = {
            "event": "timing",
            "name": name,
            "seconds": round(time.perf_counter() - started, 3),
            "pid": os.getpid(),
        }
        print("TIMING " + json.dumps(event, ensure_ascii=False), flush=True)
