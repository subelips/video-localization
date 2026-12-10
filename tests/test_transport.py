import hashlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from core.github_sync import GitHub
from core.telegram_notifier import error_text


def test_traceback_redacts_secrets(monkeypatch):
    monkeypatch.setenv("GH_PAT_TOKEN", "sample-token")
    detail = error_text(ValueError("sample-token https://storage.test/file?token=signed_value"))
    assert "sample-token" not in detail and "signed_value" not in detail


def test_release_retry_stream_digest_and_atomic_download(tmp_path, monkeypatch):
    state = {"asset": None, "posts": 0, "downloads": 0}
    payload = bytes(range(256))*9000
    digest = "sha256:" + hashlib.sha256(payload).hexdigest()

    class Server(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def reply(self, code, data):
            self.send_response(code)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_POST(self):
            assert self.path.startswith("/upload?name=source.mp4")
            assert self.rfile.read(int(self.headers["Content-Length"])) == payload
            state["posts"] += 1
            state["asset"] = dict(id=42, state="uploaded", name="source.mp4", size=len(payload), digest=digest)
            # Simulate a lost success response after the server committed the bytes.
            self.reply(502, b"bad gateway")

        def do_GET(self):
            if self.path.startswith("/releases/7/assets?"):
                self.reply(200, json.dumps([state["asset"]] if state["asset"] else []).encode())
            else:
                assert self.path == "/releases/assets/42"
                state["downloads"] += 1
                self.reply(200, payload[:-1] if state["downloads"] == 1 else payload)

    monkeypatch.setenv("GITHUB_REPOSITORY", "test/test")
    monkeypatch.setenv("GH_PAT_TOKEN", "test-token")
    monkeypatch.setattr("core.github_sync.pause", lambda *a: None)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Server)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        gh = GitHub()
        gh.base = f"http://127.0.0.1:{server.server_port}"
        source = tmp_path / "source.mp4"
        source.write_bytes(payload)
        asset = gh.upload({"id": 7, "upload_url": "/upload"}, source)
        assert asset["digest"] == digest and state["posts"] == 1
        dest = gh.download(asset, tmp_path / "recovered.mp4")
        assert dest.read_bytes() == payload and state["downloads"] == 2
        assert len(list(tmp_path.iterdir())) == 2
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
