"""GitHub.com Contents and Releases transport. All binary transfers are streamed."""
import base64
import copy
import hashlib
import json
import os
import random
import re
import tempfile
import time
from pathlib import Path
from urllib.parse import quote

import requests
from tqdm import tqdm

BRANCH = "pipeline-state"
ATTEMPTS = 6
TRANSIENT = {408, 429, 500, 502, 503, 504}


def job_id(value):
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,62}", value or ""):
        raise ValueError("job_id must match [a-z0-9][a-z0-9_-]{0,62}")
    return value


def pause(i, response=None):
    delay = min(30, 2**i) + random.random()
    if response is not None:
        wait = response.headers.get("Retry-After", "")
        if wait.isdigit():
            delay = max(delay, int(wait))
    time.sleep(delay)


class IncompleteDownload(Exception):
    pass


def checksum(path):
    with Path(path).open("rb") as stream:
        return "sha256:" + hashlib.file_digest(stream, "sha256").hexdigest()


class GitHub:
    def __init__(self):
        repo = os.environ["GITHUB_REPOSITORY"]
        if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo):
            raise ValueError("Invalid GITHUB_REPOSITORY")
        self.base = f"https://api.github.com/repos/{repo}"
        self.session = requests.Session()
        self.session.headers.update({
            "Authorization": "Bearer " + os.environ["GH_PAT_TOKEN"],
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        })

    def request(self, method, path, *, allowed=(), replay=True, **kwargs):
        url = path if path.startswith("https://uploads.github.com/") else self.base + path
        for i in range(ATTEMPTS):
            try:
                r = self.session.request(method, url, timeout=(15, 180), **kwargs)
                if r.status_code in allowed or r.ok:
                    return r
                limited = r.status_code == 403 and (
                    "Retry-After" in r.headers or r.headers.get("X-RateLimit-Remaining") == "0"
                )
                if not (r.status_code in TRANSIENT or limited) or not replay or i == ATTEMPTS - 1:
                    r.raise_for_status()
                r.close()
                pause(i, r)
            except (requests.ConnectionError, requests.Timeout):
                if not replay or i == ATTEMPTS - 1:
                    raise
                pause(i)

    def ensure_branch(self):
        ref = f"/git/ref/heads/{BRANCH}"
        if self.request("GET", ref, allowed=(404,)).ok:
            return
        default = self.request("GET", "").json()["default_branch"]
        head = self.request("GET", "/git/ref/heads/" + quote(default, safe="/")).json()
        r = self.request("POST", "/git/refs", json={
            "ref": f"refs/heads/{BRANCH}", "sha": head["object"]["sha"]
        }, allowed=(422,))
        if not r.ok and not self.request("GET", ref, allowed=(404,)).ok:
            r.raise_for_status()

    def _read(self, path):
        r = self.request("GET", "/contents/" + quote(path), params={"ref": BRANCH}, allowed=(404,))
        if r.status_code == 404:
            return None, None
        obj = r.json()
        if obj.get("encoding") == "base64":
            data = base64.b64decode(obj["content"])
        else:
            # Contents omits inline data above 1 MiB. Read the same immutable blob.
            data = self.request("GET", "/git/blobs/" + obj["sha"],
                                headers={"Accept": "application/vnd.github.raw+json"}).content
        return json.loads(data), obj["sha"]

    def read_json(self, path):
        data, sha = self._read(path)
        if sha is None:
            raise FileNotFoundError(f"{BRANCH}/{path}")
        return data

    def update_json(self, path, mutate):
        """Re-evaluate a pure transformation against the latest contents on conflict."""
        for i in range(ATTEMPTS):
            old, sha = self._read(path)
            new = mutate(copy.deepcopy(old))
            if old == new:
                return new
            raw = json.dumps(new, ensure_ascii=False, indent=2, allow_nan=False).encode() + b"\n"
            body = {"branch": BRANCH, "message": f"Update {path}",
                    "content": base64.b64encode(raw).decode()}
            if sha:
                body["sha"] = sha
            r = self.request("PUT", "/contents/" + quote(path), json=body, allowed=(409, 422))
            if r.ok:
                return new
            if i == ATTEMPTS - 1:
                r.raise_for_status()
            pause(i, r)

    def write_json(self, path, value):
        self.update_json(path, lambda _: value)

    def release(self, job, create=False):
        path = "/releases/tags/" + job_id(job)
        r = self.request("GET", path, allowed=(404,))
        if r.status_code == 404 and create:
            r = self.request("POST", "/releases", json={
                "tag_name": job, "name": job, "make_latest": "false"
            }, allowed=(422,))
            if r.status_code == 422:
                r = self.request("GET", path)
        r.raise_for_status()
        return r.json()

    def asset(self, release, name):
        page = 1
        while True:
            assets = self.request("GET", f"/releases/{release['id']}/assets",
                                  params={"page": page, "per_page": 100}).json()
            for asset in assets:
                if asset["name"] == name:
                    return asset
            if len(assets) < 100:
                return None
            page += 1

    def download(self, asset, dest):
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        for i in range(ATTEMPTS):
            tmp = None
            try:
                with self.request("GET", f"/releases/assets/{int(asset['id'])}", stream=True,
                                  headers={"Accept": "application/octet-stream"}) as r, \
                        tempfile.NamedTemporaryFile(dir=dest.parent, delete=False) as f, \
                        tqdm(total=asset["size"], unit="B", unit_scale=True, desc=dest.name) as bar:
                    tmp = Path(f.name)
                    digest = hashlib.sha256()
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
                        digest.update(chunk)
                        bar.update(len(chunk))
                if tmp.stat().st_size != asset["size"] or (
                    asset.get("digest") and "sha256:" + digest.hexdigest() != asset["digest"]
                ):
                    raise IncompleteDownload(f"Incomplete or corrupt asset: {dest.name}")
                tmp.replace(dest)
                return dest
            except (requests.ConnectionError, requests.Timeout, requests.exceptions.ChunkedEncodingError, IncompleteDownload):
                if i == ATTEMPTS - 1:
                    raise
                pause(i)
            finally:
                if tmp:
                    tmp.unlink(missing_ok=True)

    def upload(self, release, path, *, name=None, replace=False):
        path = Path(path)
        size = path.stat().st_size
        if not 0 < size < 2**31:
            raise ValueError(f"{path.name}: GitHub requires an asset smaller than 2 GiB")
        name = name or path.name
        digest = checksum(path)
        url = release["upload_url"].split("{", 1)[0]
        for i in range(ATTEMPTS):
            existing = self.asset(release, name)
            if existing:
                if existing["state"] == "uploaded":
                    match = existing.get("digest") == digest
                    if not existing.get("digest") and existing["size"] == size:
                        with tempfile.TemporaryDirectory() as tmp:
                            match = checksum(self.download(existing, Path(tmp) / name)) == digest
                    if match:
                        return existing
                    if not replace:
                        raise FileExistsError(f"Release already contains different {name}")
                self.request("DELETE", f"/releases/assets/{existing['id']}", allowed=(404,))
            try:
                with path.open("rb") as src, tqdm.wrapattr(
                    src, "read", total=size, desc=name, bytes=True
                ) as stream:
                    r = self.request("POST", url, replay=False, params={"name": name},
                                     headers={"Content-Type": "application/octet-stream",
                                              "Content-Length": str(size)}, data=stream,
                                     allowed=TRANSIENT | {422})
                if r.ok:
                    asset = r.json()
                    if asset["size"] != size or (asset.get("digest") and asset["digest"] != digest):
                        raise IOError(f"Upload verification failed for {name}")
                    return asset
                if i == ATTEMPTS - 1:
                    r.raise_for_status()
            except (requests.ConnectionError, requests.Timeout):
                if i == ATTEMPTS - 1:
                    raise
            pause(i)

    def dispatch(self, event, job):
        self.request("POST", "/dispatches", json={
            "event_type": event, "client_payload": {"job_id": job_id(job)}
        })


def asset_record(asset):
    return {k: asset.get(k) for k in ("id", "name", "size", "digest", "browser_download_url")}
