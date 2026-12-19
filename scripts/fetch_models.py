#!/usr/bin/env python3
"""Download the model archives a profile needs and unpack them into a model root.

Reads models/manifest.json, downloads each archive from the GitHub release (or from a local
directory / other base URL), checks the archive's and every file's sha256, and unpacks it
into MODEL_ROOT/<name>/. Archives already unpacked with matching hashes are skipped. This is
the reference for the app's own downloader (format: models/README.md).

Usage:
  scripts/fetch_models.py --repo shkibd/quesel-ocr --profile best --out models_dl
  scripts/fetch_models.py --base-url /path/to/release/dir --profile all --out models_dl
Then: quesel_ocr_cli --profile engine/profiles/best.txt --model-root models_dl ...
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import urllib.request
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get(url_or_path: str) -> bytes:
    if os.path.exists(url_or_path):
        with open(url_or_path, "rb") as f:
            return f.read()
    with urllib.request.urlopen(url_or_path, timeout=120) as r:
        return r.read()


def installed(entry: dict, root: str) -> bool:
    d = os.path.join(root, entry["name"])
    return all(os.path.isfile(os.path.join(d, f["path"])) and
               os.path.getsize(os.path.join(d, f["path"])) == f["size"] and
               sha256_file(os.path.join(d, f["path"])) == f["sha256"] for f in entry["files"])


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--repo", help="GitHub OWNER/REPO that hosts the release")
    src.add_argument("--base-url", help="URL or local directory holding the archives")
    ap.add_argument("--manifest", default=os.path.join(ROOT, "models", "manifest.json"))
    ap.add_argument("--profile", default="best", help="fast | best | accurate | all")
    ap.add_argument("--required-only", action="store_true", help="only the required models")
    ap.add_argument("--out", required=True, help="model root to unpack into")
    a = ap.parse_args()

    man = json.load(open(a.manifest, encoding="utf-8"))
    if man.get("format") != 1:
        raise SystemExit(f"unsupported manifest format {man.get('format')}")
    want = man["models"]
    if a.profile != "all":
        if a.profile not in man["profiles"]:
            raise SystemExit(f"unknown profile {a.profile}")
        names = set(man["profiles"][a.profile]["models"])
        want = [e for e in want if e["name"] in names]
    if a.required_only:
        want = [e for e in want if e["required"]]

    def url(archive: str) -> str:
        if a.base_url:
            base = a.base_url.rstrip("/")
            return os.path.join(base, archive) if os.path.isdir(base) else f"{base}/{archive}"
        owner, repo = a.repo.split("/", 1)
        return man["url_template"].format(owner=owner, repo=repo,
                                          release_tag=man["release_tag"], archive=archive)

    os.makedirs(a.out, exist_ok=True)
    for e in want:
        if installed(e, a.out):
            print(f"ok   {e['name']}")
            continue
        data = get(url(e["archive"]))
        if len(data) != e["archive_size"] or sha256_bytes(data) != e["archive_sha256"]:
            raise SystemExit(f"archive {e['archive']}: size or sha256 mismatch")
        dest = os.path.join(a.out, e["name"])
        tmp = dest + ".part"
        shutil.rmtree(tmp, ignore_errors=True)
        os.makedirs(tmp)
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            for n in z.namelist():
                if n.startswith("/") or ".." in n.split("/"):
                    raise SystemExit(f"bad path {n} in {e['archive']}")
            z.extractall(tmp)
        for f in e["files"]:
            p = os.path.join(tmp, f["path"])
            if os.path.getsize(p) != f["size"] or sha256_file(p) != f["sha256"]:
                raise SystemExit(f"{e['name']}/{f['path']}: sha256 mismatch after unpacking")
        shutil.rmtree(dest, ignore_errors=True)
        os.makedirs(os.path.dirname(dest) or ".", exist_ok=True)
        os.rename(tmp, dest)
        print(f"got  {e['name']} ({e['archive_size'] / 1e6:.1f} MB)")
    print(f"{len(want)} model directories in {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
