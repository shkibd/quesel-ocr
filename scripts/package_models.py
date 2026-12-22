#!/usr/bin/env python3
"""Package the model directories the profiles use as release archives and write the manifest.

For every model directory named in engine/profiles/*.txt (a profile value that is a
directory under --src), writes DIST/<archive>.zip (deterministic: sorted entries, fixed
timestamps; symlinks followed) holding the directory's files plus a generated README.md and
its LICENSE, and writes models/manifest.json (format: models/README.md).

Usage:
  scripts/package_models.py --src /path/to/models --version 2026.12.19 --out dist/
"""
from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import os
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIXED_TIME = (2020, 1, 1, 0, 0, 0)
SKIP = {"README", "README.md"}  # replaced by the generated README.md

TESS_SCRIPT = {
    "armenian": "Armenian", "bengali": "Bengali", "ethiopic": "Ethiopic", "georgian": "Georgian",
    "gujarati": "Gujarati", "gurmukhi": "Gurmukhi", "hebrew": "Hebrew", "kannada": "Kannada",
    "khmer": "Khmer", "lao": "Lao", "malayalam": "Malayalam", "myanmar": "Myanmar",
    "oriya": "Oriya", "sinhala": "Sinhala", "tamil": "Tamil", "telugu": "Telugu",
    "tibetan": "Tibetan",
}


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def profile_dirs(src: str) -> dict[str, list[str]]:
    """model dir -> profiles that name it."""
    used: dict[str, list[str]] = {}
    pdir = os.path.join(ROOT, "engine", "profiles")
    for name in sorted(os.listdir(pdir)):
        if not name.endswith(".txt"):
            continue
        prof = name[:-4]
        with open(os.path.join(pdir, name), encoding="utf-8") as f:
            for line in f:
                parts = line.split("#", 1)[0].split()
                if len(parts) < 2:
                    continue
                name = parts[1].split("=", 1)[-1]  # "--lang-rec vie=tess_vie" names tess_vie
                if os.path.isdir(os.path.join(src, name)):
                    used.setdefault(name, [])
                    if prof not in used[name]:
                        used[name].append(prof)
    return used


def meta_for(catalog: dict, name: str) -> dict:
    models = catalog["models"]
    if name in models:
        return dict(models[name])
    for pat, m in models.items():
        if "*" in pat and fnmatch.fnmatch(name, pat):
            m = dict(m)
            leaf = name.rsplit("/", 1)[-1]
            script = leaf[4:] if leaf.startswith("ocr-") else leaf
            fill = {"script": script.capitalize(), "lang": TESS_SCRIPT.get(script, script)}
            for k in ("purpose", "source", "changes"):
                m[k] = m[k].format(**fill)
            return m
    raise SystemExit(f"no catalog entry for model directory {name}")


def readme(name: str, m: dict, version: str, files: list[dict]) -> str:
    lines = [f"# {name}", "", f"Part of the quesel_ocr model release {version}.", "",
             f"- Purpose: {m['purpose']}", f"- Source: {m['source']}",
             f"- Changes: {m['changes']}", f"- Licence: {m['licence']}",
             f"- Used by profiles: {', '.join(m['profiles'])}",
             f"- Required: {'yes' if m['required'] else 'no (optional; see missing_models)'}",
             "", "Files:", ""]
    lines += [f"- `{f['path']}` {f['size']} bytes, sha256 {f['sha256']}" for f in files]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="model root the profiles were tuned with")
    ap.add_argument("--version", required=True, help="release version, e.g. 2026.12.19")
    ap.add_argument("--out", required=True, help="directory for the .zip archives")
    ap.add_argument("--engine-commit", default="", help="engine commit these models go with")
    a = ap.parse_args()

    catalog = json.load(open(os.path.join(ROOT, "models", "catalog.json"), encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    used = profile_dirs(a.src)
    entries = []
    for name in sorted(used):
        m = meta_for(catalog, name)
        m["profiles"] = sorted(used[name], key=["fast", "best", "accurate"].index)
        d = os.path.join(a.src, name)
        files = []
        for root, _, fnames in os.walk(d, followlinks=True):
            for fn in fnames:
                full = os.path.join(root, fn)
                rel = os.path.relpath(full, d).replace(os.sep, "/")
                if rel in SKIP:
                    continue
                files.append({"path": rel, "size": os.path.getsize(full),
                              "sha256": sha256_file(full), "_full": full})
        files.sort(key=lambda f: f["path"])
        lic_path = os.path.join(ROOT, "LICENSES", f"{m['licence']}.txt")
        if not os.path.isfile(lic_path):
            raise SystemExit(f"missing licence text {lic_path}")
        extra = {"README.md": readme(name, m, a.version,
                                     [{k: v for k, v in f.items() if k != '_full'} for f in files]).encode(),
                 "LICENSE": open(lic_path, "rb").read()}
        archive = name.replace("/", "__") + ".zip"
        zpath = os.path.join(a.out, archive)
        with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for f in files:
                zi = zipfile.ZipInfo(f["path"], FIXED_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                with open(f["_full"], "rb") as fh:
                    z.writestr(zi, fh.read())
            for k in sorted(extra):
                zi = zipfile.ZipInfo(k, FIXED_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zi.external_attr = 0o644 << 16
                z.writestr(zi, extra[k])
        entries.append({
            "name": name,
            "archive": archive,
            "archive_size": os.path.getsize(zpath),
            "archive_sha256": sha256_file(zpath),
            "unpacked_size": sum(f["size"] for f in files),
            "required": m["required"],
            "profiles": m["profiles"],
            "purpose": m["purpose"],
            "licence": m["licence"],
            "source": m["source"],
            "files": [{k: v for k, v in f.items() if k != "_full"} for f in files],
        })
        print(f"{archive:40s} {entries[-1]['archive_size'] / 1e6:7.2f} MB")

    profiles = {}
    pdir = os.path.join(ROOT, "engine", "profiles")
    for prof in ("fast", "best", "accurate"):
        p = os.path.join(pdir, prof + ".txt")
        profiles[prof] = {
            "file": f"engine/profiles/{prof}.txt",
            "sha256": sha256_file(p),
            "models": [e["name"] for e in entries if prof in e["profiles"]],
            "download_size": sum(e["archive_size"] for e in entries if prof in e["profiles"]),
        }
    # Profiles as their own archive, so a release can change flags without an app update.
    ppath = os.path.join(a.out, "profiles.zip")
    with zipfile.ZipFile(ppath, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for prof in ("fast", "best", "accurate"):
            zi = zipfile.ZipInfo(prof + ".txt", FIXED_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, open(os.path.join(pdir, prof + ".txt"), "rb").read())
    manifest = {
        "format": 1,
        "version": a.version,
        "release_tag": f"models-{a.version}",
        "engine_commit": a.engine_commit,
        "url_template": "https://github.com/{owner}/{repo}/releases/download/{release_tag}/{archive}",
        "default_profile": "best",
        "profiles_archive": {"archive": "profiles.zip", "archive_size": os.path.getsize(ppath),
                             "archive_sha256": sha256_file(ppath)},
        "profiles": profiles,
        "models": entries,
    }
    out = os.path.join(ROOT, "models", "manifest.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=1, ensure_ascii=False)
        f.write("\n")
    total = sum(e["archive_size"] for e in entries)
    print(f"{len(entries)} archives, {total / 1e6:.1f} MB; wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
