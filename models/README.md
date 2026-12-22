# Model release format

The models are not stored in git. Each release is a GitHub release with the tag
`models-<version>` (for example `models-2026.12.22.2`) whose assets are one zip archive per
model directory plus `profiles.zip`. `manifest.json` in this directory describes the release
that matches this commit of the engine.

## manifest.json (format 1)

```jsonc
{
  "format": 1,                       // bump = incompatible change; refuse unknown formats
  "version": "2026.12.22.2",
  "release_tag": "models-2026.12.22.2",
  "engine_commit": "...",            // engine commit the models were measured with
  "url_template": "https://github.com/{owner}/{repo}/releases/download/{release_tag}/{archive}",
  "default_profile": "best",
  "profiles_archive": {"archive": "profiles.zip", "archive_size": 3348, "archive_sha256": "..."},
  "profiles": {
    "best": {"file": "engine/profiles/best.txt", "sha256": "...",
             "models": ["ckb28_rec", "lex_ar_v1", ...],     // directories this profile names
             "download_size": 140325292}                     // sum of their archive sizes
  },
  "models": [
    {
      "name": "v5_packs_ip/ocr-arabic",                       // directory under the model root
      "archive": "v5_packs_ip__ocr-arabic.zip",              // release asset ("/" -> "__")
      "archive_size": 7310000, "archive_sha256": "...",
      "unpacked_size": 7740000,
      "required": false,                                      // true: Engine::init needs it
      "profiles": ["fast", "best", "accurate"],
      "purpose": "...", "licence": "Apache-2.0", "source": "...",
      "files": [{"path": "rec.bin", "size": 7721000, "sha256": "..."}, ...]
    }
  ]
}
```

Each archive unpacks into `<model root>/<name>/` (entries are relative to that directory) and
also holds a `README.md` (purpose, source, changes, licence) and the `LICENSE` text; the engine
ignores both.

## Download steps for an app

1. Read `manifest.json` (ship it with the app, or fetch it from the repository at the
   release's commit). Refuse `format` values you do not know.
2. Pick the profile (`best` by default, `fast` on weak phones) and take its `models` list.
3. For each directory, required ones first: skip it when every file in `files` exists with the
   listed size (and, once after download, sha256). Otherwise download
   `url_template` with `owner`, `repo` (`shkibd`, `quesel-ocr`), `release_tag` and
   `archive` filled in, check
   `archive_size` and `archive_sha256`, unpack into a temporary directory next to the target,
   check every file's size and sha256, then rename it to `<model root>/<name>`.
4. Start the engine once the required directories are present
   (`load_profile(profile, model_root)`, `apply_device_defaults`, `Engine::init`). Optional
   directories can arrive later: `ImageResult::missing_models` names the ones an image needed;
   after they arrive, call `Engine::init` again.
5. A new release is a new `models-<version>` tag with its own manifest. Directory names
   change when the content of a model changes (for example `lex_ckb_v2`), so files of an older
   release are never overwritten in place; delete directories no profile names any more.

`scripts/fetch_models.py` implements steps 1-3 for a desktop or CI checkout.

## Building a release (maintainers)

```sh
scripts/package_models.py --src /path/to/models --version 2026.12.22 \
    --out dist/models-2026.12.22 --engine-commit $(git rev-parse HEAD)
# upload dist/models-2026.12.22/* as the assets of the release models-2026.12.22,
# commit models/manifest.json
```

Archives are deterministic (sorted entries, fixed timestamps), so re-packaging unchanged
models gives byte-identical archives. Model metadata (purpose, source, licence) lives in
`catalog.json`.

## Models in this release

See `docs/INTEGRATION.md` section 5 for the table with sizes and licences, and
`docs/MODEL-CHANGES.md` for every change made to a stock model.
