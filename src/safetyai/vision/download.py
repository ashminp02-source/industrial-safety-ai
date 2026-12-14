# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Download the trained PPE detector from the GitHub Release (no GPU or training needed).

Usage::

    python -m safetyai.vision.download

Fetches ``ppe_outputs.zip`` (weights, ONNX export, metrics, training charts) and extracts
the model files into ``models/`` and the metrics into ``reports/``.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import urllib.request
import zipfile

from safetyai.config import MODELS_DIR, REPORTS_DIR, ROOT

RELEASE_URL = ("https://github.com/ashminp02-source/industrial-safety-ai/releases/download/"
               "ppe-yolo11s-v1/ppe_outputs.zip")
# SHA-256 of the release file. A .pt file can run code when it is loaded, so the download is
# used only if it matches exactly (protects against a changed or corrupted download).
RELEASE_SHA256 = "c32fe3bf517b40f134c6263a92c7a25777fe9662048a3b7bb5e36960bcb9219b"


def verify(payload: bytes, expected: str | None) -> None:
    if expected and hashlib.sha256(payload).hexdigest() != expected:
        raise ValueError("Downloaded file does not match the expected SHA-256; not using it.")


def download(url: str = RELEASE_URL, sha256: str | None = RELEASE_SHA256) -> list[str]:
    if not url.startswith("https://"):
        raise ValueError("Only https:// downloads are allowed")
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (https checked above)
        payload = resp.read()
    verify(payload, sha256)
    extracted = []
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for name in zf.namelist():
            if name.startswith(("models/", "reports/", "runs/")) and not name.endswith("/"):
                target = (ROOT / name).resolve()
                if ROOT.resolve() not in target.parents:  # refuse paths outside the project
                    raise ValueError(f"Unsafe path in archive: {name}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(zf.read(name))
                extracted.append(name)
    return extracted


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--url", default=RELEASE_URL)
    p.add_argument("--sha256", default=None,
                   help="Expected SHA-256 when using --url (default: the pinned release hash)")
    args = p.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    sha = args.sha256 or (RELEASE_SHA256 if args.url == RELEASE_URL else None)
    files = download(args.url, sha)
    print(f"Extracted {len(files)} files, including:")
    for f in files:
        if f.startswith(("models/", "reports/")):
            print("  ", f)


if __name__ == "__main__":
    main()
