"""Download the trained PPE detector from the GitHub Release (no GPU or training needed).

Usage::

    python -m safetyai.vision.download

Fetches ``ppe_outputs.zip`` (weights, ONNX export, metrics, training charts) and extracts
the model files into ``models/`` and the metrics into ``reports/``.
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile

from safetyai.config import MODELS_DIR, REPORTS_DIR, ROOT

RELEASE_URL = ("https://github.com/ashminp02-source/industrial-safety-ai/releases/download/"
               "ppe-yolo11s-v1/ppe_outputs.zip")


def download(url: str = RELEASE_URL) -> list[str]:
    with urllib.request.urlopen(url, timeout=300) as resp:  # noqa: S310 (fixed https URL)
        payload = resp.read()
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
    args = p.parse_args()
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    files = download(args.url)
    print(f"Extracted {len(files)} files, including:")
    for f in files:
        if f.startswith(("models/", "reports/")):
            print("  ", f)


if __name__ == "__main__":
    main()
