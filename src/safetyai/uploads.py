# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
"""Safe handling of user uploads (dashboard and API).

Uploads are untrusted. These checks stop files that are too large, "decompression bomb"
images (a small file that decodes to a huge picture and fills the memory), CSV files with
too many rows, and names with characters that could break file paths or page layout.
"""

from __future__ import annotations

import io
import re

import numpy as np

MAX_IMAGE_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_IMAGE_PIXELS = 40_000_000  # 40 megapixels (e.g. 8000 x 5000)
MAX_VIDEO_BYTES = 200 * 1024 * 1024  # 200 MB
MAX_CSV_BYTES = 10 * 1024 * 1024  # 10 MB
MAX_CSV_ROWS = 100_000
MAX_NAME_LEN = 40


class UploadError(ValueError):
    """An upload was rejected. The message is safe to show to the user."""


def _mb(n: int) -> str:
    return f"{n / (1024 * 1024):.0f} MB"


def check_size(data: bytes, limit: int, what: str = "file") -> None:
    if len(data) > limit:
        raise UploadError(
            f"This {what} is too large ({_mb(len(data))}). The limit is {_mb(limit)}."
        )


def _image_size(data: bytes) -> tuple[int, int] | None:
    """Width and height from the file header, without decoding the pixels."""
    try:
        from PIL import Image
    except ImportError:
        return None
    try:
        with Image.open(io.BytesIO(data)) as im:
            return im.size
    except Exception:  # not an image PIL can read; cv2 decides below
        return None


def decode_image(
    data: bytes, max_bytes: int = MAX_IMAGE_BYTES, max_pixels: int = MAX_IMAGE_PIXELS
) -> np.ndarray:
    """Decode an uploaded JPG/PNG into a BGR array, or raise UploadError."""
    import cv2

    check_size(data, max_bytes, "photo")
    size = _image_size(data)
    if size and size[0] * size[1] > max_pixels:
        raise UploadError(
            f"This photo is too large ({size[0]} x {size[1]} pixels). "
            f"Please use a photo under {max_pixels // 1_000_000} megapixels."
        )
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise UploadError("This file is not a valid photo. Please upload a JPG or PNG.")
    if img.shape[0] * img.shape[1] > max_pixels:  # header check was not possible
        raise UploadError("This photo is too large. Please use a smaller photo.")
    return img


def read_csv_limited(data: bytes, max_bytes: int = MAX_CSV_BYTES, max_rows: int = MAX_CSV_ROWS):
    """Read an uploaded CSV with size and row limits, or raise UploadError."""
    import pandas as pd

    check_size(data, max_bytes, "CSV file")
    try:
        df = pd.read_csv(io.BytesIO(data), nrows=max_rows + 1)
    except (ValueError, UnicodeDecodeError, pd.errors.ParserError) as e:
        raise UploadError(f"Could not read this CSV file ({type(e).__name__}).") from e
    if len(df) > max_rows:
        raise UploadError(f"This CSV has more than {max_rows:,} rows. Please split it.")
    return df


def clean_name(text: str, default: str = "camera-1") -> str:
    """Camera or location name: letters, digits, space, dot, dash and underscore only."""
    cleaned = re.sub(r"[^A-Za-z0-9 ._-]+", "", text or "").strip(" .")[:MAX_NAME_LEN]
    return cleaned or default
