# SPDX-License-Identifier: AGPL-3.0-only
# Copyright (C) 2026 ashminp02
import cv2
import numpy as np
import pytest

from safetyai.uploads import (
    UploadError,
    check_size,
    clean_name,
    decode_image,
    read_csv_limited,
)
from safetyai.vision.download import verify


def _png(w: int, h: int) -> bytes:
    ok, buf = cv2.imencode(".png", np.zeros((h, w, 3), np.uint8))
    assert ok
    return buf.tobytes()


def test_decode_valid_image():
    img = decode_image(_png(64, 48))
    assert img.shape == (48, 64, 3)


def test_rejects_non_image():
    with pytest.raises(UploadError, match="not a valid photo"):
        decode_image(b"<script>alert(1)</script>")


def test_rejects_too_many_pixels():
    with pytest.raises(UploadError, match="too large"):
        decode_image(_png(200, 200), max_pixels=10_000)


def test_rejects_too_many_bytes():
    with pytest.raises(UploadError, match="too large"):
        check_size(b"x" * 101, 100, "photo")


def test_csv_row_limit():
    data = b"a,b\n" + b"1,2\n" * 11
    assert len(read_csv_limited(data, max_rows=20)) == 11
    with pytest.raises(UploadError, match="more than 10 rows"):
        read_csv_limited(data, max_rows=10)


def test_csv_garbage():
    with pytest.raises(UploadError):
        read_csv_limited(b"\xff\xfe\x00\x00garbage")


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("gate-1", "gate-1"),
        ("../../etc/passwd", "etcpasswd"),
        ("<img src=x onerror=alert(1)>", "img srcx onerroralert1"),
        ("", "camera-1"),
        ("x" * 100, "x" * 40),
    ],
)
def test_clean_name(raw, expected):
    assert clean_name(raw) == expected


def test_download_hash_check():
    verify(b"abc", None)  # no hash given: accepted
    with pytest.raises(ValueError, match="SHA-256"):
        verify(b"abc", "0" * 64)
