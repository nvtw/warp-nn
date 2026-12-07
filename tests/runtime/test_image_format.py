# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

import struct
import zlib

import numpy as np
import pytest

from warp_nn.runtime.formats.image import decode_png_rgb8, write_png_rgb8


def test_write_png_rgb8_roundtrip_payload(tmp_path):
    image = np.arange(3 * 4 * 3, dtype=np.uint8).reshape(3, 4, 3)
    path = tmp_path / "image.png"
    write_png_rgb8(path, image)
    data = path.read_bytes()
    assert data.startswith(b"\x89PNG\r\n\x1a\n")
    offset = 8
    chunks = {}
    while offset < len(data):
        size = struct.unpack(">I", data[offset : offset + 4])[0]
        kind = data[offset + 4 : offset + 8]
        chunks.setdefault(kind, b"")
        chunks[kind] += data[offset + 8 : offset + 8 + size]
        offset += 12 + size
    width, height, depth, color, _, _, interlace = struct.unpack(
        ">IIBBBBB", chunks[b"IHDR"]
    )
    assert (width, height, depth, color, interlace) == (4, 3, 8, 2, 0)
    raw = zlib.decompress(chunks[b"IDAT"])
    decoded = np.frombuffer(
        b"".join(raw[row * 13 + 1 : (row + 1) * 13] for row in range(3)),
        dtype=np.uint8,
    ).reshape(image.shape)
    np.testing.assert_array_equal(decoded, image)


def test_write_png_rgb8_rejects_implicit_conversion(tmp_path):
    with pytest.raises(TypeError, match="uint8"):
        write_png_rgb8(tmp_path / "bad.png", np.zeros((2, 2, 3), dtype=np.float32))


def test_decode_png_scanline_filters(tmp_path):
    image = np.random.default_rng(42).integers(256, size=(5, 8, 3), dtype=np.uint8)
    path = tmp_path / "filtered.png"
    write_png_rgb8(path, image)
    original = path.read_bytes()
    rows = image.reshape(5, -1).astype(int)
    filtered = bytearray()
    for mode, row in enumerate(rows):
        filtered.append(mode)
        for index, value in enumerate(row):
            left = row[index - 3] if index >= 3 else 0
            above = rows[mode - 1, index] if mode else 0
            upper_left = rows[mode - 1, index - 3] if mode and index >= 3 else 0
            paeth = min(
                (left, above, upper_left),
                key=lambda neighbor: abs(left + above - upper_left - neighbor),
            )
            predictor = (0, left, above, (left + above) // 2, paeth)[mode]
            filtered.append(int(value - predictor) % 256)
    payload = zlib.compress(filtered)
    kind = b"IDAT"
    chunk = struct.pack(">I", len(payload)) + kind + payload
    chunk += struct.pack(">I", zlib.crc32(kind + payload))
    np.testing.assert_array_equal(
        decode_png_rgb8(original[:33] + chunk + original[-12:]), image
    )
