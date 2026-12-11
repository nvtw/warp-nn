# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free image file input and output."""

from __future__ import annotations

from io import BytesIO
import struct
import zlib
from pathlib import Path

import numpy as np


def _paeth(left: int, above: int, upper_left: int) -> int:
    horizontal = above - upper_left
    vertical = left - upper_left
    left_distance = abs(horizontal)
    above_distance = abs(vertical)
    diagonal_distance = abs(horizontal + vertical)
    if left_distance <= above_distance and left_distance <= diagonal_distance:
        return left
    if above_distance <= diagonal_distance:
        return above
    return upper_left


def decode_png_rgb8(data: bytes, label="PNG", *, maximum_pixels=None) -> np.ndarray:
    """Decode non-interlaced 8-bit PNG bytes as RGB."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"'{label}' is not a PNG image")
    offset = 8
    payload = []
    palette = None
    width = height = color = None
    while offset + 12 <= len(data):
        length = struct.unpack_from(">I", data, offset)[0]
        kind = data[offset + 4 : offset + 8]
        chunk = data[offset + 8 : offset + 8 + length]
        if offset + 12 + length > len(data):
            raise ValueError(f"PNG '{label}' is truncated")
        if kind == b"IHDR":
            width, height, depth, color, compression, filtering, interlace = (
                struct.unpack(">IIBBBBB", chunk)
            )
            if (
                depth != 8
                or color not in (0, 2, 3, 4, 6)
                or compression
                or filtering
                or interlace
            ):
                raise ValueError("only non-interlaced 8-bit PNG images are supported")
        elif kind == b"PLTE":
            if not chunk or len(chunk) % 3 or len(chunk) > 256 * 3:
                raise ValueError(f"PNG {label!r} has an invalid palette")
            palette = np.frombuffer(chunk, dtype=np.uint8).reshape(-1, 3).copy()
        elif kind == b"IDAT":
            payload.append(chunk)
        elif kind == b"IEND":
            break
        offset += 12 + length
    if width is None or not payload:
        raise ValueError(f"PNG '{label}' has no image data")
    if min(width, height) < 1 or (
        maximum_pixels is not None and width * height > maximum_pixels
    ):
        raise ValueError(f"PNG '{label}' has unsupported dimensions")
    channels = {0: 1, 2: 3, 3: 1, 4: 2, 6: 4}[color]
    stride = width * channels
    size = height * (stride + 1)
    inflater = zlib.decompressobj()
    raw = inflater.decompress(b"".join(payload), size + 1)
    if len(raw) != size or not inflater.eof:
        raise ValueError(f"PNG '{label}' has an unexpected data size")
    rows = np.empty((height, stride), dtype=np.uint8)
    cursor = 0
    previous = bytes(stride)
    for row in range(height):
        filter_type = raw[cursor]
        scan = raw[cursor + 1 : cursor + 1 + stride]
        cursor += stride + 1
        if filter_type == 1:
            scan = (
                np.frombuffer(scan, dtype=np.uint8)
                .reshape(-1, channels)
                .cumsum(axis=0, dtype=np.uint8)
                .tobytes()
            )
        elif filter_type == 2:
            scan = (
                np.frombuffer(scan, dtype=np.uint8)
                + np.frombuffer(previous, dtype=np.uint8)
            ).tobytes()
        elif filter_type == 3:
            scan = bytearray(scan)
            for index in range(channels):
                scan[index] = (scan[index] + previous[index] // 2) & 255
            for index in range(channels, stride):
                scan[index] = (
                    scan[index] + (scan[index - channels] + previous[index]) // 2
                ) & 255
        elif filter_type == 4:
            scan = bytearray(scan)
            for index in range(channels):
                scan[index] = (scan[index] + previous[index]) & 255
            for index in range(channels, stride):
                scan[index] = (
                    scan[index]
                    + _paeth(
                        scan[index - channels],
                        previous[index],
                        previous[index - channels],
                    )
                ) & 255
        elif filter_type != 0:
            raise ValueError(f"PNG '{label}' uses invalid filter {filter_type}")
        rows[row] = np.frombuffer(scan, dtype=np.uint8)
        previous = scan
    pixels = rows.reshape(height, width, channels)
    if color == 3:
        if palette is None:
            raise ValueError(f"indexed PNG {label!r} has no palette")
        indices = pixels[..., 0]
        if int(indices.max(initial=0)) >= len(palette):
            raise ValueError(f"indexed PNG {label!r} references a missing color")
        return palette[indices].copy()
    if color in (0, 4):
        return np.repeat(pixels[..., :1], 3, axis=2)
    return pixels[..., :3].copy()


def decode_photo_rgb8(
    data: bytes, image_format: str, *, maximum_pixels: int
) -> np.ndarray:
    """Decode a bounded, single-frame JPEG or WebP with the optional decoder."""
    try:
        from PIL import Image, ImageOps
    except ImportError as error:
        raise ValueError(
            "JPEG and WebP require Pillow on the server; send PNG instead or install warp-nn[vision]"
        ) from error

    try:
        with Image.open(BytesIO(data), formats=[image_format]) as image:
            if min(image.size) < 1 or image.width * image.height > maximum_pixels:
                raise ValueError("image exceeds the decoded pixel limit")
            if getattr(image, "is_animated", False):
                raise ValueError("animated images are unsupported")
            return np.array(ImageOps.exif_transpose(image).convert("RGB"))
    except Image.DecompressionBombError as error:
        raise ValueError("image exceeds the decoded pixel limit") from error
    except OSError as error:
        raise ValueError(f"invalid {image_format} image") from error


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load RGB from dependency-free PNG, PPM, NPY, or NPZ input."""
    path = Path(path)
    suffix = path.suffix.lower()
    if suffix == ".png":
        return decode_png_rgb8(path.read_bytes(), path)
    if suffix == ".npy":
        return np.asarray(np.load(path, allow_pickle=False))
    if suffix == ".npz":
        with np.load(path, allow_pickle=False) as archive:
            if len(archive.files) != 1:
                raise ValueError("NPZ image must contain exactly one array")
            return np.asarray(archive[archive.files[0]])
    if suffix in (".ppm", ".pnm"):
        data = path.read_bytes()
        header, payload = data.split(b"\n", 1)
        if header.strip() != b"P6":
            raise ValueError("only binary P6 PPM is supported")
        tokens = []
        while len(tokens) < 3:
            line, payload = payload.split(b"\n", 1)
            if not line.startswith(b"#"):
                tokens.extend(line.split())
        width, height, maximum = map(int, tokens[:3])
        if maximum != 255 or len(payload) != width * height * 3:
            raise ValueError("PPM must use 8-bit RGB samples")
        return np.frombuffer(payload, dtype=np.uint8).reshape(height, width, 3).copy()
    raise ValueError("dependency-free image input supports PNG, PPM, NPY, and NPZ")


def _png_chunk(kind: bytes, payload: bytes) -> bytes:
    body = kind + payload
    return (
        struct.pack(">I", len(payload))
        + body
        + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    )


def write_png_rgb8(path: str | Path, image) -> None:
    """Write one HWC uint8 RGB or RGBA image as a non-interlaced PNG."""
    image = np.asarray(image)
    if image.ndim != 3 or image.shape[2] not in (3, 4) or image.dtype != np.uint8:
        raise TypeError("PNG output requires an HWC uint8 RGB or RGBA array")
    height, width, channels = image.shape
    if min(height, width) <= 0:
        raise ValueError("PNG dimensions must be positive")
    image = np.ascontiguousarray(image)
    scanlines = b"".join(b"\0" + image[row].tobytes() for row in range(height))
    header = struct.pack(
        ">IIBBBBB",
        width,
        height,
        8,
        2 if channels == 3 else 6,
        0,
        0,
        0,
    )
    Path(path).write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", header)
        + _png_chunk(b"IDAT", zlib.compress(scanlines))
        + _png_chunk(b"IEND", b"")
    )
