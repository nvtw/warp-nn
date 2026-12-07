# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Dependency-free image preprocessing shared by vision model runtimes."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from ..formats.image import load_rgb_image as load_rgb_image


@dataclass(frozen=True)
class VisionInput:
    """Patchified media and its unmerged temporal/spatial token grid."""

    patches: np.ndarray
    grid_thw: tuple[int, int, int]

    @property
    def feature_count(self) -> int:
        t, h, w = self.grid_thw
        return t * h * w // 4


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    minimum_pixels: int = 65_536,
    maximum_pixels: int = 16_777_216,
) -> tuple[int, int]:
    """Match Qwen's aspect-preserving, patch-grid-aligned resize policy."""
    if height <= 0 or width <= 0 or factor <= 0:
        raise ValueError("image dimensions and resize factor must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("image aspect ratio must not exceed 200")
    if minimum_pixels <= 0 or maximum_pixels < minimum_pixels:
        raise ValueError("invalid image pixel bounds")
    resized_h = max(factor, round(height / factor) * factor)
    resized_w = max(factor, round(width / factor) * factor)
    pixels = resized_h * resized_w
    if pixels > maximum_pixels:
        scale = math.sqrt(height * width / maximum_pixels)
        resized_h = max(factor, math.floor(height / scale / factor) * factor)
        resized_w = max(factor, math.floor(width / scale / factor) * factor)
    elif pixels < minimum_pixels:
        scale = math.sqrt(minimum_pixels / (height * width))
        resized_h = math.ceil(height * scale / factor) * factor
        resized_w = math.ceil(width * scale / factor) * factor
    return resized_h, resized_w


def _cubic(x: np.ndarray) -> np.ndarray:
    """PyTorch bicubic kernel (a=-0.75)."""
    absolute = np.abs(x)
    first = ((-0.75 + 2.0) * absolute - (-0.75 + 3.0)) * absolute * absolute + 1.0
    second = (
        (-0.75 * absolute - 5.0 * -0.75) * absolute + 8.0 * -0.75
    ) * absolute - 4.0 * -0.75
    return np.where(absolute <= 1.0, first, np.where(absolute < 2.0, second, 0.0))


def _resize_axis(source: np.ndarray, size: int) -> np.ndarray:
    positions = (np.arange(size, dtype=np.float32) + 0.5) * len(source) / size - 0.5
    indices = np.floor(positions).astype(np.int64)[:, None] + np.arange(-1, 3)
    weights = _cubic(positions[:, None] - indices)
    weights /= weights.sum(axis=1, keepdims=True)
    indices = np.clip(indices, 0, len(source) - 1)
    result = source[indices[:, 0]] * weights[:, 0, None, None]
    for tap in range(1, 4):
        result += source[indices[:, tap]] * weights[:, tap, None, None]
    return result


def resize_bicubic(image: np.ndarray, height: int, width: int) -> np.ndarray:
    """Resize an HWC RGB image with align_corners=False bicubic sampling."""
    source = np.asarray(image)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("image must have shape (height, width, 3)")
    if height <= 0 or width <= 0:
        raise ValueError("resize dimensions must be positive")
    source = source.astype(np.float32, copy=False)
    if (height, width) == source.shape[:2]:
        return source.copy()
    if height != source.shape[0]:
        source = _resize_axis(source, height)
    if width != source.shape[1]:
        source = _resize_axis(source.swapaxes(0, 1), width).swapaxes(0, 1)
    return source.astype(np.float32, order="C", copy=False)


def preprocess_qwen_media(
    frames: np.ndarray | Sequence[np.ndarray],
    *,
    minimum_pixels: int = 65_536,
    maximum_pixels: int = 16_777_216,
    patch_size: int = 16,
    temporal_patch_size: int = 2,
    merge_size: int = 2,
) -> VisionInput:
    """Resize, normalize, and patchify image/video frames for Qwen vision."""
    array = np.asarray(frames)
    if array.ndim == 3:
        array = array[None, ...]
    if array.ndim != 4 or array.shape[-1] != 3 or array.shape[0] == 0:
        raise ValueError("media must have shape (frames, height, width, 3)")
    if array.dtype.kind not in "uif":
        raise TypeError("media pixels must be numeric")
    factor = patch_size * merge_size
    target_h, target_w = smart_resize(
        array.shape[1],
        array.shape[2],
        factor=factor,
        minimum_pixels=minimum_pixels,
        maximum_pixels=maximum_pixels,
    )
    resized = np.stack(
        [resize_bicubic(frame, target_h, target_w) for frame in array], axis=0
    )
    if resized.max(initial=0.0) <= 1.0:
        resized *= 255.0
    resized = resized / 127.5 - 1.0
    remainder = (-len(resized)) % temporal_patch_size
    if remainder:
        resized = np.concatenate(
            [resized, np.repeat(resized[-1:], remainder, axis=0)], axis=0
        )
    grid_t = len(resized) // temporal_patch_size
    grid_h = target_h // patch_size
    grid_w = target_w // patch_size
    patches = resized.transpose(0, 3, 1, 2).reshape(
        grid_t,
        temporal_patch_size,
        3,
        grid_h // merge_size,
        merge_size,
        patch_size,
        grid_w // merge_size,
        merge_size,
        patch_size,
    )
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    patches = np.ascontiguousarray(
        patches.reshape(grid_t * grid_h * grid_w, -1), dtype=np.float32
    )
    return VisionInput(patches, (grid_t, grid_h, grid_w))


def qwen_vision_positions(grid_thw: tuple[int, int, int]) -> np.ndarray:
    """Return block-major temporal/height/width indices after spatial merge."""
    t, h, w = grid_thw
    if t <= 0 or h <= 0 or w <= 0 or h % 2 or w % 2:
        raise ValueError("vision grid must be positive with even height and width")
    height = np.arange(h, dtype=np.int64).reshape(h // 2, 2, 1, 1)
    height = np.broadcast_to(height, (h // 2, 2, w // 2, 2)).transpose(0, 2, 1, 3)
    width = np.arange(w, dtype=np.int64).reshape(1, 1, w // 2, 2)
    width = np.broadcast_to(width, (h // 2, 2, w // 2, 2)).transpose(0, 2, 1, 3)
    spatial_h = height.reshape(-1)
    spatial_w = width.reshape(-1)
    return np.stack(
        [
            np.repeat(np.arange(t, dtype=np.int64), h * w),
            np.tile(spatial_h, t),
            np.tile(spatial_w, t),
        ],
        axis=1,
    )
