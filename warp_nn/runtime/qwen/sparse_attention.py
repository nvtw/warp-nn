# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 sparse attention key selection."""

from functools import lru_cache
from typing import Any

import numpy as np
import warp as wp

from warp_nn.runtime.kernels import _get_mrope_embedding_kernel, _split_last_axis_kernel
from warp_nn.runtime.operators import (
    Operation,
    execute_operations,
    plan_linear,
    plan_rms_norm,
)


@wp.kernel(enable_backward=False, module="unique")
def _pool_index_keys(
    projected: wp.array2d[Any],
    tail: wp.array2d[Any],
    sequence_end: wp.array1d[wp.int32],
    pooled: wp.array2d[Any],
    positions: wp.array2d[wp.int64],
):
    slot, column = wp.tid()
    group_size = tail.shape[0]
    chunk_start = sequence_end[0] + 1 - projected.shape[0]
    group_start = (chunk_start // group_size + slot) * group_size
    complete = group_start + group_size - 1 <= sequence_end[0]
    total = float(0.0)
    if complete:
        for offset in range(group_size):
            time = group_start + offset
            if time < chunk_start:
                total += wp.float32(tail[offset, column])
            else:
                total += wp.float32(
                    projected[
                        time - chunk_start, projected.shape[1] - tail.shape[1] + column
                    ]
                )
    pooled[slot, column] = pooled.dtype(total / wp.float32(group_size))
    if column == 0:
        for axis in range(3):
            positions[axis, slot] = wp.int64(group_start if complete else 0)


@wp.kernel(enable_backward=False, module="unique")
def _update_index_tail(
    projected: wp.array2d[Any],
    sequence_end: wp.array1d[wp.int32],
    tail: wp.array2d[Any],
):
    offset, column = wp.tid()
    time = sequence_end[0] + 1 - wp.min(projected.shape[0], tail.shape[0]) + offset
    row = time - (sequence_end[0] + 1 - projected.shape[0])
    tail[time % tail.shape[0], column] = projected[
        row, projected.shape[1] - tail.shape[1] + column
    ]


@wp.kernel(enable_backward=False, module="unique")
def _write_compressed_index_keys(
    rotated: wp.array2d[Any],
    sequence_end: wp.array1d[wp.int32],
    rows: int,
    group_size: int,
    keys: wp.array2d[Any],
):
    slot, column = wp.tid()
    group = (sequence_end[0] + 1 - rows) // group_size + slot
    if (group + 1) * group_size <= sequence_end[0] + 1:
        keys[group, column] = rotated[slot, column]


class Qwen4SparseIndexer:
    """Update compressed key state and select physical KV rows for a token chunk."""

    def __init__(
        self,
        source,
        weights,
        prefix,
        selector,
        compressed,
        tail,
        rotary,
        rotary_dim,
        epsilon,
        cublas=None,
        stable_rows=False,
    ):
        self.selector = selector
        self.rows = selector.rows
        self.width = selector.width
        self.heads = selector.heads
        self.device = source.device
        self.tail = tail
        self.compressed = compressed
        self.rotary = rotary
        self.rotary_dim = rotary_dim
        if (
            tail.shape != (selector.group_size, self.width)
            or compressed.shape != (selector.max_groups, self.width)
            or source.shape[0] != self.rows
            or not 0 < rotary_dim <= self.width
            or rotary_dim % 2
        ):
            raise ValueError(
                "Qwen4 sparse index state and rotary geometry must match the selector"
            )
        self.group_count = (self.rows + selector.group_size - 1) // selector.group_size
        self.group_positions = wp.empty(
            (3, self.group_count), dtype=wp.int64, device=self.device
        )
        self.tensors = {
            "source": source,
            "weight": weights[prefix + "index_qk_proj.weight"],
            "q_scale": weights[prefix + "q_layernorm.weight"],
            "k_scale": weights[prefix + "k_layernorm.weight"],
            "pooled": wp.empty(
                (self.group_count, self.width), dtype=source.dtype, device=self.device
            ),
        }
        self.shapes = {name: array.shape for name, array in self.tensors.items()}
        projection = Operation("Linear", ["source", "weight"], ["projected"])
        plan_linear(
            projection,
            self.tensors,
            self.shapes,
            self.device,
            cublas=cublas,
            stable_rows=stable_rows,
        )
        if self.shapes["projected"] != (self.rows, (self.heads + 1) * self.width):
            raise ValueError("Qwen4 needs one compressed index key head")
        # The key head is the final slice of each row. Copy the query heads into
        # contiguous storage so the shared RMSNorm can flatten their head axis.
        self.tensors["query"] = wp.empty(
            (self.rows * self.heads, self.width), dtype=source.dtype, device=self.device
        )
        self.shapes["query"] = self.tensors["query"].shape
        self.projection = (projection,)
        self.normalization = tuple(
            Operation(
                "SimplifiedLayerNormalization",
                [name, scale],
                [output],
                {"epsilon": epsilon, "_scale_offset": 1.0},
            )
            for name, scale, output in (
                ("query", "q_scale", "normalized_query"),
                ("pooled", "k_scale", "normalized_keys"),
            )
        )
        for op in self.normalization:
            plan_rms_norm(op, self.tensors, self.shapes, self.device)
        self.query_rotated = wp.empty_like(self.tensors["query"])
        self.keys_rotated = wp.empty_like(self.tensors["pooled"])
        self.rotate = _get_mrope_embedding_kernel(source.dtype)

    def select(self, sequence_end, position_ids, *, active_groups=None):
        self.update_cache(
            sequence_end,
            position_ids if self.selector.has_competing_groups(active_groups) else None,
        )
        return self.selector.select(
            self.query_rotated,
            self.compressed,
            sequence_end,
            active_groups=active_groups,
        )

    def update_cache(self, sequence_end, position_ids=None):
        tensors = self.tensors
        execute_operations(self.projection, tensors, self.shapes, self.device)
        projected = tensors["projected"]
        needs_scores = position_ids is not None
        if needs_scores:
            query = tensors["query"].reshape((self.rows, self.heads * self.width))
            wp.launch(
                _split_last_axis_kernel,
                query.shape,
                inputs=[projected, query, 0],
                device=self.device,
            )
        wp.launch(
            _pool_index_keys,
            tensors["pooled"].shape,
            inputs=[
                projected,
                self.tail,
                sequence_end,
                tensors["pooled"],
                self.group_positions,
            ],
            device=self.device,
        )
        self.update_tail(sequence_end, self.rows)
        normalization = self.normalization if needs_scores else self.normalization[1:]
        execute_operations(normalization, tensors, self.shapes, self.device)
        rotations = (
            (
                tensors["normalized_query"],
                self.query_rotated,
                position_ids,
                self.rows,
                self.heads,
            ),
            (
                tensors["normalized_keys"],
                self.keys_rotated,
                self.group_positions,
                self.group_count,
                1,
            ),
        )
        for source, output, positions, rows, heads in (
            rotations if needs_scores else rotations[1:]
        ):
            shape = (1, rows, heads, self.width)
            source_view = source.reshape(shape).transpose((0, 2, 1, 3))
            target_view = output.reshape(shape).transpose((0, 2, 1, 3))
            wp.launch(
                self.rotate,
                source_view.shape,
                inputs=[
                    source_view,
                    positions,
                    *self.rotary,
                    target_view,
                    self.rotary_dim,
                ],
                device=self.device,
            )
        wp.launch(
            _write_compressed_index_keys,
            self.keys_rotated.shape,
            inputs=[
                self.keys_rotated,
                sequence_end,
                self.rows,
                self.tail.shape[0],
                self.compressed,
            ],
            device=self.device,
        )

    def update_tail(self, sequence_end, rows):
        wp.launch(
            _update_index_tail,
            (min(rows, self.tail.shape[0]), self.width),
            inputs=[self.tensors["projected"][:rows], sequence_end, self.tail],
            device=self.device,
        )


@lru_cache(maxsize=None)
def _get_qsa_score_kernel(dtype, heads, width):
    key_tile = 32

    @wp.func
    def relu(value: wp.float32):
        return wp.max(value, 0.0)

    @wp.func
    def sort_key(score: wp.float32, group: wp.int32, complete_count: wp.int32):
        return -score if group < complete_count else wp.float32(wp.inf)

    @wp.func
    def add_offset(index: wp.int32, offset: wp.int32):
        return index + offset

    @wp.kernel(enable_backward=False, module="unique")
    def score_groups(
        query: wp.array2d(dtype=dtype),
        keys: wp.array2d(dtype=dtype),
        sequence_end: wp.array1d[wp.int32],
        group_size: int,
        group_budget: int,
        scores: wp.array2d[wp.float32],
        groups: wp.array2d[wp.int32],
    ):
        row, tile = wp.tid()
        offset = tile * key_tile
        complete_count = (sequence_end[0] + 2 - scores.shape[0] + row) // group_size
        indices = wp.tile_map(
            add_offset, wp.tile_arange(key_tile, dtype=wp.int32), offset
        )
        sums = wp.tile_zeros(shape=(key_tile,), dtype=wp.float32)
        if complete_count > group_budget and offset < complete_count:
            q = wp.tile_load(query, shape=(heads, width), offset=(row * heads, 0))
            k = wp.tile_load(keys, shape=(key_tile, width), offset=(offset, 0))
            logits = wp.tile_zeros(shape=(heads, key_tile), dtype=wp.float32)
            wp.tile_matmul(q, wp.tile_transpose(k), logits)
            sums = wp.tile_sum(wp.tile_map(relu, logits), axis=0)
        wp.tile_store(
            scores[row],
            wp.tile_map(sort_key, sums, indices, complete_count),
            offset=offset,
        )
        wp.tile_store(groups[row], indices, offset=offset)

    score_groups.module.options["enable_backward"] = False
    return key_tile, score_groups


@wp.kernel(enable_backward=False, module="unique")
def _expand_selected_groups(
    groups: wp.array2d[wp.int32],
    sequence_end: wp.array1d[wp.int32],
    group_size: int,
    group_budget: int,
    indices: wp.array2d[wp.int32],
    counts: wp.array1d[wp.int32],
):
    row, column = wp.tid()
    tokens = sequence_end[0] + 2 - indices.shape[0] + row
    complete = tokens // group_size
    selected_groups = wp.min(complete, group_budget)
    selected_tokens = selected_groups * group_size
    count = selected_tokens + tokens % group_size
    if column == 0:
        counts[row] = count
    token = wp.int32(-1)
    if column < selected_tokens:
        if complete <= group_budget:
            token = column
        else:
            token = groups[row, column // group_size] * group_size + column % group_size
    elif column < count:
        token = complete * group_size + column - selected_tokens
    indices[row, column] = token


class Qwen4SparseKeySelector:
    """Select complete key groups and retain the incomplete causal tail."""

    def __init__(
        self,
        rows,
        max_groups,
        heads,
        width,
        group_size,
        budget,
        dtype,
        device,
        *,
        cache_only=False,
    ):
        if rows < 1 or max_groups < 1 or group_size < 1 or budget < group_size:
            raise ValueError("Invalid Qwen4 sparse attention geometry")
        self.device = wp.get_device(device)
        self.rows = rows
        self.heads = heads
        self.width = width
        self.max_groups = max_groups
        self.group_size = group_size
        self.group_budget = budget // group_size
        if cache_only:
            return
        self.indices = wp.empty(
            (rows, min(max_groups, self.group_budget) * group_size + group_size - 1),
            dtype=wp.int32,
            device=self.device,
        )
        self.counts = wp.empty(rows, dtype=wp.int32, device=self.device)
        if self.has_competing_groups(max_groups):
            size = rows * max_groups
            self.scores = wp.empty(2 * size, dtype=wp.float32, device=self.device)
            self.groups = wp.empty(2 * size, dtype=wp.int32, device=self.device)
            self.segment_starts = {}
            self.tile_width, self.score_groups = _get_qsa_score_kernel(
                dtype, heads, width
            )

    def has_competing_groups(self, active_groups):
        groups = self.max_groups if active_groups is None else active_groups
        return groups > self.group_budget

    def select(self, query, compressed_keys, sequence_end, *, active_groups=None):
        """Return a fixed-width key index table and the valid prefix size of each row."""
        if query.shape != (self.rows * self.heads, self.width):
            raise ValueError("Invalid Qwen4 sparse index query shape")
        if compressed_keys.shape != (self.max_groups, self.width):
            raise ValueError("Invalid Qwen4 compressed index key shape")
        groups = self.max_groups if active_groups is None else active_groups
        if not 0 <= groups <= self.max_groups:
            raise ValueError("Qwen4 active key groups exceed selector capacity")
        group_rows = None
        if self.has_competing_groups(groups):
            size = self.rows * groups
            score_rows = self.scores[:size].reshape((self.rows, groups))
            group_rows = self.groups[:size].reshape((self.rows, groups))
            wp.launch_tiled(
                self.score_groups,
                dim=(
                    self.rows,
                    (groups + self.tile_width - 1) // self.tile_width,
                ),
                inputs=[
                    query,
                    compressed_keys,
                    sequence_end,
                    self.group_size,
                    self.group_budget,
                    score_rows,
                    group_rows,
                ],
                block_dim=128,
                device=self.device,
            )
            if self.rows == 1:
                wp.utils.radix_sort_pairs(self.scores, self.groups, size)
            else:
                segment_starts = self.segment_starts.get(groups)
                if segment_starts is None:
                    segment_starts = wp.array(
                        np.arange(self.rows + 1, dtype=np.int32) * groups,
                        device=self.device,
                    )
                    self.segment_starts[groups] = segment_starts
                wp.utils.segmented_sort_pairs(
                    self.scores, self.groups, size, segment_starts
                )
        wp.launch(
            _expand_selected_groups,
            self.indices.shape,
            inputs=[
                group_rows,
                sequence_end,
                self.group_size,
                self.group_budget,
                self.indices,
                self.counts,
            ],
            device=self.device,
        )
        return self.indices, self.counts
