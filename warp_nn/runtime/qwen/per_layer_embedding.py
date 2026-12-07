# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 per-layer embedding projection and recurrent convolution."""

from functools import lru_cache
from typing import Any

import warp as wp

from warp_nn.runtime.kernels import (
    _causal_conv_rows_kernel,
    _update_conv_rows_state_kernel,
)
from warp_nn.runtime.operators import (
    Operation,
    execute_operations,
    plan_linear,
    plan_rms_norm,
)


@lru_cache(maxsize=None)
def _get_embedding_gate(dtype, tile_width):
    @wp.func
    def multiply(key: dtype, query: dtype):
        return wp.float32(dtype(wp.float32(key) * wp.float32(query)))

    @wp.func
    def apply_gate(value: dtype, gate: wp.float32):
        return dtype(wp.float32(value) * gate)

    @wp.kernel(enable_backward=False, module="unique")
    def kernel(
        key: wp.array2d(dtype=dtype),
        query: wp.array2d(dtype=dtype),
        value: wp.array2d(dtype=dtype),
        out: wp.array2d(dtype=dtype),
        groups: int,
    ):
        row, group = wp.tid()
        width = value.shape[1]
        partials = wp.tile_zeros(shape=(tile_width,), dtype=wp.float32)
        for start in range(0, width, tile_width):
            k = wp.tile_load(
                key[row * groups + group], shape=(tile_width,), offset=(start,)
            )
            q = wp.tile_load(
                query[row * groups + group], shape=(tile_width,), offset=(start,)
            )
            partials += wp.tile_map(multiply, k, q)
        summed = dtype(wp.tile_extract(wp.tile_sum(partials), 0))
        scaled = dtype(wp.float32(summed) / wp.sqrt(wp.float32(width)))
        scalar = wp.float32(scaled)
        signed_root = dtype(0.0)
        if scalar != 0.0:
            signed_root = dtype(
                wp.sign(scalar) * wp.sqrt(wp.max(wp.abs(scalar), 1.0e-6))
            )
        gate = dtype(1.0 / (1.0 + wp.exp(-wp.float32(signed_root))))
        for start in range(0, width, tile_width):
            values = wp.tile_load(value[row], shape=(tile_width,), offset=(start,))
            wp.tile_store(
                out[row * groups + group],
                wp.tile_map(apply_gate, values, wp.float32(gate)),
                offset=(start,),
            )

    return kernel


@wp.kernel(enable_backward=False, module="unique")
def _add_embedding_update(
    residual: wp.array2d[Any], gated: wp.array2d[Any], convolved: wp.array2d[Any]
):
    token, channel = wp.tid()
    update = residual.dtype(
        wp.float32(gated[token, channel]) + wp.float32(convolved[token, channel])
    )
    residual[token, channel] = residual.dtype(
        wp.float32(residual[token, channel]) + wp.float32(update)
    )


class Qwen4PerLayerEmbedding:
    """Inject staged n-gram features into the residual and advance PLE state."""

    def __init__(
        self,
        residual,
        embeddings,
        weights,
        prefix,
        state,
        *,
        groups,
        dilation,
        epsilon,
        cublas=None,
        stable_rows=False,
    ):
        rows, channels = residual.shape
        if groups < 1 or channels % groups or rows != embeddings.shape[0]:
            raise ValueError(
                "Qwen4 PLE requires matching token rows and equal residual groups"
            )
        self.groups = groups
        self.dilation = dilation
        self.state = state
        self.device = residual.device
        self.conv_weight = weights[prefix + "conv1d.weight"]
        if (
            dilation < 1
            or self.conv_weight.ndim != 3
            or self.conv_weight.shape[:2] != (channels, 1)
            or state.shape != (channels, (self.conv_weight.shape[2] - 1) * dilation)
        ):
            raise ValueError("Qwen4 PLE convolution state has incompatible geometry")
        self.unused_conv_bias = self.conv_weight.flatten()
        self.width = channels // groups
        self.tile_width = min(256, max(32, 1 << (self.width - 1).bit_length()))
        self.gate = _get_embedding_gate(residual.dtype, self.tile_width)
        self.grouped_shape = (rows * groups, self.width)
        self.tensors = {
            "residual": residual,
            "embeddings": embeddings,
            "gated": wp.empty_like(residual),
            "convolved": wp.empty_like(residual),
            "key_proj": weights[prefix + "key_proj.weight"],
            "value_proj": weights[prefix + "value_proj.weight"],
            "norm_key": weights[prefix + "norm_key.weight"],
            "norm_query": weights[prefix + "norm_query.weight"],
            "norm_conv": weights[prefix + "norm_conv.weight"],
        }
        self.shapes = {name: array.shape for name, array in self.tensors.items()}
        key = Operation("Linear", ["embeddings", "key_proj"], ["key"])
        value = Operation("Linear", ["embeddings", "value_proj"], ["value"])
        for op in (key, value):
            plan_linear(
                op,
                self.tensors,
                self.shapes,
                self.device,
                cublas=cublas,
                stable_rows=stable_rows,
            )
        if self.shapes["key"] != residual.shape or self.shapes["value"] != (
            rows,
            self.width,
        ):
            raise ValueError("Qwen4 PLE projections have incompatible widths")
        operations = []
        for source, weight, output in (
            ("key", "norm_key", "normalized_key"),
            ("residual", "norm_query", "normalized_query"),
            ("gated", "norm_conv", "conv_input"),
        ):
            op = Operation(
                "SimplifiedLayerNormalization",
                [source, weight],
                [output],
                {"epsilon": epsilon, "_scale_offset": 1.0},
            )
            plan_rms_norm(op, self.tensors, self.shapes, self.device, groups=groups)
            operations.append(op)
        self.project = (key, value, *operations[:2])
        self.normalize_gated = operations[-1:]

    def execute(self):
        tensors = self.tensors
        residual = tensors["residual"]
        execute_operations(self.project, tensors, self.shapes, self.device)
        wp.launch_tiled(
            self.gate,
            dim=(residual.shape[0], self.groups),
            inputs=[
                tensors["normalized_key"].reshape(self.grouped_shape),
                tensors["normalized_query"].reshape(self.grouped_shape),
                tensors["value"],
                tensors["gated"].reshape(self.grouped_shape),
                self.groups,
            ],
            block_dim=self.tile_width,
            device=self.device,
        )
        execute_operations(self.normalize_gated, tensors, self.shapes, self.device)
        wp.launch(
            _causal_conv_rows_kernel,
            residual.shape,
            inputs=[
                tensors["conv_input"],
                self.conv_weight,
                self.unused_conv_bias,
                self.state,
                tensors["convolved"],
                False,
                self.dilation,
            ],
            device=self.device,
        )
        wp.launch(
            _update_conv_rows_state_kernel,
            residual.shape[1],
            inputs=[tensors["conv_input"], self.state],
            device=self.device,
        )
        wp.launch(
            _add_embedding_update,
            residual.shape,
            inputs=[residual, tensors["gated"], tensors["convolved"]],
            device=self.device,
        )
