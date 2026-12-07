# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Top-k routing and selected expert projections for Qwen MoE."""

from functools import lru_cache
from typing import Any

import warp as wp

from warp_nn.runtime._cuda import project_fp8_expert_decode
from warp_nn.runtime.kernels import _decode_e4m3
from warp_nn.runtime.operators import FusedSwiGLUPlan, LinearPlan


def load_qwen_expert_weights(archive, prefix, expert_count, device, *, block_shape):
    """Load the shared expert and pack the checkpoint's routed expert matrices."""
    shared = prefix + "shared_expert."
    gate_name, up_name = shared + "gate_proj.weight", shared + "up_proj.weight"
    shared_weights = archive.load(
        device, (gate_name, up_name, shared + "down_proj.weight")
    )
    gate, up = shared_weights.pop(gate_name), shared_weights.pop(up_name)
    if gate.shape != up.shape or gate.dtype != up.dtype:
        raise ValueError("Qwen shared expert gate and up projections must match")
    gate_up = wp.empty(
        (2 * gate.shape[0], gate.shape[1]), dtype=gate.dtype, device=device
    )
    wp.copy(gate_up.flatten(), gate.flatten(), count=gate.size)
    wp.copy(gate_up.flatten(), up.flatten(), dest_offset=gate.size, count=up.size)
    shared_weights[shared + "gate_up_proj"] = gate_up

    routed = prefix + "experts."
    if block_shape is None:
        shared_weights.update(
            archive.load(device, (routed + "gate_up_proj", routed + "down_proj"))
        )
        return shared_weights

    # Official FP8 checkpoints store gate, up, and down as separate matrices
    # per expert. Keep the original FP8 storage and concatenate gate and up.
    projections = []
    for suffix, scale_suffix in (("weight", ""), ("weight_scale_inv", "_scale_inv")):
        gate_suffix, up_suffix, down_suffix = (
            f"{name}_proj.{suffix}" for name in ("gate", "up", "down")
        )
        gate_info, up_info, down_info = (
            archive.metadata(f"{routed}0.{name}")
            for name in (gate_suffix, up_suffix, down_suffix)
        )
        if gate_info.shape != up_info.shape or gate_info.dtype != up_info.dtype:
            raise ValueError("Qwen FP8 gate and up expert projections must match")
        gate_rows, gate_inner = gate_info.shape
        if not scale_suffix and gate_rows % block_shape[0]:
            raise ValueError(
                "Qwen FP8 gate and up matrices must end on a scale block boundary"
            )
        gate_up = wp.empty(
            (expert_count, 2 * gate_rows, gate_inner),
            dtype=gate_info.dtype,
            device=device,
        )
        down = wp.empty(
            (expert_count, *down_info.shape), dtype=down_info.dtype, device=device
        )
        shared_weights[routed + "gate_up_proj" + scale_suffix] = gate_up
        shared_weights[routed + "down_proj" + scale_suffix] = down
        projections.extend(
            (
                (gate_suffix, gate_up, 0, gate_info),
                (up_suffix, gate_up, gate_rows, up_info),
                (down_suffix, down, 0, down_info),
            )
        )

    destinations = {
        f"{routed}{expert}.{suffix}": target[expert][
            offset : offset + reference.shape[0]
        ]
        for expert in range(expert_count)
        for suffix, target, offset, reference in projections
    }
    archive.load_into(destinations)
    return shared_weights


@lru_cache(maxsize=None)
def _get_router(dtype, tile_width, normalize):
    @wp.func
    def mask(value: dtype, expert: int, count: int):
        return wp.float32(value) if expert < count else wp.float32(-wp.inf)

    @wp.func
    def remove(value: wp.float32, expert: int, selected: int):
        return wp.float32(-wp.inf) if expert == selected else value

    @wp.func
    def exponential(value: wp.float32, maximum: wp.float32):
        return wp.exp(value - maximum)

    @wp.kernel(enable_backward=False, module="unique")
    def route(
        logits: wp.array2d(dtype=dtype),
        indices: wp.array2d[wp.int32],
        weights: wp.array2d[wp.float32],
    ):
        row = wp.tid()
        experts = wp.tile_arange(tile_width, dtype=wp.int32)
        values = wp.tile_map(
            mask,
            wp.tile_load(logits[row], shape=(tile_width,)),
            experts,
            logits.shape[1],
        )
        maximum = wp.tile_extract(wp.tile_max(values), 0)
        denominator = wp.float32(0.0)
        if not wp.static(normalize):
            denominator = wp.tile_extract(
                wp.tile_sum(wp.tile_map(exponential, values, maximum)), 0
            )
        for slot in range(indices.shape[1]):
            expert = wp.tile_extract(wp.tile_argmax(values), 0)
            indices[row, slot] = expert
            if wp.static(normalize):
                denominator += wp.exp(wp.tile_extract(values, expert) - maximum)
            values = wp.tile_map(remove, values, experts, expert)
        for slot in range(indices.shape[1]):
            # Write the normalization in one pass so another warp cannot read
            # a probability that this warp has already normalized.
            expert = indices[row, slot]
            probability = wp.exp(wp.float32(logits[row, expert]) - maximum)
            weights[row, slot] = wp.float32(dtype(probability / denominator))

    return route


@lru_cache(maxsize=None)
def _get_expert_projection(dtype, block_shape):
    packed = block_shape is not None
    weight_dtype = wp.uint8 if packed else dtype
    block_rows, block_columns = block_shape or (128, 128)
    tile_out = 8
    tile_in = min(128, block_columns)

    @wp.func
    def multiply(x: dtype, w: weight_dtype, scale: wp.float32):
        if wp.static(packed):
            return wp.float32(x) * wp.float32(dtype(_decode_e4m3(w) * scale))
        return wp.float32(x) * wp.float32(w)

    @wp.kernel(enable_backward=False, module="unique")
    def project(
        x: wp.array3d(dtype=dtype),
        indices: wp.array2d[wp.int32],
        weights: wp.array3d(dtype=weight_dtype),
        scales: wp.array3d[wp.float32],
        output: wp.array3d(dtype=dtype),
    ):
        row, slot, output_tile = wp.tid()
        expert = indices[row, slot]
        column = output_tile * tile_out
        source_slot = wp.min(slot, x.shape[1] - 1)
        accum = wp.tile_zeros(shape=(tile_out, tile_in), dtype=wp.float32)
        for offset in range(0, x.shape[2], tile_in):
            inputs = wp.tile_load(
                x[row, source_slot], shape=(tile_in,), offset=(offset,)
            )
            broadcast = wp.tile_broadcast(
                wp.tile_reshape(inputs, shape=(1, tile_in)), shape=(tile_out, tile_in)
            )
            values = wp.tile_load(
                weights[expert], shape=(tile_out, tile_in), offset=(column, offset)
            )
            scale = wp.float32(1.0)
            if wp.static(packed):
                scale = scales[expert, column // block_rows, offset // block_columns]
            accum += wp.tile_map(multiply, broadcast, values, scale)
        result = wp.tile_astype(wp.tile_sum(accum, axis=1), dtype=dtype)
        wp.tile_store(output[row, slot], result, offset=(column,))

    return tile_out, project


@wp.kernel(enable_backward=False, module="unique")
def _project_fp8_decode(
    x: wp.array3d[wp.bfloat16],
    indices: wp.array2d[wp.int32],
    weights: wp.array3d[wp.uint8],
    scales: wp.array3d[wp.float32],
    output: wp.array3d[wp.bfloat16],
):
    row, slot, tile = wp.tid()
    project_fp8_expert_decode(
        x,
        weights,
        scales,
        output,
        row,
        slot,
        tile,
        indices[row, slot],
        weights.shape[1],
        weights.shape[2],
        x.shape[1],
    )


@wp.kernel(enable_backward=False, module="unique")
def _group_expert_routes(
    indices: wp.array2d[wp.int32],
    counts: wp.array1d[wp.int32],
    routes: wp.array2d[wp.int32],
):
    row, slot = wp.tid()
    expert = indices[row, slot]
    position = wp.atomic_add(counts, expert, 1)
    routes[expert, position] = row * indices.shape[1] + slot


@lru_cache(maxsize=None)
def _get_grouped_expert_projection(dtype, block_shape):
    packed = block_shape is not None
    weight_dtype = wp.uint8 if packed else dtype
    block_rows, block_columns = block_shape or (128, 128)
    tile_m, tile_n, tile_k = 16, min(64, block_rows), min(64, block_columns)

    @wp.func
    def mask(route: int, offset: int, valid: int):
        return route if offset < valid else -1

    @wp.func
    def source_row(route: int, divisor: int):
        return route // divisor if route >= 0 else -1

    @wp.func
    def dequantize(value: weight_dtype, scale: wp.float32):
        if wp.static(packed):
            return dtype(_decode_e4m3(value) * scale)
        return dtype(value)

    @wp.kernel(enable_backward=False, module="unique")
    def project(
        x: wp.array2d(dtype=dtype),
        counts: wp.array1d[wp.int32],
        routes: wp.array2d[wp.int32],
        divisor: int,
        weights: wp.array3d(dtype=weight_dtype),
        scales: wp.array3d[wp.float32],
        output: wp.array2d(dtype=dtype),
    ):
        expert, output_tile = wp.tid()
        count = counts[expert]
        column = output_tile * tile_n
        for start in range(0, count, tile_m):
            route = wp.tile_map(
                mask,
                wp.tile_load(routes[expert], shape=(tile_m,), offset=(start,)),
                wp.tile_arange(tile_m, dtype=wp.int32),
                count - start,
            )
            rows = wp.tile_map(source_row, route, divisor)
            result = wp.tile_zeros(shape=(tile_m, tile_n), dtype=wp.float32)
            for offset in range(0, x.shape[1], tile_k):
                activations = wp.tile_load_indexed(
                    x, indices=rows, shape=(tile_m, tile_k), offset=(0, offset), axis=0
                )
                values = wp.tile_load(
                    weights[expert], shape=(tile_n, tile_k), offset=(column, offset)
                )
                scale = wp.float32(1.0)
                if wp.static(packed):
                    scale = scales[
                        expert, column // block_rows, offset // block_columns
                    ]
                decoded = wp.tile_map(dequantize, values, scale)
                wp.tile_matmul(activations, wp.tile_transpose(decoded), result)
            wp.tile_store_indexed(
                output,
                indices=route,
                t=wp.tile_astype(result, dtype=dtype),
                offset=(0, column),
                axis=0,
            )

    project.module.options["enable_backward"] = False
    return tile_n, project


@wp.kernel(enable_backward=False, module="unique")
def _sum_experts(
    routed: wp.array3d[Any],
    probabilities: wp.array2d[wp.float32],
    shared: wp.array2d[Any],
    shared_gate: wp.array2d[Any],
    output: wp.array2d[Any],
):
    row, channel = wp.tid()
    total = wp.float32(0.0)
    for slot in range(routed.shape[1]):
        weighted = output.dtype(
            wp.float32(routed[row, slot, channel]) * probabilities[row, slot]
        )
        total += wp.float32(weighted)
    gate = output.dtype(1.0 / (1.0 + wp.exp(-wp.float32(shared_gate[row, 0]))))
    shared_value = output.dtype(wp.float32(shared[row, channel]) * wp.float32(gate))
    output[row, channel] = output.dtype(
        wp.float32(output.dtype(total)) + wp.float32(shared_value)
    )


class QwenMoEPlan:
    """Run selected routed experts and one gated shared expert."""

    def __init__(
        self,
        x,
        weights,
        prefix,
        *,
        top_k,
        normalize=True,
        block_shape=None,
        cublas=None,
        stable_rows=False,
        scratch=None,
    ):
        self.device = x.device
        rows, hidden = x.shape

        def buffer(name, shape, dtype=x.dtype):
            if scratch is None:
                return wp.empty(shape, dtype=dtype, device=x.device)
            key = (name, shape, dtype)
            if key not in scratch:
                scratch[key] = wp.empty(shape, dtype=dtype, device=x.device)
            return scratch[key]

        self.input_rows = x.reshape((rows, 1, hidden))
        linear = dict(cublas=cublas, stable_rows=stable_rows)
        self.router = LinearPlan(x, weights[prefix + "gate.weight"], **linear)
        experts = self.router.output.shape[1]
        self.router_width = max(32, 1 << (experts - 1).bit_length())
        if not 0 < top_k <= experts:
            raise ValueError("Qwen MoE top_k exceeds the number of experts")
        self.route = _get_router(x.dtype, self.router_width, normalize)
        self.indices = buffer("indices", (rows, top_k), wp.int32)
        self.probabilities = buffer("probabilities", self.indices.shape, wp.float32)

        self.up = weights[prefix + "experts.gate_up_proj"]
        self.down = weights[prefix + "experts.down_proj"]
        self.up_scales = weights.get(prefix + "experts.gate_up_proj_scale_inv")
        self.down_scales = weights.get(prefix + "experts.down_proj_scale_inv")
        intermediate = self.down.shape[2]
        if self.up.shape != (experts, 2 * intermediate, hidden) or self.down.shape != (
            experts,
            hidden,
            intermediate,
        ):
            raise ValueError("Incompatible Qwen routed expert weights")
        if block_shape is not None:
            block_rows, block_columns = block_shape
            if (
                block_rows < 8
                or block_rows % 8
                or block_columns < 1
                or block_columns % min(128, block_columns)
            ):
                raise ValueError(
                    "Qwen FP8 blocks must align with the expert projection tiles"
                )
            for weight, scales in (
                (self.up, self.up_scales),
                (self.down, self.down_scales),
            ):
                expected = (
                    experts,
                    (weight.shape[1] + block_rows - 1) // block_rows,
                    (weight.shape[2] + block_columns - 1) // block_columns,
                )
                if (
                    weight.dtype != wp.uint8
                    or scales is None
                    or scales.shape != expected
                    or scales.dtype != wp.float32
                ):
                    raise ValueError("Incompatible Qwen FP8 expert weights or scales")
        elif self.up.dtype != x.dtype or self.down.dtype != x.dtype:
            raise ValueError(
                "Unquantized expert weights must match the activation dtype"
            )
        self.grouped = rows >= 64 and (
            block_shape is None
            or all(block % min(64, block) == 0 for block in block_shape)
        )
        if self.grouped:
            self.counts = buffer("counts", (experts,), wp.int32)
            self.routes = buffer("routes", (experts, rows), wp.int32)
            self.tile_out, self.project = _get_grouped_expert_projection(
                x.dtype, block_shape
            )
        elif (
            rows <= 8
            and self.device.is_cuda
            and self.device.arch >= 100
            and x.dtype == wp.bfloat16
            and block_shape == (128, 128)
            and hidden % 128 == intermediate % 128 == 0
            and all(
                array.is_contiguous and array.ptr % 16 == 0
                for array in (x, self.up, self.down, self.up_scales, self.down_scales)
            )
        ):
            self.tile_out, self.project = 4, _project_fp8_decode
        else:
            self.tile_out, self.project = _get_expert_projection(x.dtype, block_shape)
        self.up_output = buffer("up", (rows, top_k, 2 * intermediate))
        self.activation = FusedSwiGLUPlan(
            self.up_output, output=buffer("activation", (rows, top_k, intermediate))
        )
        self.down_output = buffer("down", (rows, top_k, hidden))

        self.shared_gate = LinearPlan(
            x, weights[prefix + "shared_expert_gate.weight"], **linear
        )
        self.shared_up = LinearPlan(
            x.reshape((rows, 1, hidden)),
            weights[prefix + "shared_expert.gate_up_proj"],
            **linear,
        )
        self.shared_activation = FusedSwiGLUPlan(self.shared_up.output)
        self.shared_down = LinearPlan(
            self.shared_activation.output.reshape((rows, -1)),
            weights[prefix + "shared_expert.down_proj.weight"],
            **linear,
        )
        self.output = buffer("output", x.shape)

    def _project(self, x, weights, scales, output):
        tiles = (output.shape[2] + self.tile_out - 1) // self.tile_out
        if self.grouped:
            wp.launch_tiled(
                self.project,
                dim=(self.counts.size, tiles),
                inputs=[
                    x.reshape((-1, x.shape[2])),
                    self.counts,
                    self.routes,
                    self.indices.shape[1] // x.shape[1],
                    weights,
                    scales,
                    output.reshape((-1, output.shape[2])),
                ],
                block_dim=128,
                device=self.device,
            )
            return
        wp.launch_tiled(
            self.project,
            dim=(*output.shape[:2], tiles),
            inputs=[x, self.indices, weights, scales, output],
            block_dim=128,
            device=self.device,
        )

    def execute(self):
        logits = self.router.execute()
        wp.launch_tiled(
            self.route,
            dim=logits.shape[0],
            inputs=[logits, self.indices, self.probabilities],
            block_dim=min(self.router_width, 256),
            device=self.device,
        )
        if self.grouped:
            self.counts.zero_()
            wp.launch(
                _group_expert_routes,
                self.indices.shape,
                inputs=[self.indices, self.counts, self.routes],
                device=self.device,
            )
        self._project(self.input_rows, self.up, self.up_scales, self.up_output)
        self._project(
            self.activation.execute(), self.down, self.down_scales, self.down_output
        )
        self.shared_up.execute()
        self.shared_activation.execute()
        shared = self.shared_down.execute()
        gate = self.shared_gate.execute()
        wp.launch(
            _sum_experts,
            self.output.shape,
            inputs=[self.down_output, self.probabilities, shared, gate, self.output],
            device=self.device,
        )
        return self.output
