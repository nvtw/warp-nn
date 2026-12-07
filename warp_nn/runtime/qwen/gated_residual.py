# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Qwen4 grouped residual mixing and injection."""

from __future__ import annotations

from typing import Any

import warp as wp

from warp_nn.runtime.operators import (
    Operation,
    execute_operations,
    plan_linear,
    plan_rms_norm,
    reuse_operation_outputs,
)


@wp.kernel(enable_backward=False, module="unique")
def _scaled_silu(values: wp.array2d[Any], groups: float):
    row, column = wp.tid()
    scaled = values.dtype(wp.float32(values[row, column]) / groups)
    x = wp.float32(scaled)
    values[row, column] = values.dtype(x / (1.0 + wp.exp(-x)))


@wp.kernel(enable_backward=False, module="unique")
def _mix_residual(
    normalized: wp.array2d[Any],
    logits: wp.array2d[Any],
    mixed: wp.array2d[Any],
    groups: int,
):
    row, column = wp.tid()
    total = float(0.0)
    for group in range(groups):
        channel = group * mixed.shape[1] + column
        logit = wp.float32(logits[row, channel])
        gate = logits.dtype(1.0 / (1.0 + wp.exp(-logit)))
        product = normalized.dtype(
            wp.float32(gate) * wp.float32(normalized[row, channel])
        )
        total += wp.float32(product)
    mixed[row, column] = mixed.dtype(total / wp.float32(groups))


@wp.kernel(enable_backward=False, module="unique")
def _inject_residual(
    residual: wp.array2d[Any],
    update: wp.array2d[Any],
    logits: wp.array2d[Any],
    output: wp.array2d[Any],
):
    row, group, column = wp.tid()
    channel = group * update.shape[1] + column
    scaled = logits.dtype(wp.float32(logits[row, group]) / wp.float32(logits.shape[1]))
    gate = logits.dtype(1.0 / (1.0 + wp.exp(-wp.float32(scaled))))
    delta = output.dtype(2.0 * wp.float32(gate) * wp.float32(update[row, column]))
    output[row, channel] = output.dtype(
        wp.float32(residual[row, channel]) + wp.float32(delta)
    )


class Qwen4GatedResidual:
    """Plan one Qwen4 residual mixer over fixed-shape activation buffers."""

    def __init__(
        self,
        residual,
        weights,
        prefix,
        *,
        groups,
        epsilon,
        cublas=None,
        scratch=None,
        stable_rows=False,
    ):
        rows, channels = residual.shape
        if groups < 1 or channels % groups:
            raise ValueError("Qwen4 residual groups must divide the activation width")
        self.groups = groups
        self.device = residual.device
        self.residual = residual
        self.mixed = wp.empty(
            (rows, channels // groups), dtype=residual.dtype, device=self.device
        )
        self.tensors = {
            "residual": residual,
            "scale": weights[prefix + "hc_norm.weight"],
            "down": weights[prefix + "input_mix_weight_down.weight"],
            "up": weights[prefix + "input_mix_weight_up.weight"],
        }
        inject_weight = weights.get(prefix + "block_inject_weight.weight")
        if inject_weight is not None:
            self.tensors["inject"] = inject_weight
        self.shapes = {name: array.shape for name, array in self.tensors.items()}
        norm = Operation(
            "SimplifiedLayerNormalization",
            ["residual", "scale"],
            ["normalized"],
            {"epsilon": epsilon, "_scale_offset": 1.0},
        )
        plan_rms_norm(norm, self.tensors, self.shapes, self.device, groups=groups)
        down = Operation("Linear", ["normalized", "down"], ["low_rank"])
        up = Operation("Linear", ["low_rank", "up"], ["mix_logits"])
        self.project_input = (norm, down)
        self.project_gates = (up,)
        if inject_weight is not None:
            self.project_gates += (
                Operation("Linear", ["normalized", "inject"], ["inject_logits"]),
            )
        for op in (down, *self.project_gates):
            plan_linear(
                op,
                self.tensors,
                self.shapes,
                self.device,
                cublas=cublas,
                stable_rows=stable_rows,
            )
        if self.shapes["mix_logits"] != residual.shape:
            raise ValueError(
                "Qwen4 residual mix projection must match the residual width"
            )
        if inject_weight is not None and self.shapes["inject_logits"] != (rows, groups):
            raise ValueError("Qwen4 residual injection needs one weight per group")
        if scratch is not None:
            ops = (*self.project_input, *self.project_gates)
            reuse_operation_outputs(
                {op.outputs[0]: op for op in ops}, self.tensors, scratch
            )
            self.mixed = scratch.setdefault(
                ("mixed", self.mixed.shape, self.mixed.dtype), self.mixed
            )

    def mix(self):
        execute_operations(self.project_input, self.tensors, self.shapes, self.device)
        low_rank = self.tensors["low_rank"]
        wp.launch(
            _scaled_silu,
            low_rank.shape,
            inputs=[low_rank, float(self.groups)],
            device=self.device,
        )
        execute_operations(self.project_gates, self.tensors, self.shapes, self.device)
        wp.launch(
            _mix_residual,
            self.mixed.shape,
            inputs=[
                self.tensors["normalized"],
                self.tensors["mix_logits"],
                self.mixed,
                self.groups,
            ],
            device=self.device,
        )
        return self.mixed

    def inject(self, update, output):
        """Add one sublayer update to each residual group."""
        logits = self.tensors["inject_logits"]
        wp.launch(
            _inject_residual,
            (update.shape[0], self.groups, update.shape[1]),
            inputs=[self.residual, update, logits, output],
            device=self.device,
        )
