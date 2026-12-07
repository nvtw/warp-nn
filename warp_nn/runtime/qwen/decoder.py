# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Qwen decoder projections and grouped-query attention."""

import warp as wp

from warp_nn.runtime.kernels import (
    _append_head_cache_kernel,
    _get_append_head_cache_decode_batch_kernel,
    _get_gqa_attention_kernel,
    _get_mrope_decode_batch_kernel,
    _get_mrope_embedding_kernel,
    _merge_attention_heads_kernel,
    _reorder_heads_decode_batch_kernel,
    _reorder_heads_kernel,
    _sigmoid_gate_kernel,
    _unpack_gated_heads_decode_batch_kernel,
    _unpack_gated_heads_kernel,
)
from warp_nn.runtime.operators import (
    Operation,
    _allocate_partitioned_gqa,
    _decode_attention_partitions,
    _launch_partitioned_gqa,
    execute_operations,
    plan_linear,
    plan_rms_norm,
)
from warp_nn.runtime.qwen.gated_delta import QwenGatedDeltaPlan


_MTP_LONG_CONTEXT = 49152


def _verification_attention_partitions(head_size: int, sequence_length: int) -> int:
    if sequence_length < _MTP_LONG_CONTEXT:
        return 16
    return _decode_attention_partitions(head_size)


class QwenDecoderPlan(QwenGatedDeltaPlan):
    """Shared planning and execution for Qwen hybrid decoder layers."""

    def _linear(
        self, name: str, x: str, weight: str, quantized_activation_cache=None
    ) -> Operation:
        op = Operation("Linear", [x, weight], [name])
        output_scale = self.runner.linear_output_scales.get(weight)
        if output_scale is not None:
            op.attrs["_output_scale"] = output_scale
        if self.decode_batch or (self.all_logits and self.rows == 8):
            op.attrs.update(_small_batch_decode=True, _small_batch_outputs_per_group=4)
        plan_linear(
            op,
            self.tensors,
            self.shapes,
            self.device,
            cublas=self.runner.cublas,
            quantized_activation_cache=quantized_activation_cache,
            stable_rows=getattr(self, "stable_rows", False),
        )
        op.attrs["_sequence"] = (op,)
        return op

    def _rms(self, name: str, x: str, scale: str) -> Operation:
        op = Operation(
            "SimplifiedLayerNormalization",
            [x, scale],
            [name],
            {
                "epsilon": self.runner.epsilon,
                "_scale_offset": float(self.runner.centered_norm_scales),
            },
        )
        plan_rms_norm(op, self.tensors, self.shapes, self.device)
        op.attrs["_sequence"] = (op,)
        return op

    def _build_full_attention(
        self, layer: dict, index: int, prefix: str, x: str
    ) -> None:
        attn = prefix + "self_attn."
        attention_width = self.runner.query_heads * self.runner.head_size
        projection_q8_cache = {}
        layer["q_proj"] = self._linear(
            f"layer.{index}.q_projected",
            x,
            attn + "q_proj.weight",
            projection_q8_cache,
        )
        layer["k_proj"] = self._linear(
            f"layer.{index}.k_projected",
            x,
            attn + "k_proj.weight",
            projection_q8_cache,
        )
        layer["v_proj"] = self._linear(
            f"layer.{index}.v_projected",
            x,
            attn + "v_proj.weight",
            projection_q8_cache,
        )
        if self.decode_batch:
            layer["q_heads"] = wp.empty(
                (self.rows, self.runner.query_heads, 1, self.runner.head_size),
                dtype=self.dtype,
                device=self.device,
            )
            layer["k_heads"] = wp.empty(
                (self.rows, self.runner.kv_heads, 1, self.runner.head_size),
                dtype=self.dtype,
                device=self.device,
            )
            layer["v_heads"] = wp.empty_like(layer["k_heads"])
            layer["q"] = layer["q_heads"].reshape(
                (self.rows * self.runner.query_heads, self.runner.head_size)
            )
            layer["k"] = layer["k_heads"].reshape(
                (self.rows * self.runner.kv_heads, self.runner.head_size)
            )
            layer["v"] = layer["v_heads"].reshape(
                (self.rows * self.runner.kv_heads, self.runner.head_size)
            )
        else:
            layer["q"] = wp.empty(
                (self.runner.query_heads * self.rows, self.runner.head_size),
                dtype=self.dtype,
                device=self.device,
            )
            layer["k"] = wp.empty(
                (self.runner.kv_heads * self.rows, self.runner.head_size),
                dtype=self.dtype,
                device=self.device,
            )
            layer["v"] = wp.empty_like(layer["k"])
        layer["attention_gate"] = wp.empty(
            (self.rows, attention_width), dtype=self.dtype, device=self.device
        )
        self.tensors[f"layer.{index}.q"] = layer["q"]
        self.shapes[f"layer.{index}.q"] = tuple(layer["q"].shape)
        self.tensors[f"layer.{index}.k"] = layer["k"]
        self.shapes[f"layer.{index}.k"] = tuple(layer["k"].shape)
        layer["q_norm"] = self._rms(
            f"layer.{index}.q_norm", f"layer.{index}.q", attn + "q_norm.weight"
        )
        layer["k_norm"] = self._rms(
            f"layer.{index}.k_norm", f"layer.{index}.k", attn + "k_norm.weight"
        )
        if self.decode_batch:
            layer["q_rotated_heads"] = wp.empty_like(layer["q_heads"])
            layer["k_rotated_heads"] = wp.empty_like(layer["k_heads"])
            layer["q_rotated"] = layer["q_rotated_heads"].reshape(layer["q"].shape)
            layer["k_rotated"] = layer["k_rotated_heads"].reshape(layer["k"].shape)
        else:
            layer["q_rotated"] = wp.empty_like(layer["q"])
            layer["k_rotated"] = wp.empty_like(layer["k"])
        layer["core"] = wp.empty(
            (self.rows, attention_width), dtype=self.dtype, device=self.device
        )
        if self.flash_prefill:
            if not hasattr(self, "flash_attention"):
                output = wp.empty(
                    (1, self.runner.query_heads, self.rows, self.runner.head_size),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.flash_attention = {
                    "output": output,
                    "lse": wp.empty(
                        (1, self.runner.query_heads, self.rows),
                        dtype=wp.float32,
                        device=self.device,
                    ),
                    "workspace": wp.empty(
                        output.shape, dtype=wp.float32, device=self.device
                    ),
                }
            layer["flash_attention"] = self.flash_attention
        layer["gated"] = wp.empty_like(layer["core"])
        layer["attention_block"], layer["attention_kernel"] = _get_gqa_attention_kernel(
            self.runner.head_size, self.dtype
        )
        if not hasattr(self, "partitioned_attention"):
            self.attention_partitions = (
                _decode_attention_partitions(self.runner.head_size)
                if self.rows == 1 or self.decode_batch
                else 16
            )
            partition_counts = {self.attention_partitions}
            if self.all_logits:
                partition_counts.add(
                    _verification_attention_partitions(
                        self.runner.head_size, _MTP_LONG_CONTEXT
                    )
                )
            self.partitioned_attention = {
                partitions: _allocate_partitioned_gqa(
                    self.runner.query_heads,
                    self.runner.head_size,
                    self.dtype,
                    self.device,
                    partitions,
                    rows=self.rows,
                    rows_per_group=(
                        8
                        if self.all_logits and self.rows >= 8
                        else 2
                        if self.all_logits and self.rows > 1
                        else None
                    ),
                    heads_per_group=(
                        6
                        if self.all_logits
                        and (self.rows >= 8 or partitions > 16)
                        and self.runner.head_size == 256
                        and self.runner.query_heads == 6 * self.runner.kv_heads
                        else None
                    ),
                    kv_heads=self.runner.kv_heads,
                    mapped=self.mapped_state,
                )
                for partitions in partition_counts
            }
        layer["partitioned_attention"] = self.partitioned_attention
        if self.decode_batch:
            layer["append_cache_kernel"] = _get_append_head_cache_decode_batch_kernel(
                self.mapped_state
            )
        self.tensors[f"layer.{index}.gated"] = layer["gated"]
        self.shapes[f"layer.{index}.gated"] = tuple(layer["gated"].shape)
        layer["output"] = self._linear(
            f"layer.{index}.attention_output",
            f"layer.{index}.gated",
            attn + "o_proj.weight",
        )

    def _execute_op(self, op: Operation) -> None:
        execute_operations(
            op.attrs["_sequence"], self.tensors, self.shapes, self.device
        )

    def _execute_full_attention_batch(self, layer: dict, index: int) -> None:
        for name in ("q_proj", "k_proj", "v_proj"):
            self._execute_op(layer[name])
        wp.launch(
            _unpack_gated_heads_decode_batch_kernel,
            dim=(self.rows, self.runner.query_heads, self.runner.head_size),
            inputs=[
                self.tensors[layer["q_proj"].outputs[0]],
                layer["q_heads"],
                layer["attention_gate"],
                self.runner.head_size,
                False,  # Qwen GGUF preserves split-half Q/K channels.
            ],
            device=self.device,
        )
        for projected, output, interleaved in (
            (layer["k_proj"], layer["k_heads"], False),
            (layer["v_proj"], layer["v_heads"], False),
        ):
            wp.launch(
                _reorder_heads_decode_batch_kernel,
                dim=(self.rows, self.runner.kv_heads, self.runner.head_size),
                inputs=[
                    self.tensors[projected.outputs[0]],
                    output,
                    self.runner.head_size,
                    interleaved,
                ],
                device=self.device,
            )
        self._execute_op(layer["q_norm"])
        self._execute_op(layer["k_norm"])
        rotary = _get_mrope_decode_batch_kernel(self.dtype)
        for source, output, heads in (
            (
                self.tensors[layer["q_norm"].outputs[0]].reshape(
                    (self.rows, self.runner.query_heads, 1, self.runner.head_size)
                ),
                layer["q_rotated_heads"],
                self.runner.query_heads,
            ),
            (
                self.tensors[layer["k_norm"].outputs[0]].reshape(
                    (self.rows, self.runner.kv_heads, 1, self.runner.head_size)
                ),
                layer["k_rotated_heads"],
                self.runner.kv_heads,
            ),
        ):
            wp.launch(
                rotary,
                dim=(self.rows, heads, self.runner.head_size),
                inputs=[
                    source,
                    self.rope_position_ids,
                    self.runner.cos_cache,
                    self.runner.sin_cache,
                    output,
                    self.runner.rotary_dim,
                ],
                device=self.device,
            )
        key_cache, value_cache = self.runner.kv_caches[index]
        for source, cache in (
            (layer["k_rotated_heads"], key_cache),
            (layer["v_heads"], value_cache),
        ):
            wp.launch(
                layer["append_cache_kernel"],
                dim=(self.rows, self.runner.kv_heads, self.runner.head_size),
                inputs=[
                    source,
                    self.runner.positions,
                    self.runner.active,
                    self.runner.slot_indices,
                    cache,
                    self.runner.cache_capacity,
                ],
                device=self.device,
            )
        _launch_partitioned_gqa(
            layer["partitioned_attention"][self.attention_partitions],
            layer["q_rotated"],
            key_cache,
            value_cache,
            self.runner.sequence_end,
            layer["core"],
            self.runner.query_heads,
            self.runner.kv_heads,
            self.runner.cache_capacity,
            self.runner.head_size**-0.5,
            0,
            self.device,
            sequence_length=1,
            slot_indices=(self.runner.slot_indices if self.mapped_state else None),
        )
        wp.launch(
            _sigmoid_gate_kernel,
            dim=layer["core"].shape,
            inputs=[layer["core"], layer["attention_gate"], layer["gated"]],
            device=self.device,
        )
        self._execute_op(layer["output"])

    def _execute_full_attention(
        self, layer: dict, index: int, *, cache_only: bool = False
    ) -> None:
        if self.decode_batch:
            self._execute_full_attention_batch(layer, index)
            return
        for name in (
            ("k_proj", "v_proj") if cache_only else ("q_proj", "k_proj", "v_proj")
        ):
            self._execute_op(layer[name])
        if not cache_only:
            wp.launch(
                _unpack_gated_heads_kernel,
                dim=(self.rows, self.runner.query_heads, self.runner.head_size),
                inputs=[
                    self.tensors[layer["q_proj"].outputs[0]],
                    layer["q"],
                    layer["attention_gate"],
                    self.runner.head_size,
                    False,  # Qwen GGUF preserves split-half Q/K channels.
                ],
                device=self.device,
            )
        for projected, output in (
            (layer["k_proj"], layer["k"]),
            (layer["v_proj"], layer["v"]),
        ):
            wp.launch(
                _reorder_heads_kernel,
                dim=(self.rows, self.runner.kv_heads, self.runner.head_size),
                inputs=[
                    self.tensors[projected.outputs[0]],
                    output,
                    self.runner.head_size,
                ],
                device=self.device,
            )
        if not cache_only:
            self._execute_op(layer["q_norm"])
        self._execute_op(layer["k_norm"])
        rotary = _get_mrope_embedding_kernel(self.dtype)
        rotations = (
            (
                self.tensors[layer["q_norm"].outputs[0]],
                layer["q_rotated"],
                self.runner.query_heads,
            ),
            (
                self.tensors[layer["k_norm"].outputs[0]],
                layer["k_rotated"],
                self.runner.kv_heads,
            ),
        )
        for source, output, heads in rotations[1:] if cache_only else rotations:
            wp.launch(
                rotary,
                dim=(1, heads, self.rows, self.runner.head_size),
                inputs=[
                    source.reshape((1, heads, self.rows, self.runner.head_size)),
                    self.rope_position_ids,
                    self.runner.cos_cache,
                    self.runner.sin_cache,
                    output.reshape((1, heads, self.rows, self.runner.head_size)),
                    self.runner.rotary_dim,
                ],
                device=self.device,
            )
        key_cache, value_cache = self.runner.kv_caches[index]
        for source, cache in (
            (layer["k_rotated"], key_cache),
            (layer["v"], value_cache),
        ):
            wp.launch(
                _append_head_cache_kernel,
                dim=(self.runner.kv_heads, self.rows, self.runner.head_size),
                inputs=[
                    source,
                    self.position_ids,
                    cache,
                    self.runner.kv_heads,
                    self.runner.head_size,
                ],
                device=self.device,
            )
        if cache_only:
            if "indexer" in layer:
                layer["indexer"].update_cache(self.runner.sequence_end)
            return
        if self.flash_prefill:
            from warp_nn.flash_attention import flash_gqa_cache_forward

            flash = layer["flash_attention"]
            flash_gqa_cache_forward(
                layer["q_rotated"].reshape(
                    (1, self.runner.query_heads, self.rows, self.runner.head_size)
                ),
                key_cache.reshape(
                    (
                        1,
                        self.runner.kv_heads,
                        self.runner.cache_capacity,
                        self.runner.head_size,
                    )
                ),
                value_cache.reshape(
                    (
                        1,
                        self.runner.kv_heads,
                        self.runner.cache_capacity,
                        self.runner.head_size,
                    )
                ),
                self.runner.sequence_end,
                self.flash_position_ids,
                flash["output"],
                flash["lse"],
                flash["workspace"],
                scale=self.runner.head_size**-0.5,
            )
            wp.launch(
                _merge_attention_heads_kernel,
                dim=flash["output"].shape,
                inputs=[
                    flash["output"],
                    layer["core"].reshape(
                        (1, self.rows, self.runner.query_heads * self.runner.head_size)
                    ),
                ],
                device=self.device,
            )
        elif "partitioned_attention" in layer:
            selected_keys = None
            sequence_end = self.runner.sequence_end
            if "indexer" in layer:
                selected_keys, sequence_end = layer["indexer"].select(
                    sequence_end,
                    self.rope_position_ids,
                    active_groups=self.active_groups,
                )
            _launch_partitioned_gqa(
                layer["partitioned_attention"][self.attention_partitions],
                layer["q_rotated"],
                key_cache,
                value_cache,
                sequence_end,
                layer["core"],
                self.runner.query_heads,
                self.runner.kv_heads,
                self.runner.cache_capacity,
                self.runner.head_size**-0.5,
                0,
                self.device,
                selected_keys=selected_keys,
            )
        else:
            wp.launch_tiled(
                layer["attention_kernel"],
                dim=self.runner.query_heads * self.rows,
                inputs=[
                    layer["q_rotated"],
                    key_cache,
                    value_cache,
                    self.runner.sequence_end,
                    layer["core"],
                    self.runner.query_heads,
                    self.runner.kv_heads,
                    self.rows,
                    self.runner.cache_capacity,
                    self.runner.head_size**-0.5,
                    0,
                    2147483647,
                ],
                block_dim=layer["attention_block"],
                device=self.device,
            )
        wp.launch(
            _sigmoid_gate_kernel,
            dim=layer["core"].shape,
            inputs=[layer["core"], layer["attention_gate"], layer["gated"]],
            device=self.device,
        )
        self._execute_op(layer["output"])
