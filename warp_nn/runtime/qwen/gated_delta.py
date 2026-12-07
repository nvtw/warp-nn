# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Gated DeltaNet execution for Qwen decoder plans."""

import warp as wp

from warp_nn.runtime.kernels import (
    _causal_conv_rows_kernel,
    _get_causal_conv_decode_batch_kernels,
    _get_gated_delta_decode_batch_kernel,
    _get_gated_rms_norm_kernel,
    _get_linear_attention_kernel,
    _get_lp_normalization_kernel,
    _linear_attention_value_blocks,
    _prepare_gated_delta_kernel,
    _split_last_axis_kernel,
    _update_conv_rows_state_kernel,
)


class QwenGatedDeltaPlan:
    """Build per-layer projections and apply Qwen Gated DeltaNet state updates."""

    def _restore_linear_prefix(self, layer, index, rows):
        state = self.runner.recurrent_states[index]
        wp.copy(state, layer["state_history"][rows - 1])
        qkv = self.tensors[layer["qkv"].outputs[0]][:rows]
        wp.launch(
            _update_conv_rows_state_kernel,
            dim=qkv.shape[1],
            inputs=[qkv, self.runner.conv_states[index]],
            device=self.device,
        )

    def _build_linear_attention(
        self,
        layer: dict,
        index: int,
        prefix: str,
        x: str,
        *,
        gate_activation: str = "silu",
    ) -> None:
        attn = prefix + "linear_attn."
        projection_q8_cache = {}
        layer["qkv"] = self._linear(
            f"layer.{index}.qkv",
            x,
            attn + "in_proj_qkv.weight",
            projection_q8_cache,
        )
        layer["z"] = self._linear(
            f"layer.{index}.z", x, attn + "in_proj_z.weight", projection_q8_cache
        )
        layer["a"] = self._linear(
            f"layer.{index}.a", x, attn + "in_proj_a.weight", projection_q8_cache
        )
        layer["b"] = self._linear(
            f"layer.{index}.b", x, attn + "in_proj_b.weight", projection_q8_cache
        )
        conv_dim = (
            self.runner.linear_key_heads * self.runner.linear_key_size * 2
            + self.runner.linear_value_heads * self.runner.linear_value_size
        )
        layer["conv"] = wp.empty(
            (self.rows, conv_dim), dtype=self.dtype, device=self.device
        )
        widths = (
            self.runner.linear_key_heads * self.runner.linear_key_size,
            self.runner.linear_key_heads * self.runner.linear_key_size,
            self.runner.linear_value_heads * self.runner.linear_value_size,
        )
        layer["q"], layer["k"], layer["v"] = (
            wp.empty((self.rows, width), dtype=self.dtype, device=self.device)
            for width in widths
        )
        layer["q_norm"] = wp.empty_like(layer["q"])
        layer["k_norm"] = wp.empty_like(layer["k"])
        layer["decay"] = wp.empty(
            (self.rows, self.runner.linear_value_heads),
            dtype=wp.float32,
            device=self.device,
        )
        layer["beta"] = wp.empty_like(layer["decay"])
        layer["core"] = wp.empty(
            (self.rows, self.runner.linear_value_heads * self.runner.linear_value_size),
            dtype=self.dtype,
            device=self.device,
        )
        layer["gated"] = wp.empty_like(layer["core"])
        layer["lp_block"], layer["lp_kernel"] = _get_lp_normalization_kernel(
            self.runner.linear_key_size, self.dtype
        )
        layer["attention_kernel"] = _get_linear_attention_kernel(
            self.runner.linear_key_size,
            self.runner.linear_value_size,
            self.dtype,
            wp.float32,
            scalar_gated_delta=True,
            record_history=self.all_logits,
        )
        state = self.runner.recurrent_states[index]
        layer["state_history"] = (
            wp.empty(
                (self.rows - 1, *state.shape), dtype=state.dtype, device=self.device
            )
            if self.all_logits
            else state.reshape((1, *state.shape))
        )
        if self.decode_batch:
            layer["attention_kernel_batch"] = _get_gated_delta_decode_batch_kernel(
                self.runner.linear_key_size,
                self.runner.linear_value_size,
                self.dtype,
                self.mapped_state,
            )
            layer["conv_batch_kernels"] = _get_causal_conv_decode_batch_kernels(
                self.mapped_state
            )
        scale_dtype = self.runner.weights[attn + "norm.weight"].dtype
        layer["gated_block"], layer["gated_kernel"] = _get_gated_rms_norm_kernel(
            self.runner.linear_value_size,
            self.dtype,
            scale_dtype=scale_dtype,
            gate_activation=gate_activation,
        )
        self.tensors[f"layer.{index}.gated"] = layer["gated"].reshape(
            (self.rows, self.runner.linear_value_heads * self.runner.linear_value_size)
        )
        self.shapes[f"layer.{index}.gated"] = tuple(
            self.tensors[f"layer.{index}.gated"].shape
        )
        layer["output"] = self._linear(
            f"layer.{index}.attention_output",
            f"layer.{index}.gated",
            attn + "out_proj.weight",
        )

    def _execute_linear_attention_batch(self, layer: dict, index: int) -> None:
        for name in ("qkv", "z", "a", "b"):
            self._execute_op(layer[name])
        qkv = self.tensors[layer["qkv"].outputs[0]]
        wp.launch(
            layer["conv_batch_kernels"][0],
            dim=layer["conv"].shape,
            inputs=[
                qkv,
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.conv1d.weight"
                ],
                self.runner.conv_states[index],
                self.runner.active,
                self.runner.slot_indices,
                layer["conv"],
            ],
            device=self.device,
        )
        offset = 0
        for output in (layer["q"], layer["k"], layer["v"]):
            wp.launch(
                _split_last_axis_kernel,
                dim=output.shape,
                inputs=[layer["conv"], output, offset],
                device=self.device,
            )
            offset += output.shape[1]
        wp.launch(
            layer["conv_batch_kernels"][1],
            dim=qkv.shape,
            inputs=[
                qkv,
                self.runner.conv_states[index],
                self.runner.active,
                self.runner.slot_indices,
            ],
            device=self.device,
        )
        for source, output in (
            (layer["q"], layer["q_norm"]),
            (layer["k"], layer["k_norm"]),
        ):
            wp.launch_tiled(
                layer["lp_kernel"],
                dim=self.rows * self.runner.linear_key_heads,
                inputs=[
                    source.reshape((-1, self.runner.linear_key_size)),
                    output.reshape((-1, self.runner.linear_key_size)),
                    1.0e-6,
                ],
                block_dim=layer["lp_block"],
                device=self.device,
            )
        wp.launch(
            _prepare_gated_delta_kernel,
            dim=layer["decay"].shape,
            inputs=[
                self.tensors[layer["a"].outputs[0]],
                self.tensors[layer["b"].outputs[0]],
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.A_log"
                ],
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.dt_bias"
                ],
                self.runner.ssm_a_is_decay,
                layer["decay"],
                layer["beta"],
            ],
            device=self.device,
        )
        wp.launch_tiled(
            layer["attention_kernel_batch"],
            dim=self.rows
            * self.runner.linear_value_heads
            * _linear_attention_value_blocks(self.runner.linear_value_size),
            inputs=[
                layer["q_norm"],
                layer["k_norm"],
                layer["v"],
                self.runner.recurrent_states[index],
                layer["decay"],
                layer["beta"],
                self.runner.active,
                self.runner.slot_indices,
                layer["core"],
                self.runner.linear_key_heads,
                self.runner.linear_key_heads,
                self.runner.linear_value_heads,
                self.runner.linear_key_size**-0.5,
            ],
            block_dim=32,
            device=self.device,
        )
        wp.launch_tiled(
            layer["gated_kernel"],
            dim=self.rows * self.runner.linear_value_heads,
            inputs=[
                layer["core"].reshape((-1, self.runner.linear_value_size)),
                self.tensors[layer["z"].outputs[0]].reshape(
                    (-1, self.runner.linear_value_size)
                ),
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.norm.weight"
                ].reshape((1, self.runner.linear_value_size)),
                layer["gated"].reshape((-1, self.runner.linear_value_size)),
                self.runner.epsilon,
            ],
            block_dim=layer["gated_block"],
            device=self.device,
        )
        self._execute_op(layer["output"])

    def _execute_linear_attention(self, layer: dict, index: int) -> None:
        if self.decode_batch:
            self._execute_linear_attention_batch(layer, index)
            return
        for name in ("qkv", "z", "a", "b"):
            self._execute_op(layer[name])
        qkv = self.tensors[layer["qkv"].outputs[0]]
        wp.launch(
            _causal_conv_rows_kernel,
            dim=layer["conv"].shape,
            inputs=[
                qkv,
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.conv1d.weight"
                ],
                self.runner.zero_bias,
                self.runner.conv_states[index],
                layer["conv"],
                False,
                1,
            ],
            device=self.device,
        )
        offset = 0
        for output in (layer["q"], layer["k"], layer["v"]):
            wp.launch(
                _split_last_axis_kernel,
                dim=output.shape,
                inputs=[layer["conv"], output, offset],
                device=self.device,
            )
            offset += output.shape[1]
        wp.launch(
            _update_conv_rows_state_kernel,
            dim=qkv.shape[1],
            inputs=[qkv, self.runner.conv_states[index]],
            device=self.device,
        )
        for source, output in (
            (layer["q"], layer["q_norm"]),
            (layer["k"], layer["k_norm"]),
        ):
            wp.launch_tiled(
                layer["lp_kernel"],
                dim=self.rows * self.runner.linear_key_heads,
                inputs=[
                    source.reshape((-1, self.runner.linear_key_size)),
                    output.reshape((-1, self.runner.linear_key_size)),
                    1.0e-6,
                ],
                block_dim=layer["lp_block"],
                device=self.device,
            )
        wp.launch(
            _prepare_gated_delta_kernel,
            dim=layer["decay"].shape,
            inputs=[
                self.tensors[layer["a"].outputs[0]],
                self.tensors[layer["b"].outputs[0]],
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.A_log"
                ],
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.dt_bias"
                ],
                self.runner.ssm_a_is_decay,
                layer["decay"],
                layer["beta"],
            ],
            device=self.device,
        )
        state = self.runner.recurrent_states[index]
        wp.launch_tiled(
            layer["attention_kernel"],
            dim=self.runner.linear_value_heads
            * _linear_attention_value_blocks(self.runner.linear_value_size),
            inputs=[
                layer["q_norm"],
                layer["k_norm"],
                layer["v"],
                state,
                layer["decay"],
                layer["beta"],
                layer["core"],
                state,
                layer["state_history"],
                self.rows,
                self.runner.linear_key_heads,
                self.runner.linear_key_heads,
                self.runner.linear_value_heads,
                self.runner.gguf_layout,
                True,
                False,
                True,
                True,
                self.runner.linear_key_size**-0.5,
            ],
            block_dim=32,
            device=self.device,
        )
        wp.launch_tiled(
            layer["gated_kernel"],
            dim=self.rows * self.runner.linear_value_heads,
            inputs=[
                layer["core"].reshape((-1, self.runner.linear_value_size)),
                self.tensors[layer["z"].outputs[0]].reshape(
                    (-1, self.runner.linear_value_size)
                ),
                self.runner.weights[
                    f"model.language_model.layers.{index}.linear_attn.norm.weight"
                ].reshape((1, self.runner.linear_value_size)),
                layer["gated"].reshape((-1, self.runner.linear_value_size)),
                self.runner.epsilon,
            ],
            block_dim=layer["gated_block"],
            device=self.device,
        )
        self._execute_op(layer["output"])
