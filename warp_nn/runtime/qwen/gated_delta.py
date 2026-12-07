# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Shared Gated DeltaNet execution for Qwen decoder plans."""

import warp as wp

from warp_nn.runtime.kernels import (
    _get_causal_conv_decode_batch_kernels,
    _get_gated_delta_decode_batch_kernel,
    _get_gated_rms_norm_kernel,
    _get_linear_attention_kernel,
    _get_lp_normalization_kernel,
    _launch_causal_conv_rows,
    _linear_attention_value_blocks,
    _prepare_gated_delta_kernel,
    _update_conv_rows_state_kernel,
)


class QwenGatedDeltaPlan:
    """Build per-layer projections and apply Qwen Gated DeltaNet state updates."""

    def _restore_linear_prefix(self, layer, index, rows):
        if rows < self.rows:
            state = self.runner.recurrent_states[index]
            wp.copy(state, layer["state_history"][rows - 1])
        qkv = self._convolution_input(layer)[:rows]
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
        heads = self.runner.linear_value_heads
        qk_heads = 2 * self.runner.linear_key_heads
        key_size = self.runner.linear_key_size
        qk_width = qk_heads * key_size
        conv_dim = qk_width + heads * self.runner.linear_value_size
        packed_weight = attn + "in_proj_qkv_ab.weight"
        stable = getattr(self, "stable_rows", False) and self.rows in (1, 2, 4, 8)
        # The stable projection planner switches from vector to grouped at width 32.
        packed = (
            stable
            and packed_weight in self.tensors
            and self.shapes[packed_weight][0] == conv_dim + 2 * heads
            and (min(heads, conv_dim) >= 32 or conv_dim + 2 * heads < 32)
        )
        layer["qkv"] = self._linear(
            f"layer.{index}.qkv",
            x,
            packed_weight if packed else attn + "in_proj_qkv.weight",
            projection_q8_cache,
        )
        layer["packed_qkv"] = packed
        layer["z"] = self._linear(
            f"layer.{index}.z", x, attn + "in_proj_z.weight", projection_q8_cache
        )
        gates = attn + "in_proj_ab.weight"
        # Packing must preserve the projection's reduction order.
        if not packed:
            if stable and gates in self.tensors and not 16 <= heads < 32:
                layer["ab"] = self._linear(f"layer.{index}.ab", x, gates)
            else:
                for name in ("a", "b"):
                    layer[name] = self._linear(
                        f"layer.{index}.{name}",
                        x,
                        attn + f"in_proj_{name}.weight",
                        projection_q8_cache,
                    )
        conv = wp.empty((self.rows, conv_dim), dtype=self.dtype, device=self.device)
        layer["conv"] = conv
        # Keep the full convolution row stride between packed Q/K rows.
        layer["qk"] = wp.array(
            ptr=conv.ptr,
            shape=(self.rows, qk_heads, key_size),
            strides=(conv.strides[0], key_size * conv.strides[1], conv.strides[1]),
            capacity=conv.capacity,
            dtype=self.dtype,
            device=self.device,
            copy=False,
        )
        layer["q_norm"] = conv[:, : qk_width // 2]
        layer["k_norm"] = conv[:, qk_width // 2 : qk_width]
        layer["v"] = conv[:, qk_width:]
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
            key_size, self.dtype, packed=True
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

    def _convolution_input(self, layer):
        qkv = self.tensors[layer["qkv"].outputs[0]]
        return qkv[:, : layer["conv"].shape[1]] if layer["packed_qkv"] else qkv

    def _prepare_linear_attention(self, layer: dict, index: int) -> None:
        wp.launch_tiled(
            layer["lp_kernel"],
            dim=self.rows * layer["qk"].shape[1],
            inputs=[layer["qk"], layer["qk"], 1.0e-6],
            block_dim=layer["lp_block"],
            device=self.device,
        )
        if layer["packed_qkv"] or "ab" in layer:
            if layer["packed_qkv"]:
                projected = self.tensors[layer["qkv"].outputs[0]][
                    :, layer["conv"].shape[1] :
                ]
            else:
                op = layer["ab"]
                self._execute_op(op)
                projected = self.tensors[op.outputs[0]]
            heads = self.runner.linear_value_heads
            a, b = projected[:, :heads], projected[:, heads:]
        else:
            a_op, b_op = layer["a"], layer["b"]
            self._execute_op(a_op)
            self._execute_op(b_op)
            a, b = self.tensors[a_op.outputs[0]], self.tensors[b_op.outputs[0]]
        wp.launch(
            _prepare_gated_delta_kernel,
            dim=layer["decay"].shape,
            inputs=[
                a,
                b,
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

    def _finish_linear_attention(self, layer: dict, index: int) -> None:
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

    def _execute_linear_attention_batch(self, layer: dict, index: int) -> None:
        for name in ("qkv", "z"):
            self._execute_op(layer[name])
        qkv = self._convolution_input(layer)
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
        self._prepare_linear_attention(layer, index)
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
        self._finish_linear_attention(layer, index)

    def _execute_linear_attention(
        self, layer: dict, index: int, *, advance_conv_state: bool = True
    ) -> None:
        if self.decode_batch:
            self._execute_linear_attention_batch(layer, index)
            return
        for name in ("qkv", "z"):
            self._execute_op(layer[name])
        qkv = self._convolution_input(layer)
        _launch_causal_conv_rows(
            qkv,
            self.runner.weights[
                f"model.language_model.layers.{index}.linear_attn.conv1d.weight"
            ],
            self.runner.zero_bias,
            self.runner.conv_states[index],
            layer["conv"],
            False,
            1,
            advance_state=advance_conv_state,
        )
        self._prepare_linear_attention(layer, index)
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
        self._finish_linear_attention(layer, index)
