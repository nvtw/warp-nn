# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Native text generation for Qwen4 MoE Safetensors checkpoints."""

import json
import weakref
from functools import partial
from pathlib import Path
from typing import Any

import warp as wp

from warp_nn.runtime._cublas import try_create_cublas
from warp_nn.runtime.autoregressive import AutoregressiveRunner
from warp_nn.runtime.formats.safetensors import SafeTensorArchive
from warp_nn.runtime.kernels import (
    _concat_axis_kernel,
    _gather_rows_kernel,
    _overlay_embedding_rows_kernel,
    _set_sequence_end,
    _update_conv_rows_state_kernel,
)
from warp_nn.runtime.operators import (
    LinearPlan,
    _allocate_partitioned_gqa,
    resolve_rope_parameters,
    reuse_operation_outputs,
    rotary_cache_values,
)
from warp_nn.runtime.qwen.decoder import QwenDecoderPlan
from warp_nn.runtime.qwen.experts import QwenMoEPlan, load_qwen_expert_weights
from warp_nn.runtime.qwen.gated_residual import Qwen4GatedResidual
from warp_nn.runtime.qwen.ngram import QwenNGramEmbedding
from warp_nn.runtime.qwen.per_layer_embedding import Qwen4PerLayerEmbedding
from warp_nn.runtime.qwen.sparse_attention import (
    Qwen4SparseIndexer,
    Qwen4SparseKeySelector,
)
from warp_nn.runtime.qwen.vision import QwenVisionRunner
from warp_nn.runtime.weights import cast_weight
from warp_nn.utils.device import parse_device

_TEXT = "model.language_model."
_EMBED = _TEXT + "embed_tokens.weight"
_MTP = "mtp."
_MTP_LAYER = _MTP + "layers.0."


@wp.kernel(enable_backward=False, module="unique")
def _repeat_embedding(embedding: wp.array3d[Any], residual: wp.array2d[Any]):
    row, column = wp.tid()
    residual[row, column] = embedding[0, row, column % embedding.shape[2]]


@wp.kernel(enable_backward=False, module="unique")
def _add_mtp_embedding(
    embedding: wp.array2d[Any], hidden: wp.array2d[Any], residual: wp.array2d[Any]
):
    row, column = wp.tid()
    width = embedding.shape[1]
    group = row * (residual.shape[1] // width) + column // width
    channel = column % width
    residual[row, column] = residual.dtype(
        wp.float32(hidden[group, channel]) + wp.float32(embedding[row, channel])
    )


class _Qwen4Plan(QwenDecoderPlan):
    """Fixed-row execution over the runner's persistent token state."""

    decode_batch = mapped_state = False

    def __init__(
        self,
        runner,
        rows,
        *,
        all_logits=False,
        external_embeddings=False,
        mtp=False,
        output_logits=True,
    ):
        self.runner = weakref.proxy(runner)
        self.rows, self.device, self.dtype = rows, runner.device, runner.dtype
        self.all_logits = all_logits
        self.mtp = mtp
        self.flash_prefill = rows >= 256 and not runner.sparse_caches
        self.input_ids = wp.empty((1, rows), dtype=wp.int64, device=self.device)
        self.position_ids = wp.empty_like(self.input_ids)
        self.rope_position_ids = wp.empty((3, rows), dtype=wp.int64, device=self.device)
        self.embedding = wp.empty(
            (1, rows, runner.hidden_size), dtype=self.dtype, device=self.device
        )
        self.external_embeddings = external_embeddings
        if external_embeddings:
            self.visual_embeddings = wp.empty(
                (rows, runner.hidden_size), dtype=self.dtype, device=self.device
            )
            self.visual_indices = wp.empty(rows, dtype=wp.int32, device=self.device)
        self.residual = wp.empty(
            (rows, runner.groups * runner.hidden_size),
            dtype=self.dtype,
            device=self.device,
        )
        self.tensors = dict(runner.weights)
        self.shapes = {name: weight.shape for name, weight in self.tensors.items()}
        self.ngram_inputs = {}
        self.layers = []
        self.dflash_taps = (
            {layer + 1: tap for tap, layer in enumerate(runner.dflash_target_layers)}
            if not mtp
            else {}
        )
        self.stable_rows = bool(self.dflash_taps)
        if self.dflash_taps:
            self.dflash_hidden = wp.empty(
                (rows, len(self.dflash_taps) * runner.hidden_size),
                dtype=self.dtype,
                device=self.device,
            )
        self._layer_buffer_pool = {"attention": {}, "residual": {}, "experts": {}}
        config = runner.config
        self.layer_indices = (
            (len(config["layer_types"]),) if mtp else range(len(config["layer_types"]))
        )
        if mtp:
            self._build_mtp_input()
        selector = None
        self.active_groups = None
        if self.flash_prefill:
            self.flash_position_ids = self.position_ids.flatten()
        if runner.sparse_caches:
            max_groups = runner.cache_capacity // config["indexer_compress_ratio"]
            selector = Qwen4SparseKeySelector(
                rows,
                max_groups,
                config["indexer_n_heads"],
                config["indexer_head_dim"],
                config["indexer_compress_ratio"],
                config["indexer_budget"],
                self.dtype,
                self.device,
                cache_only=not output_logits,
            )
            self.attention_partitions = (
                32 if rows == 1 or (all_logits and self.dflash_taps) else 4
            )
            self.partitioned_attention = {
                self.attention_partitions: _allocate_partitioned_gqa(
                    runner.query_heads,
                    runner.head_size,
                    self.dtype,
                    self.device,
                    self.attention_partitions,
                    rows=rows,
                    kv_heads=runner.kv_heads,
                    indexed=True,
                )
            }
        linear = dict(cublas=runner.cublas, stable_rows=self.stable_rows)
        common = dict(groups=runner.groups, epsilon=runner.epsilon, **linear)
        mixer_options = dict(common, scratch=self._layer_buffer_pool["residual"])
        for index in self.layer_indices:
            prefix = _MTP_LAYER if mtp else f"{_TEXT}layers.{index}."
            kind = "full_attention" if mtp else config["layer_types"][index]
            layer = {"kind": kind}
            if index in runner.ngram_tables:
                table = runner.ngram_tables[index]
                embeddings = wp.empty(
                    (rows, table.index.vocab_sizes.size * table.width),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.ngram_inputs[index] = embeddings
                layer["ple"] = Qwen4PerLayerEmbedding(
                    self.residual,
                    embeddings,
                    runner.weights,
                    prefix + "ple.",
                    runner.conv_states["ple", index],
                    dilation=config["ngram_size"],
                    **common,
                )
            attention_mix = Qwen4GatedResidual(
                self.residual,
                runner.weights,
                prefix + "attn_hyper_connection.",
                **mixer_options,
            )
            layer["attention_mix"] = attention_mix
            name = f"layer.{index}.mixed"
            self.tensors[name] = attention_mix.mixed
            self.shapes[name] = attention_mix.mixed.shape
            if kind == "linear_attention":
                self._build_linear_attention(
                    layer,
                    index,
                    prefix,
                    name,
                    gate_activation=config.get("output_gate_type") or "silu",
                )
            else:
                self._build_full_attention(layer, index, prefix, name)
                if selector is not None:
                    compressed, tail = runner.sparse_caches[index]
                    layer["indexer"] = Qwen4SparseIndexer(
                        attention_mix.mixed,
                        runner.weights,
                        prefix + "self_attn.indexer.",
                        selector,
                        compressed,
                        tail,
                        (runner.cos_cache, runner.sin_cache),
                        runner.rotary_dim,
                        runner.epsilon,
                        **linear,
                    )
            reuse_operation_outputs(
                layer,
                self.tensors,
                self._layer_buffer_pool["attention"],
                preserved_roles=("qkv",) if all_logits else (),
            )
            self.layers.append(layer)
            if not output_logits:
                continue
            mlp_mix = Qwen4GatedResidual(
                self.residual,
                runner.weights,
                prefix + "mlp_hyper_connection.",
                **mixer_options,
            )
            layer["mlp_mix"] = mlp_mix
            layer["experts"] = QwenMoEPlan(
                mlp_mix.mixed,
                runner.weights,
                prefix + "mlp.",
                top_k=config["num_experts_per_tok"],
                normalize=config.get("norm_topk_prob", True),
                block_shape=runner.block_shape,
                scratch=self._layer_buffer_pool["experts"],
                **linear,
            )
        self.output_head = None
        if output_logits:
            self.final_mix = Qwen4GatedResidual(
                self.residual,
                runner.weights,
                (_MTP if mtp else _TEXT) + "hyper_connection_mixer.",
                **mixer_options,
            )
            self.output_head = LinearPlan(
                self.final_mix.mixed if all_logits else self.final_mix.mixed[-1:],
                runner.weights["lm_head.weight"],
                **linear,
            )
        if all_logits:
            self.conv_snapshots = {
                index: wp.empty_like(state)
                for index, state in runner.conv_states.items()
            }
            self.tail_snapshots = {
                index: wp.empty_like(tail)
                for index, (_, tail) in runner.sparse_caches.items()
                if index in self.layer_indices
            }
        self._capture_ready = False

    def _build_mtp_input(self):
        hidden = self.runner.hidden_size
        self.target_hidden = wp.empty_like(self.residual)
        self.tensors.update(
            mtp_embedding=self.embedding.reshape((self.rows, hidden)),
            mtp_hidden=self.target_hidden,
        )
        self.shapes.update(
            mtp_embedding=(self.rows, hidden), mtp_hidden=self.target_hidden.shape
        )
        embedding_norm = self._rms(
            "mtp.embedding_norm", "mtp_embedding", _MTP + "pre_fc_norm_embedding.weight"
        )
        hidden_norm = self._rms(
            "mtp.hidden_norm", "mtp_hidden", _MTP + "pre_fc_norm_hidden.weight"
        )
        normalized = self.tensors["mtp.hidden_norm"].reshape((-1, hidden))
        self.tensors["mtp.hidden_groups"] = normalized
        self.shapes["mtp.hidden_groups"] = normalized.shape
        self.mtp_embedding_proj = self._linear(
            "mtp.projected_embedding",
            "mtp.embedding_norm",
            _MTP + "fc_embedding.weight",
        )
        self.mtp_hidden_proj = self._linear(
            "mtp.projected_hidden", "mtp.hidden_groups", _MTP + "fc_hidden.weight"
        )
        self.mtp_input_ops = (
            embedding_norm,
            hidden_norm,
            self.mtp_embedding_proj,
            self.mtp_hidden_proj,
        )

    def execute(self):
        if self.all_logits:
            for index, snapshot in self.conv_snapshots.items():
                wp.copy(snapshot, self.runner.conv_states[index])
            for index, snapshot in self.tail_snapshots.items():
                wp.copy(snapshot, self.runner.sparse_caches[index][1])
        wp.launch(
            _gather_rows_kernel,
            self.embedding.shape,
            inputs=[self.runner.weights[_EMBED], self.input_ids, self.embedding],
            device=self.device,
        )
        if self.external_embeddings:
            wp.launch(
                _overlay_embedding_rows_kernel,
                dim=self.visual_embeddings.shape,
                inputs=[
                    self.embedding.reshape(self.visual_embeddings.shape),
                    self.visual_embeddings,
                    self.visual_indices,
                ],
                device=self.device,
            )
        if self.mtp:
            for op in self.mtp_input_ops:
                self._execute_op(op)
            wp.launch(
                _add_mtp_embedding,
                self.residual.shape,
                inputs=[
                    self.tensors[self.mtp_embedding_proj.outputs[0]],
                    self.tensors[self.mtp_hidden_proj.outputs[0]],
                    self.residual,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                _repeat_embedding,
                self.residual.shape,
                inputs=[self.embedding, self.residual],
                device=self.device,
            )
        for index, layer in zip(self.layer_indices, self.layers, strict=True):
            if "ple" in layer:
                layer["ple"].execute()
            mixed = layer["attention_mix"].mix()
            tap = self.dflash_taps.get(index)
            if tap is not None:
                # The draft reads the next layer's attention input after stream mixing.
                width = self.runner.hidden_size
                wp.launch(
                    _concat_axis_kernel,
                    dim=mixed.size,
                    inputs=[
                        mixed.flatten(),
                        self.dflash_hidden.flatten(),
                        width,
                        self.dflash_hidden.shape[1],
                        1,
                        tap * width,
                    ],
                    device=self.device,
                )
            if self.output_head is None:
                self._execute_full_attention(layer, index, cache_only=True)
                continue
            if layer["kind"] == "linear_attention":
                self._execute_linear_attention(layer, index)
            else:
                self._execute_full_attention(layer, index)
            update = self.tensors[layer["output"].outputs[0]]
            layer["attention_mix"].inject(update, self.residual)
            layer["mlp_mix"].mix()
            layer["mlp_mix"].inject(layer["experts"].execute(), self.residual)
        if self.output_head is not None:
            self.final_mix.mix()
            return self.output_head.execute().reshape((-1, 1, self.runner.vocab_size))

    def restore_prefix(self, rows):
        for index, snapshot in self.conv_snapshots.items():
            wp.copy(self.runner.conv_states[index], snapshot)
        for index, layer in enumerate(self.layers):
            if layer["kind"] == "linear_attention":
                self._restore_linear_prefix(layer, index, rows)
            if "ple" in layer:
                ple = layer["ple"]
                inputs = ple.tensors["conv_input"][:rows]
                wp.launch(
                    _update_conv_rows_state_kernel,
                    inputs.shape[1],
                    inputs=[inputs, ple.state],
                    device=self.device,
                )
            if "indexer" in layer:
                indexer = layer["indexer"]
                wp.copy(indexer.tail, self.tail_snapshots[index])
                indexer.update_tail(self.runner.sequence_end, rows)


class Qwen4Runner(QwenVisionRunner, AutoregressiveRunner):
    """Load a Qwen4 MoE checkpoint and run native CUDA text generation."""

    centered_norm_scales = True
    gguf_layout = ssm_a_is_decay = False
    mtp_draft_tokens = 3

    def __init__(
        self,
        path,
        device=None,
        cache_capacity=4096,
        prefill_chunk_size=None,
        use_cublas=True,
        rope_scaling=None,
        vision_path=None,
        use_mtp=False,
        dflash_path=None,
    ):
        self.model_path = Path(path)
        self.vision_path = vision_path
        directory = (
            self.model_path if self.model_path.is_dir() else self.model_path.parent
        )
        document = json.loads((directory / "config.json").read_text(encoding="utf-8"))
        config = self.config = document.get("text_config", document)
        self.device = parse_device(device)
        if not self.device.is_cuda:
            raise ValueError("Qwen4 requires a CUDA device")
        self.cache_capacity = int(cache_capacity)
        self.prefill_chunk_size = (
            min(256, self.cache_capacity)
            if prefill_chunk_size is None
            else int(prefill_chunk_size)
        )
        if not 2 <= self.prefill_chunk_size <= self.cache_capacity:
            raise ValueError("Qwen4 requires 2 <= prefill_chunk_size <= cache_capacity")
        rope = resolve_rope_parameters(
            config["rope_parameters"],
            rope_scaling,
            config["max_position_embeddings"],
            self.cache_capacity,
        )
        layer_types = config["layer_types"]
        if len(layer_types) != config["num_hidden_layers"] or any(
            kind not in ("full_attention", "linear_attention") for kind in layer_types
        ):
            raise ValueError("Invalid Qwen4 layer types")
        self.use_mtp = bool(use_mtp)
        self.dflash_target_layers = ()
        self.dflash = None
        self._draft_lookup = None
        if dflash_path is not None:
            if self.use_mtp:
                raise ValueError("Qwen MTP and DFlash cannot be enabled together")
            from .dflash import dflash_target_layers

            dflash_path = Path(dflash_path)
            self.dflash_target_layers = dflash_target_layers(
                dflash_path, len(layer_types) - 1
            )
        mtp_config = config.get("mtp", {})
        if self.use_mtp and (
            config.get("mtp_num_hidden_layers") != 1
            or mtp_config.get("layer_types") != ["full_attention"]
            or mtp_config.get("rope_theta", rope["rope_theta"]) != rope["rope_theta"]
            or config.get("mtp_use_dedicated_embeddings", False)
        ):
            raise ValueError(
                "Qwen4 MTP requires a compatible embedded prediction layer"
            )
        quant = document.get("quantization_config")
        self.block_shape = None
        if quant:
            if (
                quant.get("quant_method") != "fp8"
                or len(quant.get("weight_block_size") or ()) != 2
            ):
                raise ValueError("Qwen4 supports BF16 or block-scaled FP8 checkpoints")
            self.block_shape = tuple(quant["weight_block_size"])
            if min(self.block_shape) <= 0:
                raise ValueError("Qwen4 FP8 block dimensions must be positive")
        self.groups = config["hc_count"]
        self.hidden_size = config["hidden_size"]
        self.vocab_size = config["vocab_size"]
        self.query_heads = config["num_attention_heads"]
        self.kv_heads = config["num_key_value_heads"]
        self.head_size = config["head_dim"]
        self.linear_key_heads = config["linear_num_key_heads"]
        self.linear_value_heads = config["linear_num_value_heads"]
        self.linear_key_size = config["linear_key_head_dim"]
        self.linear_value_size = config["linear_value_head_dim"]
        self.epsilon = config["rms_norm_eps"]
        self.linear_output_scales = {}
        self.cublas = try_create_cublas() if use_cublas else None

        archive = SafeTensorArchive(self.model_path)
        prefixes = (_TEXT, _MTP) if self.use_mtp else (_TEXT,)
        names = [
            name
            for name in archive.names
            if name.startswith(prefixes)
            and not any(
                part in name
                for part in (".ple_embedding.", ".experts.", ".shared_expert.")
            )
        ]
        self.weights = archive.load(self.device, [*names, "lm_head.weight"])
        self.dtype = self.weights[_EMBED].dtype
        if self.dtype not in (wp.float16, wp.bfloat16):
            raise ValueError("Qwen4 requires FP16 or BF16 activations")
        for name in names:
            if name.endswith((".A_log", ".dt_bias")):
                self.weights[name] = cast_weight(self.weights[name], wp.float32)
        self.zero_bias = wp.zeros(1, dtype=self.dtype, device=self.device)
        self.sequence_end = wp.zeros(1, dtype=wp.int32, device=self.device)
        self.conv_states, self.recurrent_states, self.kv_caches = {}, {}, {}
        self.sparse_caches, self.ngram_tables = {}, {}
        group_size = config["indexer_compress_ratio"]
        max_groups = self.cache_capacity // group_size
        eos = config["eos_token_id"]
        eos = eos[0] if isinstance(eos, list) else eos
        layer_specs = [
            (kind, f"{_TEXT}layers.{index}.") for index, kind in enumerate(layer_types)
        ]
        if self.use_mtp:
            layer_specs.append(("full_attention", _MTP_LAYER))
        for index, (kind, prefix) in enumerate(layer_specs):
            self.weights.update(
                load_qwen_expert_weights(
                    archive,
                    prefix + "mlp.",
                    config["num_experts"],
                    self.device,
                    block_shape=self.block_shape,
                )
            )
            if kind == "linear_attention":
                if self.dflash_target_layers:
                    attn = prefix + "linear_attn."
                    qkv_name = attn + "in_proj_qkv.weight"
                    a_name = attn + "in_proj_a.weight"
                    b_name = attn + "in_proj_b.weight"
                    qkv, a, b = (
                        self.weights[name] for name in (qkv_name, a_name, b_name)
                    )
                    if a.shape == b.shape and a.dtype == b.dtype:
                        heads, hidden = a.shape
                        qkv_rows = (
                            qkv.shape[0]
                            if qkv.shape[1] == hidden and qkv.dtype == a.dtype
                            else 0
                        )
                        combined = wp.empty(
                            (qkv_rows + 2 * heads, hidden),
                            dtype=a.dtype,
                            device=self.device,
                        )
                        gates = combined[qkv_rows:]
                        wp.copy(gates[:heads], a)
                        wp.copy(gates[heads:], b)
                        self.weights.update(
                            {
                                a_name: gates[:heads],
                                b_name: gates[heads:],
                                attn + "in_proj_ab.weight": gates,
                            }
                        )
                        if qkv_rows:
                            wp.copy(combined[:qkv_rows], qkv)
                            self.weights[qkv_name] = combined[:qkv_rows]
                            self.weights[attn + "in_proj_qkv_ab.weight"] = combined
                conv_width = (
                    2 * self.linear_key_heads * self.linear_key_size
                    + self.linear_value_heads * self.linear_value_size
                )
                self.conv_states[index] = wp.zeros(
                    (conv_width, config["linear_conv_kernel_dim"] - 1),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.recurrent_states[index] = wp.zeros(
                    (
                        self.linear_value_heads * self.linear_key_size,
                        self.linear_value_size,
                    ),
                    dtype=wp.float32,
                    device=self.device,
                )
            else:
                shape = (self.kv_heads * self.cache_capacity, self.head_size)
                self.kv_caches[index] = tuple(
                    wp.empty(shape, dtype=self.dtype, device=self.device)
                    for _ in range(2)
                )
                if max_groups > config["indexer_budget"] // group_size:
                    self.sparse_caches[index] = tuple(
                        wp.empty(
                            (rows, config["indexer_head_dim"]),
                            dtype=self.dtype,
                            device=self.device,
                        )
                        for rows in (max_groups, group_size)
                    )
            if index < len(layer_types) and index + 1 in config.get(
                "ple_layer_ids", ()
            ):
                self.ngram_tables[index] = QwenNGramEmbedding(
                    archive,
                    prefix + "ple.ple_embedding.",
                    shards=config["split_ngram_parts"],
                    eos_token_id=eos,
                    device=self.device,
                )
                self.conv_states["ple", index] = wp.zeros(
                    (
                        self.groups * self.hidden_size,
                        (config["ple_conv_kernel_size"] - 1) * config["ngram_size"],
                    ),
                    dtype=self.dtype,
                    device=self.device,
                )
        self.rotary_dim = int(self.head_size * rope.get("partial_rotary_factor", 1.0))
        cos, sin = rotary_cache_values(self.cache_capacity, self.rotary_dim, rope)
        self.cos_cache = wp.array(cos, dtype=self.dtype, device=self.device)
        self.sin_cache = wp.array(sin, dtype=self.dtype, device=self.device)
        self._ngram_context = max(
            (table.index.context_size for table in self.ngram_tables.values()),
            default=0,
        )
        self._decode_plan = _Qwen4Plan(self, 1)
        self._chunk_plan = _Qwen4Plan(self, self.prefill_chunk_size)
        self._verification_plans = {}
        if dflash_path is not None:
            from .dflash import DFlash2Draft, _PromptLookup

            if self.dtype != wp.bfloat16:
                raise ValueError("Qwen4 DFlash requires a BF16 activation checkpoint")
            # Short verification keeps the target cost below a full draft block.
            self.dflash = DFlash2Draft(self, dflash_path, verification_rows=4)
            self._draft_lookup = _PromptLookup(
                self.dflash.verification_rows - 1, self.dflash.cache_capacity
            )
        if self.use_mtp:
            self._mtp_index = len(layer_types)
            self._mtp_decode_plan = _Qwen4Plan(self, 1, mtp=True)
            self._mtp_sync_plans = {}
            self._mtp_carry = wp.empty_like(self._mtp_decode_plan.target_hidden)
            self._mtp_tail = (
                wp.empty_like(self.sparse_caches[self._mtp_index][1])
                if self._mtp_index in self.sparse_caches
                else None
            )
        self._initialize_sampling()
        reserve = max(4 << 30, self._lazy_plan_allocation_bound())
        for table in self.ngram_tables.values():
            if (
                table.scale is not None
                and table.nbytes + reserve <= self.device.free_memory
            ):
                table.make_resident(archive)
        self.reset()

    def reset(self):
        super().reset()
        self._recent_tokens = ()
        self._mtp_active = self.use_mtp
        if self.dflash is not None:
            self.dflash.reset()
            self._draft_lookup.reset()
        if self.use_mtp:
            self._mtp_carry.zero_()

    def _run(self, plan, graph_key=None, *, start=None):
        if self.sparse_caches and getattr(plan, "output_head", None) is not None:
            group_size = self.config["indexer_compress_ratio"]
            end = (self.sequence_length if start is None else start) + plan.rows
            groups = end // group_size
            budget = self.config["indexer_budget"] // group_size
            plan.active_groups = (
                0
                if groups <= budget
                else min(
                    self.cache_capacity // group_size, 1 << (groups - 1).bit_length()
                )
            )
            graph_key = (graph_key, plan.active_groups)
        return super()._run(plan, graph_key)

    def _stage_ngram(self, plan, token_ids):
        for index, table in self.ngram_tables.items():
            output = plan.ngram_inputs[index]
            if output.dtype == wp.bfloat16:
                table.gather(token_ids, history=self._recent_tokens, output=output)
            else:
                features = table.gather(token_ids, history=self._recent_tokens)
                wp.copy(output, cast_weight(features, output.dtype))

    def _run_multimodal_chunk(self, plan, token_ids):
        self._mtp_active = False
        self._stage_ngram(plan, token_ids)
        logits = self._run(plan)
        self._remember(token_ids)
        if self.dflash is not None:
            self.dflash.append_context(plan.dflash_hidden, self.sequence_length)
        return logits

    def _remember(self, token_ids):
        if self._ngram_context:
            self._recent_tokens = (*self._recent_tokens, *token_ids)[
                -self._ngram_context :
            ]
        if self._draft_lookup is not None:
            self._draft_lookup.append(token_ids)

    def _verify_rows(self, plan, token_ids):
        self._stage_ngram(plan, token_ids)
        return self._stage_rows(plan, token_ids)

    def _commit_verified_rows(self, plan, token_ids):
        if len(token_ids) < plan.rows:
            self.sequence_length -= plan.rows - len(token_ids)
            wp.launch(
                _set_sequence_end,
                dim=1,
                inputs=[self.sequence_end, self.sequence_length - 1],
                device=self.device,
            )
            rows = len(token_ids)
            super()._run(
                plan,
                ("restore_prefix", rows),
                execute=partial(plan.restore_prefix, rows),
            )
        self._remember(token_ids)

    def _verification_plan(self, rows):
        plan = self._verification_plans.get(rows)
        if plan is None:
            self._require_lazy_plan_headroom(rows)
            plan = self._verification_plans[rows] = _Qwen4Plan(
                self, rows, all_logits=True
            )
            self._record_plan_storage(plan)
        return plan

    def decode_dflash(self, token_id, *, sample=None):
        """Propose and verify a block, retaining only the accepted target states."""
        if self.dflash is None or not self.sequence_length:
            raise RuntimeError("Qwen4 DFlash requires an initialized draft and prompt")
        base = self.sequence_length
        rows = self.dflash.verification_rows
        if self.dflash.sequence_length != base:
            raise RuntimeError(
                "Qwen4 DFlash and target sequence states are out of sync"
            )
        if base + rows > self.cache_capacity or not 0 <= token_id < self.vocab_size:
            raise ValueError(
                "Qwen4 DFlash verification exceeds the cache or vocabulary"
            )
        plan = self._verification_plan(rows)
        drafts = self._draft_lookup.propose(int(token_id))
        if drafts is None:
            drafts = self.dflash.propose(int(token_id))
        inputs = [int(token_id), *drafts]
        logits = self._verify_rows(plan, inputs)
        accepted, correction = self._verify_drafts(logits, drafts, sample)
        valid = accepted + 1
        self._commit_verified_rows(plan, inputs[:valid])
        self.dflash.append_context(plan.dflash_hidden[:valid], base)
        return [*drafts[:accepted], correction], accepted

    def _mtp_sync_plan(self, rows):
        plan = self._mtp_sync_plans.get(rows)
        if plan is None:
            self._require_lazy_plan_headroom(rows)
            plan = self._mtp_sync_plans[rows] = _Qwen4Plan(
                self, rows, mtp=True, output_logits=False
            )
            self._record_plan_storage(plan)
        return plan

    def _stage_mtp(self, plan, tokens, start):
        if plan.rows == 1:
            self._stage_single_position(plan, tokens[0], start)
        else:
            self._stage_positions(plan, tokens, start)
        return self._run(plan, start=start)

    def _sync_mtp(self, tokens, hidden):
        rows = len(tokens)
        plan = self._mtp_sync_plan(rows)
        wp.copy(plan.target_hidden[:1], self._mtp_carry)
        if rows > 1:
            wp.copy(plan.target_hidden[1:], hidden[:-1])
        self._stage_mtp(plan, tokens, self.sequence_length - rows)
        wp.copy(self._mtp_carry, hidden[-1:])

    def decode_speculative(self, token_id, draft_tokens=None, *, sample=None):
        """Propose tokens with the embedded predictor and verify them in one pass."""
        if not self._mtp_active or not self.sequence_length:
            raise RuntimeError(
                "Qwen4 speculative decoding requires MTP and a text prompt"
            )
        if draft_tokens is None:
            draft_tokens = self.mtp_draft_tokens
        if not 1 <= draft_tokens <= 4:
            raise ValueError("Qwen4 supports one to four draft tokens")
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Qwen4 token is outside the vocabulary")
        base = self.sequence_length
        rows = draft_tokens + 1
        if base + rows > self.cache_capacity:
            raise ValueError("Qwen4 KV cache does not have room for verification")

        verifier = self._verification_plan(rows)

        plan = self._mtp_decode_plan
        tail = (
            self.sparse_caches[self._mtp_index][1]
            if self._mtp_tail is not None
            else None
        )
        inputs = [int(token_id)]
        wp.copy(plan.target_hidden, self._mtp_carry)
        for step in range(draft_tokens):
            logits = self._stage_mtp(plan, [inputs[-1]], base + step)
            inputs.append(self.sample_greedy(logits))
            if step + 1 < draft_tokens:
                wp.copy(plan.target_hidden, plan.residual)
                if step == 0 and tail is not None:
                    wp.copy(self._mtp_tail, tail)
        if tail is not None and draft_tokens > 1:
            wp.copy(tail, self._mtp_tail)
        logits = self._verify_rows(verifier, inputs)
        accepted, correction = self._verify_drafts(logits, inputs[1:], sample)
        valid = accepted + 1
        self._commit_verified_rows(verifier, inputs[:valid])
        if accepted:
            plan = self._mtp_sync_plan(accepted)
            wp.copy(plan.target_hidden, verifier.residual[:accepted])
            self._stage_mtp(plan, inputs[1:valid], base + 1)
        wp.copy(self._mtp_carry, verifier.residual[accepted:valid])
        return [*inputs[1:valid], correction], accepted

    def _stage_one(self, token_id, embeddings=None, positions=(), token_offset=0):
        if not 0 <= token_id < self.vocab_size:
            raise ValueError("Qwen4 token is outside the vocabulary")
        self._stage_ngram(self._decode_plan, (token_id,))
        logits = super()._stage_one(token_id, embeddings, positions, token_offset)
        self._remember((token_id,))
        if self._mtp_active:
            self._sync_mtp((token_id,), self._decode_plan.residual)
        if self.dflash is not None:
            self.dflash.append_context(
                self._decode_plan.dflash_hidden, self.sequence_length - 1
            )
        return logits

    def _stage_many(self, token_ids, embeddings=None, positions=(), token_offset=0):
        plan = self._plan_for_rows(len(token_ids))
        self._stage_ngram(plan, token_ids)
        logits = self._stage_rows(plan, token_ids, embeddings, positions, token_offset)
        self._remember(token_ids)
        if self._mtp_active:
            self._sync_mtp(token_ids, plan.residual)
        if self.dflash is not None:
            self.dflash.append_context(
                plan.dflash_hidden, self.sequence_length - plan.rows
            )
        return logits

    def _append(self, token_ids, embeddings=None, positions=()):
        if any(not 0 <= token < self.vocab_size for token in token_ids):
            raise ValueError("Qwen4 token is outside the vocabulary")
        return super()._append(token_ids, embeddings, positions)
