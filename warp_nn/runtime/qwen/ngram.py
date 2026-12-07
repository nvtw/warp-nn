# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Host-side row addressing for Qwen n-gram embedding tables."""

from collections.abc import Sequence

import numpy as np
import warp as wp

from warp_nn.runtime.kernels import _dequantize_e4m3_kernel


class QwenNGramIndex:
    """Map tokens to rows using the indexing metadata shipped in a checkpoint."""

    def __init__(self, multipliers, vocab_sizes, offsets, *, eos_token_id):
        self.multipliers = np.asarray(multipliers, dtype=np.int64)
        self.vocab_sizes = np.asarray(vocab_sizes, dtype=np.int64)
        self.offsets = np.asarray(offsets, dtype=np.int64)
        self.eos_token_id = int(eos_token_id)
        if self.multipliers.ndim != 1 or len(self.multipliers) < 2:
            raise ValueError("Qwen n-gram indexing requires a multiplier per order")
        self.context_size = len(self.multipliers) - 1
        if (
            self.vocab_sizes.ndim != 1
            or self.vocab_sizes.shape != self.offsets.shape
            or self.vocab_sizes.size < self.context_size
            or self.vocab_sizes.size % self.context_size
            or np.any(self.vocab_sizes <= 0)
            or np.any(self.offsets < 0)
        ):
            raise ValueError("Invalid Qwen n-gram head sizes or offsets")
        self.heads_per_order = self.vocab_sizes.size // self.context_size

    def rows(
        self, token_ids: Sequence[int], *, history: Sequence[int] = ()
    ) -> np.ndarray:
        """Return one table row per n-gram head for each new token."""
        previous = np.asarray(history[-self.context_size :], dtype=np.int64)
        tokens = np.asarray(token_ids, dtype=np.int64)
        if previous.ndim != 1 or tokens.ndim != 1:
            raise ValueError("Qwen n-gram indexing expects one token sequence")
        eos = self.eos_token_id
        context = np.full(self.context_size, eos, dtype=np.int64)
        context[self.context_size - len(previous) :] = previous
        sequence = np.concatenate((context, tokens))
        start = self.context_size
        result = np.empty((tokens.size, self.vocab_sizes.size), dtype=np.int64)
        mixed = tokens * self.multipliers[0]
        in_segment = np.ones(tokens.size, dtype=bool)
        for position in range(1, start + 1):
            shifted = sequence[start - position : start - position + tokens.size]
            in_segment &= shifted != eos
            mixed ^= np.where(in_segment, shifted, eos) * self.multipliers[position]
            head_start = (position - 1) * self.heads_per_order
            heads = slice(head_start, head_start + self.heads_per_order)
            result[:, heads] = (
                mixed[:, None] % self.vocab_sizes[heads] + self.offsets[heads]
            )
        return result


class QwenNGramEmbedding:
    """Gather n-gram embeddings from host-mapped checkpoint shards."""

    def __init__(self, archive, prefix: str, *, shards: int, eos_token_id: int, device):
        names = [
            prefix + suffix
            for suffix in (
                "layer_multipliers",
                "ngram_heads_vocab_sizes",
                "ngram_heads_offsets",
            )
        ]
        config = archive.load("cpu", names)
        self.index = QwenNGramIndex(
            *(config[name].numpy() for name in names), eos_token_id=eos_token_id
        )
        if shards < 1:
            raise ValueError("Qwen n-gram embedding requires at least one table shard")
        table = prefix + "ngram_embedding."
        metadata = [
            archive.metadata(f"{table}shard_{index}.weight") for index in range(shards)
        ]
        self.format = metadata[0].format
        if self.format not in ("BF16", "F8_E4M3"):
            raise TypeError(f"Unsupported Qwen n-gram embedding format {self.format}")
        self.rows_per_shard, self.width = metadata[0].shape
        if (
            self.rows_per_shard <= 0
            or self.width <= 0
            or any(
                entry.format != self.format or entry.shape != metadata[0].shape
                for entry in metadata
            )
        ):
            raise ValueError(
                "Qwen n-gram embedding shards must have equal nonempty shapes and formats"
            )
        capacity = self.rows_per_shard * shards
        if np.any(self.index.offsets + self.index.vocab_sizes > capacity):
            raise ValueError("Qwen n-gram head ranges exceed the embedding table")
        self.device = wp.get_device(device)
        self.scale = None
        if self.format == "F8_E4M3":
            scale_name = table + "weight_scale"
            self.scale = archive.load(self.device, [scale_name])[scale_name].flatten()
            if self.scale.size != 1:
                raise ValueError("Qwen FP8 n-gram embeddings require one global scale")
        self.storage_dtype = np.uint8 if self.scale is not None else np.dtype("<u2")
        self.tables = tuple(
            np.memmap(
                entry.shard,
                dtype=self.storage_dtype,
                mode="r",
                offset=entry.offset,
                shape=entry.shape,
            )
            for entry in metadata
        )

    def gather(
        self, token_ids: Sequence[int], *, history: Sequence[int] = ()
    ) -> wp.array:
        """Upload only the rows referenced by the current prefill or decode."""
        rows = self.index.rows(token_ids, history=history)
        shard_ids, local_rows = np.divmod(rows, self.rows_per_shard)
        payload = np.empty((*rows.shape, self.width), dtype=self.storage_dtype)
        for shard in np.unique(shard_ids):
            selected = shard_ids == shard
            payload[selected] = self.tables[shard][local_rows[selected]]
        shape = (len(token_ids), rows.shape[1] * self.width)
        packed = wp.array(payload.reshape(shape), device=self.device)
        if self.scale is None:
            return packed.view(wp.bfloat16)
        output = wp.empty(shape, dtype=wp.bfloat16, device=self.device)
        wp.launch(
            _dequantize_e4m3_kernel,
            output.size,
            inputs=[packed.flatten(), self.scale, output.flatten()],
            device=self.device,
        )
        return output
