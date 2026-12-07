# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Row addressing and lookup for Qwen n-gram embedding tables."""

from collections.abc import Sequence
from typing import Any

import numpy as np
import warp as wp

from warp_nn.runtime.kernels import _decode_e4m3, _dequantize_e4m3_kernel


@wp.kernel(enable_backward=False, module="unique")
def _gather_fp8_rows(
    table: wp.array2d[wp.uint8],
    indices: wp.array2d[wp.int64],
    scale: wp.array1d[Any],
    output: wp.array2d[Any],
):
    row, column = wp.tid()
    width = table.shape[1]
    index = indices[row, column // width]
    value = _decode_e4m3(table[index, column % width])
    output[row, column] = output.dtype(value * wp.float32(scale[0]))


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
    """Gather n-gram embeddings from host mappings or a resident FP8 table."""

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
        self.shard_names = tuple(
            f"{table}shard_{index}.weight" for index in range(shards)
        )
        metadata = [archive.metadata(name) for name in self.shard_names]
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
        self.resident = None
        self.nbytes = sum(entry.nbytes for entry in metadata)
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

    def make_resident(self, archive):
        """Upload the official FP8 table without expanding it to BF16."""
        if self.resident is not None:
            return
        if self.scale is None or not self.device.is_cuda:
            raise ValueError("Resident n-gram tables require FP8 and CUDA")
        table = wp.empty(
            (self.rows_per_shard * len(self.shard_names), self.width),
            dtype=wp.uint8,
            device=self.device,
        )
        archive.load_into(
            {
                name: table[
                    index * self.rows_per_shard : (index + 1) * self.rows_per_shard
                ]
                for index, name in enumerate(self.shard_names)
            }
        )
        self.resident = table
        self.tables = ()

    def gather(
        self, token_ids: Sequence[int], *, history: Sequence[int] = (), output=None
    ) -> wp.array:
        """Gather the rows referenced by this token chunk."""
        rows = self.index.rows(token_ids, history=history)
        shape = (len(token_ids), rows.shape[1] * self.width)
        if output is not None and (
            output.shape != shape
            or output.device != self.device
            or output.dtype != wp.bfloat16
        ):
            raise ValueError(
                "Qwen n-gram output must match the BF16 token rows and device"
            )
        if self.resident is not None:
            if output is None:
                output = wp.empty(shape, dtype=wp.bfloat16, device=self.device)
            indices = wp.array(rows, device=self.device)
            wp.launch(
                _gather_fp8_rows,
                shape,
                inputs=[self.resident, indices, self.scale, output],
                device=self.device,
            )
            return output
        shard_ids, local_rows = np.divmod(rows, self.rows_per_shard)
        payload = np.empty((*rows.shape, self.width), dtype=self.storage_dtype)
        if len(token_ids) == 1:
            for column, (shard, local_row) in enumerate(
                zip(shard_ids[0], local_rows[0])
            ):
                payload[0, column] = self.tables[shard][local_row]
        else:
            for shard in np.unique(shard_ids):
                selected = shard_ids == shard
                payload[selected] = self.tables[shard][local_rows[selected]]
        packed = wp.array(payload.reshape(shape), device=self.device)
        if self.scale is None:
            values = packed.view(wp.bfloat16)
            if output is None:
                return values
            wp.copy(output, values)
            return output
        if output is None:
            output = wp.empty(shape, dtype=wp.bfloat16, device=self.device)
        wp.launch(
            _dequantize_e4m3_kernel,
            output.size,
            inputs=[packed.flatten(), self.scale, output.flatten()],
            device=self.device,
        )
        return output
