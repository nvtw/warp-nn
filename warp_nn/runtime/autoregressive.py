# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable fixed-buffer lifecycle for autoregressive native runners."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import contextmanager

import numpy as np
import warp as wp

from warp_nn.runtime.formats.gguf import (
    BlockQuantizedTensor,
)
from warp_nn.runtime.kernels import (
    _get_greedy_argmax_kernels,
    _get_top_k_kernels,
    _set_sequence_end,
    _stage_mrope_token_position,
    _stage_token_position,
)
from warp_nn.runtime.operators import (
    Operation,
)


class _PlanMemoryError(MemoryError):
    pass


class PromptCancelled(InterruptedError):
    """The caller interrupted prompt preparation."""


def _cuda_storage_intervals(
    value, seen: set[int] | None = None
) -> list[tuple[int, int]]:
    """Collect CUDA byte ranges reachable through plan storage containers."""
    if seen is None:
        seen = set()
    identity = id(value)
    if identity in seen:
        return []
    seen.add(identity)
    if isinstance(value, wp.array):
        if value.device.is_cuda and value.ptr and value.capacity:
            return [(int(value.ptr), int(value.ptr) + int(value.capacity))]
        return []
    if isinstance(value, BlockQuantizedTensor):
        return _cuda_storage_intervals((value.values, value.words, value.scales), seen)
    if isinstance(value, Operation):
        return _cuda_storage_intervals(value.attrs, seen)
    if isinstance(value, Mapping):
        intervals = []
        for item in value.values():
            intervals.extend(_cuda_storage_intervals(item, seen))
        return intervals
    if isinstance(value, (list, tuple, set)):
        intervals = []
        for item in value:
            intervals.extend(_cuda_storage_intervals(item, seen))
        return intervals
    return []


def _union_storage_bytes(intervals: list[tuple[int, int]]) -> int:
    """Return the byte size of overlapping storage ranges counted once."""
    total = 0
    end = 0
    for start, stop in sorted(intervals):
        if stop <= end:
            continue
        total += stop - max(start, end)
        end = stop
    return total


def _storage_bytes(value, excluded=()) -> int:
    intervals = _cuda_storage_intervals(value)
    excluded_intervals = _cuda_storage_intervals(excluded)
    return _union_storage_bytes(intervals + excluded_intervals) - _union_storage_bytes(
        excluded_intervals
    )


class AutoregressiveRunner:
    _sample_rows = 16
    _prefill_cancelled = None

    @contextmanager
    def interruptible_prefill(self, cancelled):
        previous = self._prefill_cancelled
        self._prefill_cancelled = cancelled
        try:
            yield
        finally:
            self._prefill_cancelled = previous

    def _check_prefill_cancelled(self):
        if self._prefill_cancelled is not None and self._prefill_cancelled():
            raise PromptCancelled()

    def _initialize_sampling(self) -> None:
        """Allocate the fixed device and bounded host buffers used by sampling."""
        self._sample_partial_values = wp.empty(
            self._sample_rows * 128, dtype=wp.float32, device=self.device
        )
        self._sample_partial_tokens = wp.empty(
            self._sample_rows * 128, dtype=wp.int32, device=self.device
        )
        self._sampled_token = wp.empty(
            self._sample_rows, dtype=wp.int32, device=self.device
        )
        self._sampled_token_host = wp.empty(
            self._sample_rows,
            dtype=wp.int32,
            device="cpu",
            pinned=self.device.is_cuda,
        )
        self._sampled_token_host_view = self._sampled_token_host.numpy()
        self._greedy_argmax_kernels = _get_greedy_argmax_kernels(1024, 128, self.dtype)

    def _record_plan_storage(self, plan) -> None:
        if not self.device.is_cuda:
            plan._owned_storage_bytes = 0
            plan._pool_storage_bytes = 0
            return
        persistent = (
            self.weights,
            getattr(self, "kv_caches", None),
            getattr(self, "conv_states", None),
            getattr(self, "recurrent_states", None),
            getattr(self, "cos_cache", None),
            getattr(self, "sin_cache", None),
            getattr(self, "sequence_end", None),
            getattr(self, "unit_scales", None),
            getattr(self, "zero_bias", None),
        )
        values = {
            name: value
            for name, value in vars(plan).items()
            if name not in {"runner", "graph", "graphs"}
            and not name.endswith("_storage_bytes")
        }
        plan._owned_storage_bytes = _storage_bytes(values, persistent)
        plan._pool_storage_bytes = _storage_bytes(
            getattr(plan, "_layer_buffer_pool", {}), persistent
        )

    def _lazy_plan_allocation_bound(self) -> int:
        if not hasattr(self._chunk_plan, "_owned_storage_bytes"):
            self._record_plan_storage(self._chunk_plan)
        return self._chunk_plan._owned_storage_bytes + (
            self._chunk_plan._pool_storage_bytes
        )

    def _require_lazy_plan_headroom(
        self, rows: int, required_bytes: int | None = None
    ) -> None:
        if not self.device.is_cuda:
            return
        required = (
            self._lazy_plan_allocation_bound()
            if required_bytes is None
            else required_bytes
        )
        free = self.device.free_memory
        if free < required:
            raise _PlanMemoryError(
                f"Cannot allocate a {rows}-row inference plan: "
                f"{required / 2**20:.1f} MiB of shape-derived headroom is required, "
                f"but only {free / 2**20:.1f} MiB is free"
            )

    def reset(self) -> None:
        """Clear recurrent state while retaining all preallocated buffers."""
        for state in self.conv_states.values():
            state.zero_()
        for state in self.recurrent_states.values():
            state.zero_()
        self.sequence_length = 0
        self.rope_delta = 0

    def _run(self, plan, graph_key=None, *, execute=None) -> wp.array | None:
        if execute is None:
            execute = plan.execute
        if self.device.is_cuda:
            if not hasattr(plan, "graphs"):
                plan.graphs = {}
                if getattr(plan, "graph", None) is not None:
                    plan.graphs[None] = (plan.graph, plan.outputs)
            graph_entry = plan.graphs.get(graph_key)
            if graph_entry is None and graph_key is not None:
                ready_keys = getattr(plan, "_capture_ready_keys", set())
                if graph_key not in ready_keys:
                    ready_keys.add(graph_key)
                    plan._capture_ready_keys = ready_keys
                    return execute()
            if graph_entry is None and not getattr(plan, "_capture_ready", True):
                plan._capture_ready = True
                return execute()
            if graph_entry is None and (
                getattr(plan, "_capture_disabled", False)
                or self.device.free_memory < getattr(plan, "_owned_storage_bytes", 0)
            ):
                plan._capture_disabled = True
                return execute()
            if graph_entry is None:
                wp.capture_begin(device=self.device)
                try:
                    outputs = execute()
                    graph_entry = (
                        wp.capture_end(device=self.device),
                        outputs,
                    )
                    plan.graphs[graph_key] = graph_entry
                except Exception:
                    wp.capture_end(device=self.device)
                    raise
            wp.capture_launch(graph_entry[0])
            return graph_entry[1]
        return execute()

    def _stage_embedding_overrides(
        self, plan, embeddings, positions, token_offset: int
    ) -> None:
        """Stage compact device embeddings into selected rows of a fixed plan."""
        mask = getattr(plan, "embedding_override_mask", None)
        if mask is None:
            if embeddings is not None:
                raise TypeError(
                    f"{type(self).__name__} does not support embedding overrides"
                )
            return
        mask.zero_()
        if embeddings is None:
            return
        rows = plan.input_ids.shape[1]
        host_mask = np.zeros((1, rows), dtype=np.bool_)
        destination = plan.embedding_overrides.flatten()
        source = embeddings.reshape((-1, embeddings.shape[-1])).flatten()
        width = embeddings.shape[-1]
        for source_row, position in enumerate(positions):
            local_row = int(position) - token_offset
            if 0 <= local_row < rows:
                wp.copy(
                    destination,
                    source,
                    dest_offset=local_row * width,
                    src_offset=source_row * width,
                    count=width,
                )
                host_mask[0, local_row] = True
        mask.assign(host_mask)

    def _stage_one(
        self, token_id: int, embeddings=None, positions=(), token_offset=0
    ) -> wp.array:
        plan = self._decode_plan
        self._stage_single_position(plan, token_id, self.sequence_length)
        self._stage_embedding_overrides(plan, embeddings, positions, token_offset)
        partitions = getattr(plan, "attention_partitions", 256)
        logits = self._run(plan, partitions)
        self.sequence_length += 1
        return logits

    def _stage_single_position(self, plan, token_id, position):
        if hasattr(plan, "rope_position_ids"):
            wp.launch(
                _stage_mrope_token_position,
                dim=1,
                inputs=[
                    plan.input_ids,
                    plan.position_ids,
                    plan.rope_position_ids,
                    self.sequence_end,
                    token_id,
                    position,
                    position + self.rope_delta,
                ],
                device=self.device,
            )
        else:
            wp.launch(
                _stage_token_position,
                dim=1,
                inputs=[
                    plan.input_ids,
                    plan.position_ids,
                    self.sequence_end,
                    token_id,
                    position,
                ],
                device=self.device,
            )

    def _plan_for_rows(self, rows: int):
        plans = getattr(self, "_chunk_plans", None)
        if plans is None:
            plans = self._chunk_plans = {self.prefill_chunk_size: self._chunk_plan}
        plan = plans.get(rows)
        if plan is None:
            self._require_lazy_plan_headroom(rows)
            plan = plans[rows] = type(self._chunk_plan)(self, rows)
            plan._capture_ready = False
            self._record_plan_storage(plan)
        return plan

    def _stage_many(
        self, token_ids: Sequence[int], embeddings=None, positions=(), token_offset=0
    ) -> wp.array:
        return self._stage_rows(
            self._plan_for_rows(len(token_ids)),
            token_ids,
            embeddings,
            positions,
            token_offset,
        )

    def _stage_rows(
        self,
        plan,
        token_ids: Sequence[int],
        embeddings=None,
        positions=(),
        token_offset=0,
    ) -> wp.array:
        end = self._stage_positions(plan, token_ids, self.sequence_length)
        self._stage_embedding_overrides(plan, embeddings, positions, token_offset)
        logits = self._run(plan)
        self.sequence_length = end
        return logits

    def _stage_positions(self, plan, token_ids, start):
        rows = plan.rows
        end = start + rows
        plan.input_ids.assign(np.asarray(token_ids, dtype=np.int64)[None, :])
        plan.position_ids.assign(np.arange(start, end, dtype=np.int64)[None, :])
        if hasattr(plan, "rope_position_ids"):
            plan.rope_position_ids.assign(
                np.broadcast_to(
                    np.arange(
                        start + self.rope_delta,
                        end + self.rope_delta,
                        dtype=np.int64,
                    ),
                    (3, rows),
                )
            )
        wp.launch(
            _set_sequence_end,
            dim=1,
            inputs=[self.sequence_end, end - 1],
            device=self.device,
        )
        return end

    def _append(
        self, token_ids: Sequence[int], embeddings=None, positions=()
    ) -> wp.array:
        if not token_ids:
            raise ValueError(f"{type(self).__name__} requires at least one token")
        if self.sequence_length + len(token_ids) > self.cache_capacity:
            raise ValueError(
                f"{type(self).__name__} token sequence exceeds cache_capacity"
            )
        if embeddings is not None:
            positions = tuple(int(position) for position in positions)
            target = getattr(self._decode_plan, "embedding_overrides", None)
            if (
                target is None
                or embeddings.ndim != 2
                or embeddings.shape[1] != target.shape[2]
                or embeddings.dtype != target.dtype
                or embeddings.device != target.device
            ):
                raise TypeError(
                    "embedding overrides must match the runner width, dtype, and device"
                )
            if len(positions) != embeddings.shape[0]:
                raise ValueError("each embedding override requires one token position")
            if len(set(positions)) != len(positions) or any(
                position < 0 or position >= len(token_ids) for position in positions
            ):
                raise ValueError(
                    "embedding override positions must be unique prompt indices"
                )
        elif positions:
            raise ValueError("embedding override positions require embeddings")
        logits = None
        denied_rows = set()
        start = 0
        while start < len(token_ids):
            self._check_prefill_cancelled()
            remaining = len(token_ids) - start
            rows = min(self.prefill_chunk_size, 1 << (remaining.bit_length() - 1))
            if rows in denied_rows:
                rows = max(
                    (
                        existing
                        for existing in getattr(self, "_chunk_plans", {})
                        if existing <= remaining
                    ),
                    default=1,
                )
            if rows == 1:
                logits = self._stage_one(
                    int(token_ids[start]), embeddings, positions, start
                )
            else:
                try:
                    logits = self._stage_many(
                        token_ids[start : start + rows], embeddings, positions, start
                    )
                except _PlanMemoryError:
                    denied_rows.add(rows)
                    rows = max(
                        (
                            existing
                            for existing in getattr(self, "_chunk_plans", {})
                            if existing < rows
                        ),
                        default=1,
                    )
                    if rows == 1:
                        logits = self._stage_one(
                            int(token_ids[start]), embeddings, positions, start
                        )
                    else:
                        logits = self._stage_many(
                            token_ids[start : start + rows],
                            embeddings,
                            positions,
                            start,
                        )
            start += rows
        return logits

    def prefill(self, token_ids: Sequence[int]) -> wp.array:
        """Reset state, process a prompt, and return its final logits."""
        self.reset()
        if len(token_ids) >= self.cache_capacity:
            raise ValueError(
                f"{type(self).__name__} prompt must leave room for one decoded token"
            )
        return self._append(token_ids)

    def prefill_with_embeddings(
        self, token_ids: Sequence[int], embeddings: wp.array, positions: Sequence[int]
    ) -> wp.array:
        """Prefill while replacing selected token rows with device embeddings."""
        self.reset()
        if len(token_ids) >= self.cache_capacity:
            raise ValueError(
                f"{type(self).__name__} prompt must leave room for one decoded token"
            )
        return self._append(token_ids, embeddings, positions)

    def append(self, token_ids: Sequence[int]) -> wp.array:
        """Append prompt tokens while retaining the current conversation state."""
        if self.sequence_length == 0:
            raise RuntimeError(
                f"{type(self).__name__}.append requires a preceding prefill"
            )
        return self._append(token_ids)

    def append_with_embeddings(
        self, token_ids: Sequence[int], embeddings: wp.array, positions: Sequence[int]
    ) -> wp.array:
        """Append tokens with selected device embeddings, retaining model state."""
        if self.sequence_length == 0:
            raise RuntimeError(
                f"{type(self).__name__}.append_with_embeddings requires a preceding prefill"
            )
        return self._append(token_ids, embeddings, positions)

    def decode(self, token_id: int) -> wp.array:
        """Append one generated token and return its logits."""
        if self.sequence_length == 0:
            raise RuntimeError(
                f"{type(self).__name__}.decode requires a preceding prefill"
            )
        if self.sequence_length >= self.cache_capacity:
            raise ValueError(f"{type(self).__name__} KV cache is full")
        return self._stage_one(token_id)

    def sample_greedy(self, logits: wp.array) -> int:
        """Select the largest logit while transferring only its token ID."""
        return int(self._sample_greedy_rows(logits)[0])

    def sample_greedy_rows(self, logits: wp.array) -> np.ndarray:
        """Select one argmax per leading logits row with one bounded transfer."""
        return self._sample_greedy_rows(logits).copy()

    def _verify_drafts(self, logits, drafts, sample):
        if sample is None:
            predictions = self.sample_greedy_rows(logits)
            accepted = next(
                (i for i, draft in enumerate(drafts) if draft != predictions[i]),
                len(drafts),
            )
            return accepted, int(predictions[accepted])
        for accepted in range(len(drafts) + 1):
            token = int(sample(logits[accepted : accepted + 1], drafts[:accepted]))
            if accepted == len(drafts) or token != drafts[accepted]:
                return accepted, token

    def _sample_greedy_rows(self, logits: wp.array) -> np.ndarray:
        if (
            logits.device != self.device
            or logits.dtype != self.dtype
            or logits.ndim != 3
        ):
            raise TypeError(
                f"{type(self).__name__}.sample_greedy_rows expects runner logits"
            )
        rows = logits.shape[0]
        if rows > self._sample_rows:
            raise ValueError(
                f"greedy sampling supports at most {self._sample_rows} rows"
            )
        wp.launch_tiled(
            self._greedy_argmax_kernels[0],
            dim=rows * 128,
            inputs=[logits, self._sample_partial_values, self._sample_partial_tokens],
            block_dim=256,
            device=self.device,
        )
        wp.launch_tiled(
            self._greedy_argmax_kernels[1],
            dim=rows,
            inputs=[
                self._sample_partial_values,
                self._sample_partial_tokens,
                self._sampled_token,
                logits.shape[2],
            ],
            block_dim=128,
            device=self.device,
        )
        wp.copy(self._sampled_token_host, self._sampled_token, count=rows)
        wp.synchronize_stream(self.device)
        return self._sampled_token_host_view[:rows]

    def read_top_k(
        self,
        logits: wp.array,
        top_k: int,
        *,
        token_start: int = 0,
        token_stop: int | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return exact top-k values and token IDs with a bounded host transfer."""
        if (
            logits.device != self.device
            or logits.dtype != self.dtype
            or logits.ndim != 3
            or logits.shape[0] != 1
            or logits.shape[1] == 0
        ):
            raise TypeError(f"{type(self).__name__}.read_top_k expects runner logits")
        full_vocabulary = logits.shape[2]
        if full_vocabulary != int(self.config["vocab_size"]):
            raise ValueError(
                f"{type(self).__name__}.read_top_k received an unexpected vocabulary"
            )
        token_stop = full_vocabulary if token_stop is None else token_stop
        if not 0 <= token_start < token_stop <= full_vocabulary:
            raise ValueError("top-k token interval is outside the vocabulary")
        row_offset = (logits.shape[1] - 1) * full_vocabulary
        logits = logits.flatten()[
            row_offset + token_start : row_offset + token_stop
        ].reshape((1, 1, token_stop - token_start))
        vocabulary = token_stop - token_start
        if not 1 <= top_k <= 64:
            raise ValueError("top_k must be between 1 and 64")
        top_k = min(top_k, vocabulary)
        if not self.device.is_cuda:
            values = np.asarray(logits.numpy(), dtype=np.float32).reshape(
                -1, vocabulary
            )[-1]
            tokens = np.lexsort((np.arange(vocabulary), -values))[:top_k]
            return values[tokens], tokens.astype(np.int32) + token_start

        tile_width = 512
        partial_count = (vocabulary + tile_width - 1) // tile_width
        maximum_k = min(32 if top_k <= 32 else 64, vocabulary)
        merge_groups = min(16, tile_width // maximum_k)
        states = getattr(self, "_top_k_states", None)
        if states is None:
            states = self._top_k_states = {}
        state_key = (vocabulary, maximum_k)
        state = states.get(state_key)
        if state is None:
            candidate_count = partial_count * maximum_k
            merge_count = (partial_count + merge_groups - 1) // merge_groups
            values = wp.empty(candidate_count, dtype=wp.float32, device=self.device)
            tokens = wp.empty(candidate_count, dtype=wp.int32, device=self.device)
            merge_values = wp.empty(
                merge_count * maximum_k, dtype=wp.float32, device=self.device
            )
            merge_tokens = wp.empty(
                merge_count * maximum_k, dtype=wp.int32, device=self.device
            )
            host_values = wp.empty(
                maximum_k, dtype=wp.float32, device="cpu", pinned=True
            )
            host_tokens = wp.empty(maximum_k, dtype=wp.int32, device="cpu", pinned=True)
            state = states[state_key] = (
                _get_top_k_kernels(tile_width, maximum_k, self.dtype),
                values,
                tokens,
                merge_values,
                merge_tokens,
                host_values,
                host_tokens,
            )
        # Preserve the established inspection/debug handle while range-specific
        # buffers live in the keyed cache above.
        self._top_k_state = state
        (
            kernels,
            values,
            tokens,
            merge_values,
            merge_tokens,
            host_values,
            host_tokens,
        ) = state
        wp.launch_tiled(
            kernels[0],
            dim=partial_count,
            inputs=[logits, values, tokens],
            block_dim=256,
            device=self.device,
        )
        source_values, source_tokens = values, tokens
        target_values, target_tokens = merge_values, merge_tokens
        input_groups = partial_count
        while input_groups > 1:
            output_groups = (input_groups + merge_groups - 1) // merge_groups
            wp.launch_tiled(
                kernels[1],
                dim=output_groups,
                inputs=[
                    source_values,
                    source_tokens,
                    target_values,
                    target_tokens,
                    input_groups,
                ],
                block_dim=256,
                device=self.device,
            )
            source_values, target_values = target_values, source_values
            source_tokens, target_tokens = target_tokens, source_tokens
            input_groups = output_groups
        wp.copy(host_values, source_values, count=top_k)
        wp.copy(host_tokens, source_tokens, count=top_k)
        wp.synchronize_stream(self.device)
        return (
            host_values.numpy()[:top_k].copy(),
            host_tokens.numpy()[:top_k].copy() + token_start,
        )
