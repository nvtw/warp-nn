# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
import pytest
import warp as wp

from tests.utilities import write_safetensors
from warp_nn.runtime.formats.safetensors import SafeTensorArchive
from warp_nn.runtime.kernels import _get_gated_rms_norm_kernel
from warp_nn.runtime.qwen.gated_residual import Qwen4GatedResidual
from warp_nn.runtime.qwen.ngram import QwenNGramEmbedding, QwenNGramIndex
from warp_nn.runtime.qwen.per_layer_embedding import Qwen4PerLayerEmbedding


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_qwen4_delta_norm_uses_sigmoid_output_gate():
    source = np.array([[1.0, -2.0, 3.0], [-1.0, 1.0, -2.0]], dtype=np.float16)
    logits = np.array([[-2.0, 0.0, 1.0], [1.0, -1.0, 0.0]], dtype=np.float16)
    scale = np.array([[1.5, 0.7, 1.1]], dtype=np.float16)
    source_f32 = source.astype(np.float32)
    normalized = source_f32 / np.sqrt(
        np.mean(source_f32**2, axis=-1, keepdims=True) + 1e-6
    )
    expected = (normalized.astype(np.float16) * scale) / (
        1.0 + np.exp(-logits.astype(np.float32))
    )

    device = "cuda:0"
    block_dim, kernel = _get_gated_rms_norm_kernel(
        source.shape[-1], wp.float16, gate_activation="sigmoid"
    )
    output = wp.empty(source.shape, dtype=wp.float16, device=device)
    wp.launch_tiled(
        kernel,
        dim=source.shape[0],
        inputs=[
            *(wp.array(x, device=device) for x in (source, logits, scale)),
            output,
            1e-6,
        ],
        device=device,
        block_dim=block_dim,
    )
    np.testing.assert_allclose(output.numpy(), expected, atol=8e-4)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_per_layer_embedding_matches_reference_across_prefill_and_decode():
    rng = np.random.default_rng(39)
    rows, groups, hidden, dilation = 8, 2, 17, 3
    channels = groups * hidden
    residual = rng.normal(size=(rows, channels)).astype(np.float16)
    embeddings = rng.normal(size=(rows, hidden)).astype(np.float16)
    weights = {
        name: rng.normal(0, 0.15, size=shape).astype(np.float16)
        for name, shape in {
            "key_proj.weight": (channels, hidden),
            "value_proj.weight": (hidden, hidden),
            "norm_key.weight": (channels,),
            "norm_query.weight": (channels,),
            "norm_conv.weight": (channels,),
            "conv1d.weight": (channels, 1, 3),
        }.items()
    }

    def rms(values, weight):
        grouped = values.astype(np.float32).reshape(rows, groups, hidden)
        grouped /= np.sqrt(np.mean(grouped**2, axis=-1, keepdims=True) + 1e-6)
        return (
            grouped.reshape(rows, channels) * (1.0 + weight.astype(np.float32))
        ).astype(np.float16)

    key = rms(embeddings @ weights["key_proj.weight"].T, weights["norm_key.weight"])
    query = rms(residual, weights["norm_query.weight"])
    value = embeddings @ weights["value_proj.weight"].T
    dot = (key * query).reshape(rows, groups, hidden).sum(axis=-1).astype(np.float16)
    scores = (dot / np.sqrt(hidden)).astype(np.float16)
    roots = (np.sign(scores) * np.sqrt(np.maximum(abs(scores), 1e-6))).astype(
        np.float16
    )
    gate = (1.0 / (1.0 + np.exp(-roots.astype(np.float32)))).astype(np.float16)
    gated = (gate[:, :, None] * value[:, None, :]).reshape(rows, channels)
    normalized = rms(gated, weights["norm_conv.weight"])
    padded = np.pad(normalized.astype(np.float32), ((2 * dilation, 0), (0, 0)))
    conv = sum(
        padded[tap * dilation : tap * dilation + rows]
        * weights["conv1d.weight"][:, 0, tap]
        for tap in range(3)
    )
    conv = (conv / (1.0 + np.exp(-conv))).astype(np.float16)
    expected = residual + (gated + conv)

    device = "cuda:0"
    device_weights = {
        key: wp.array(value, device=device) for key, value in weights.items()
    }
    for boundaries in ((0, rows), (0, 3, 7, rows)):
        state = wp.zeros((channels, 2 * dilation), dtype=wp.float16, device=device)
        result = []
        for start, end in zip(boundaries[:-1], boundaries[1:]):
            actual = wp.array(residual[start:end], device=device)
            plan = Qwen4PerLayerEmbedding(
                actual,
                wp.array(embeddings[start:end], device=device),
                device_weights,
                "",
                state,
                groups=groups,
                dilation=dilation,
                epsilon=1e-6,
            )
            plan.execute()
            result.append(actual.numpy())
        np.testing.assert_allclose(
            np.concatenate(result), expected, atol=3e-3, rtol=2e-3
        )
        np.testing.assert_allclose(
            state.numpy(), normalized[-2 * dilation :].T, atol=4e-3, rtol=3e-3
        )


def test_ngram_rows_match_incremental_decode_and_reset_at_eos():
    eos = 3
    index = QwenNGramIndex(
        [11, 17, 31], [7, 11, 13, 17], [0, 7, 18, 31], eos_token_id=eos
    )
    tokens = [2, 17, eos, 17, 5, 17]
    rows = index.rows(tokens)
    for position, token in enumerate(tokens):
        np.testing.assert_array_equal(
            index.rows([token], history=tokens[:position])[0], rows[position]
        )
    bigram = (17 * 11) ^ (eos * 17)
    trigram = bigram ^ (eos * 31)
    np.testing.assert_array_equal(
        rows[3], [bigram % 7, bigram % 11 + 7, trigram % 13 + 18, trigram % 17 + 31]
    )
    np.testing.assert_array_equal(index.rows(tokens[3:]), rows[3:])


@pytest.mark.parametrize("fp8", [False, True])
def test_ngram_gather_reads_only_selected_rows_from_shards(tmp_path, fp8):
    prefix = "ple."
    members = {}
    for name, data in {
        "layer_multipliers": [1, 1],
        "ngram_heads_vocab_sizes": [4],
        "ngram_heads_offsets": [0],
    }.items():
        values = np.asarray(data, dtype="<i8")
        members[prefix + name] = ("I64", values.shape, values.tobytes())
    values = np.array([[0.0, 1.0], [2.0, -1.0], [0.5, 3.0], [4.0, 8.0]], dtype="<f4")
    if fp8:
        bits = np.array([[0, 56], [64, 184], [48, 68], [72, 80]], dtype=np.uint8)
        members[prefix + "ngram_embedding.weight_scale"] = (
            "F32",
            (1,),
            np.float32(2.0).tobytes(),
        )
    else:
        bits = (values.view("<u4") >> 16).astype("<u2")
    for shard, part in enumerate(np.split(bits, 2)):
        members[f"{prefix}ngram_embedding.shard_{shard}.weight"] = (
            "F8_E4M3" if fp8 else "BF16",
            part.shape,
            part.tobytes(),
        )
    checkpoint = tmp_path / "model.safetensors"
    write_safetensors(checkpoint, members)
    table = QwenNGramEmbedding(
        SafeTensorArchive(checkpoint), prefix, shards=2, eos_token_id=0, device="cpu"
    )
    actual = table.gather([1, 3, 3, 0]).numpy().astype(np.float32)
    np.testing.assert_array_equal(actual, values[[1, 2, 0, 3]] * (2.0 if fp8 else 1.0))


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_gated_residual_mixes_and_injects_distinct_groups():
    rng = np.random.default_rng(42)
    rows, groups, width, rank = 2, 4, 17, 8
    channels = groups * width
    residual = rng.normal(size=(rows, channels)).astype(np.float16)
    update = rng.normal(size=(rows, width)).astype(np.float16)
    scale = rng.normal(0.0, 0.2, size=channels).astype(np.float16)
    down = rng.normal(0.0, 0.2, size=(rank, channels)).astype(np.float16)
    up = rng.normal(0.0, 0.2, size=(channels, rank)).astype(np.float16)
    inject = rng.normal(0.0, 0.2, size=(groups, channels)).astype(np.float16)

    def sigmoid(x):
        return 1.0 / (1.0 + np.exp(-x.astype(np.float32)))

    grouped = residual.astype(np.float32).reshape(rows, groups, width)
    normalized = grouped / np.sqrt(np.mean(grouped**2, axis=-1, keepdims=True) + 1e-6)
    normalized = (
        normalized.reshape(rows, channels) * (1.0 + scale.astype(np.float32))
    ).astype(np.float16)
    low_rank = (normalized @ down.T) / np.float16(groups)
    low_rank = (low_rank * sigmoid(low_rank)).astype(np.float16)
    gates = sigmoid(low_rank @ up.T).astype(np.float16)
    expected_mix = (gates * normalized).reshape(rows, groups, width).mean(axis=1)
    injection = 2.0 * sigmoid((normalized @ inject.T) / np.float16(groups)).astype(
        np.float16
    )
    expected_residual = residual + (injection[:, :, None] * update[:, None, :]).reshape(
        rows, channels
    )

    device = "cuda:0"
    weights = {
        name: wp.array(value, device=device)
        for name, value in {
            "hc_norm.weight": scale,
            "input_mix_weight_down.weight": down,
            "input_mix_weight_up.weight": up,
            "block_inject_weight.weight": inject,
        }.items()
    }
    residual_gpu = wp.array(residual, device=device)
    mixer = Qwen4GatedResidual(residual_gpu, weights, "", groups=groups, epsilon=1e-6)
    np.testing.assert_allclose(mixer.mix().numpy(), expected_mix, atol=8e-4, rtol=2e-3)
    mixer.inject(wp.array(update, device=device), residual_gpu)
    np.testing.assert_allclose(
        residual_gpu.numpy(), expected_residual, atol=2e-3, rtol=2e-3
    )
