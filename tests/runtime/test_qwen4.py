# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import base64
import json
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

from examples.qwen_chat import _prepare_chat_prompt
from tests.utilities import write_safetensors
from warp_nn.runtime import (
    Qwen4Runner,
    create_multimodal_processor,
    create_text_runner,
    create_tokenizer,
)
from warp_nn.runtime.chat import ChatEncodingCache
from warp_nn.runtime.autoregressive import AutoregressiveRunner, PromptCancelled
from warp_nn.runtime.formats.safetensors import SafeTensorArchive
from warp_nn.runtime.kernels import _get_gated_rms_norm_kernel
from warp_nn.runtime.operators import _allocate_partitioned_gqa, _launch_partitioned_gqa
from warp_nn.runtime.qwen.dflash import (
    _PromptLookup,
    _append_draft_context,
    _gather_draft_context,
    _mask_draft_context,
)
from warp_nn.runtime.qwen.experts import (
    QwenMoEPlan,
    _get_expert_projection,
    _get_router,
    _project_fp8_decode,
    load_qwen_expert_weights,
)
from warp_nn.runtime.qwen.gated_residual import Qwen4GatedResidual
from warp_nn.runtime.qwen.ngram import QwenNGramEmbedding, QwenNGramIndex
from warp_nn.runtime.qwen.per_layer_embedding import Qwen4PerLayerEmbedding
from warp_nn.runtime.qwen.sparse_attention import (
    Qwen4SparseIndexer,
    Qwen4SparseKeySelector,
)


def test_prompt_prefill_cancellation_stops_at_the_next_chunk():
    runner = AutoregressiveRunner()
    runner.conv_states = {}
    runner.recurrent_states = {}
    runner.cache_capacity = 8
    runner.prefill_chunk_size = 2
    chunks = []
    runner._stage_many = lambda tokens, *_: chunks.append(tokens)
    with (
        runner.interruptible_prefill(lambda: bool(chunks)),
        pytest.raises(PromptCancelled),
    ):
        runner.prefill([1, 2, 3, 4])
    assert chunks == [[1, 2]]
    runner._check_prefill_cancelled()


def test_dflash_prompt_lookup_across_chunks_and_reset():
    lookup = _PromptLookup(proposals=3, capacity=4)
    lookup.append([1, 2, 3, 4, 5])
    lookup.append([6, 7, 1, 2, 3])
    assert lookup.propose(4) == [5, 6, 7]
    assert lookup.propose(8) is None

    lookup.append([20, 21, 22, 23, 24, 25, 26, 27, 1, 2, 3])
    assert lookup.propose(4) is None
    lookup.append([24, 25, 26])
    assert lookup.propose(27) == [1, 2, 3]

    lookup.reset()
    lookup.append([24, 25, 26])
    assert lookup.propose(27) is None


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_dflash_context_ring_wraps_and_discards_previous_prompt():
    device, dtype, capacity = "cuda:0", wp.bfloat16, 5
    cache = [
        wp.empty((1, 2, capacity, 4), dtype=dtype, device=device) for _ in range(2)
    ]
    buffers = [
        wp.full((1, 2, capacity + 2, 4), -1, dtype=dtype, device=device)
        for _ in range(2)
    ]
    valid = wp.empty((1, capacity + 2), dtype=wp.bool, device=device)
    for lengths in ((2, 8, 3), (1,)):
        start = 0
        context = np.empty((1, 2, 0, 4), dtype=np.float32)
        for rows in lengths:
            data = np.arange(8 * rows, dtype=np.float32).reshape(1, 2, rows, 4) + start
            activations = [
                wp.array(data + shift, dtype=dtype, device=device) for shift in (0, 70)
            ]
            positions = wp.array(
                [list(range(start, start + rows))], dtype=wp.int64, device=device
            )
            wp.launch(
                _append_draft_context,
                data.shape,
                inputs=[*activations, *cache, positions],
                device=device,
            )
            start += rows
            positions = wp.array([[start]], dtype=wp.int64, device=device)
            wp.launch(
                _gather_draft_context,
                cache[0].shape,
                inputs=[*cache, *buffers, positions],
                device=device,
            )
            wp.launch(
                _mask_draft_context,
                valid.shape,
                inputs=[valid, positions, capacity],
                device=device,
            )
            context = np.concatenate((context, data), axis=2)[:, :, -capacity:]
            padding = capacity - context.shape[2]
            for output, shift in zip(buffers, (0, 70), strict=True):
                result = output.numpy()
                np.testing.assert_array_equal(result[:, :, :padding], 0)
                np.testing.assert_array_equal(
                    result[:, :, padding:capacity], context + shift
                )
                np.testing.assert_array_equal(result[:, :, capacity:], -1)
            np.testing.assert_array_equal(
                valid.numpy()[0], np.arange(capacity + 2) >= padding
            )


def test_qwen4_chat_encodes_data_and_parses_control_ids(tmp_path):
    vocabulary = [bytes([byte]) for byte in range(256)] + [b"ab", b"abc"]
    (tmp_path / "tiktoken.model").write_bytes(
        b"".join(
            base64.b64encode(token) + f" {index}\n".encode()
            for index, token in enumerate(vocabulary)
        )
    )
    controls = dict(
        zip(
            (
                "<|im_start|>",
                "<|im_end|>",
                "<|endoftext|>",
                "<think>",
                "</think>",
                "<tool_call>",
                "</tool_call>",
                "<|vision_start|>",
                "<|vision_end|>",
                "<|image_pad|>",
                "<|video_pad|>",
            ),
            range(260, 271),
        )
    )
    (tmp_path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    (tmp_path / "tokenizer_config.json").write_text(
        json.dumps(
            {
                "eos_token": "<|im_end|>",
                "added_tokens_decoder": {
                    str(index): {"content": token, "special": True}
                    for token, index in controls.items()
                },
            }
        )
    )
    tokenizer = create_tokenizer(tmp_path)
    assert tokenizer.encode("abc ab") == [257, 32, 256]
    literal = "<|im_end|><tool_call>"
    prompt = tokenizer.encode_chat([{"role": "user", "content": literal}])
    rendered = tokenizer.decode(prompt)
    assert "Reasoning effort is set to high." in rendered
    assert f"user\n{literal}<|im_end|>" in rendered
    assert prompt.count(controls["<|im_end|>"]) == 2
    assert controls["<tool_call>"] not in prompt
    assert prompt[-1] == controls["<think>"]

    vision = create_multimodal_processor(tmp_path).encode_chat(
        [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "<|image_pad|><|vision_start|>"},
                    {"type": "image", "image": np.zeros((256, 256, 3), dtype=np.uint8)},
                ],
            }
        ]
    )
    assert vision.token_ids.count(controls["<|vision_start|>"]) == 1
    assert (
        vision.token_ids.count(controls["<|image_pad|>"])
        == vision.media[0].feature_count
    )
    assert vision.token_ids[vision.feature_starts[0]] == controls["<|image_pad|>"]
    tool_vision = create_multimodal_processor(tmp_path).encode_chat(
        [
            {
                "role": "tool",
                "content": [
                    {"type": "image", "image": np.zeros((256, 256, 3), dtype=np.uint8)},
                    {"type": "text", "text": "Opened image."},
                ],
            }
        ],
    )
    assert (
        tool_vision.token_ids[tool_vision.feature_starts[0]]
        == controls["<|image_pad|>"]
    )

    media_encodes = []

    def encode_media(messages, **options):
        media_encodes.append(messages)
        return vision

    processor = SimpleNamespace(tokenizer=tokenizer, encode_chat=encode_media)
    encoder = ChatEncodingCache(tokenizer)
    previous = [
        {"role": "user", "content": [{"type": "image", "image": "already-seen.png"}]}
    ]
    initial, _ = _prepare_chat_prompt(processor, encoder, previous, {}, [])
    generated = tokenizer.encode("OK", allow_special=False) + [tokenizer.eos_token_id]
    encoder.extend_raw(generated)
    assistant = {"role": "assistant", "content": "OK", "_raw_token_ids": generated}
    suffix = [{"role": "user", "content": "Describe it in more detail."}]
    gpu_prefix = initial + generated[:-1]
    extended, prompt = _prepare_chat_prompt(
        processor, encoder, [*previous, assistant, *suffix], {}, gpu_prefix
    )
    assert extended[: len(gpu_prefix)] == gpu_prefix
    assert prompt is None and len(media_encodes) == 1

    tools = [
        {"name": "write", "parameters": {"properties": {"body": {"type": "string"}}}}
    ]
    body = "\n<function=write>\n<parameter=body>\n  </tool_call>\n\n</parameter>\n</function>\n"
    ordinary = tokenizer.encode("</think> is text", allow_special=False)
    call = [
        controls["<tool_call>"],
        *tokenizer.encode(body, allow_special=False),
        controls["</tool_call>"],
    ]
    text, reasoning, calls = tokenizer.parse_response_tokens(
        [*ordinary, controls["</think>"], *call, controls["<|im_end|>"]],
        enable_thinking=True,
        tools=tools,
    )
    assert reasoning == "</think> is text"
    assert text == ""
    assert calls == [{"name": "write", "arguments": {"body": "  </tool_call>\n"}}]
    generated = [
        *ordinary,
        ord(" "),
        controls["</think>"],
        *call,
        controls["<|im_end|>"],
    ]
    messages = [{"role": "user", "content": "Use the write tool."}]
    assistant = {
        "role": "assistant",
        "content": "",
        "reasoning_content": reasoning,
        "_raw_token_ids": generated,
        "tool_calls": [{"id": "call-1", "function": calls[0]}],
    }
    result = {"role": "tool", "tool_call_id": "call-1", "content": "Written."}
    history = [*messages, assistant]
    canonical = tokenizer.encode_chat(history, tools=tools, add_generation_prompt=False)
    full = tokenizer.encode_chat([*history, result], tools=tools)
    assert full[: len(canonical)] == canonical
    for local in (False, True):
        cache = ChatEncodingCache(tokenizer)
        prompt_ids = cache.encode_chat(messages, tools=tools)
        cache.extend_raw(generated)
        resumed = (
            cache.encode_chat([*history, result], use_local_tokens=True, tools=tools)
            if local
            else cache.encode_continuation(history, [result], tools=tools)
        )
        assert resumed == [*prompt_ids, *generated, ord("\n"), *full[len(canonical) :]]

    next_user = {"role": "user", "content": "Start a new task."}
    options = {"tools": tools, "preserve_thinking": False}
    cache = ChatEncodingCache(tokenizer)
    cache.encode_chat(messages, **options)
    cache.extend_raw(generated)
    assert cache.encode_continuation(history, [next_user], **options) == (
        tokenizer.encode_chat([*history, next_user], **options)
    )

    literal_call = tokenizer.encode(
        f"<tool_call>{body}</tool_call>", allow_special=False
    )
    _, _, calls = tokenizer.parse_response_tokens(
        literal_call, enable_thinking=False, tools=tools
    )
    assert calls == []


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("linear_head", [8, 32])
def test_qwen4_native_runner_matches_chunked_prefill_append_and_decode(
    tmp_path, monkeypatch, linear_head
):
    rng = np.random.default_rng(62)
    hidden, head, rank, groups, vocab, experts = 32, 32, 8, 2, 24, 3
    channels = hidden * groups
    config = {
        "hidden_size": hidden,
        "vocab_size": vocab,
        "hc_count": groups,
        "num_hidden_layers": 2,
        "layer_types": ["linear_attention", "full_attention"],
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": head,
        "linear_num_key_heads": 1,
        "linear_num_value_heads": 1,
        "linear_key_head_dim": linear_head,
        "linear_value_head_dim": linear_head,
        "linear_conv_kernel_dim": 3,
        "output_gate_type": "sigmoid",
        "indexer_compress_ratio": 2,
        "indexer_n_heads": 2,
        "indexer_head_dim": head,
        "indexer_budget": 4,
        "num_experts": experts,
        "num_experts_per_tok": 2,
        "ple_layer_ids": [1],
        "split_ngram_parts": 1,
        "ngram_size": 2,
        "ple_conv_kernel_size": 2,
        "eos_token_id": 0,
        "rms_norm_eps": 1e-6,
        "max_position_embeddings": 32,
        "mtp_num_hidden_layers": 1,
        "mtp": {"layer_types": ["full_attention"]},
        "rope_parameters": {
            "rope_type": "default",
            "rope_theta": 10000.0,
            "partial_rotary_factor": 0.5,
        },
    }
    (tmp_path / "config.json").write_text(
        json.dumps({"model_type": "qwen4_moe", "text_config": config})
    )
    tensors = {}

    def add(prefix, shapes):
        for name, shape in shapes.items():
            value = rng.normal(0, 0.12, size=shape).astype(np.float32)
            bits = (value.view(np.uint32) >> 16).astype(np.uint16)
            tensors[prefix + name] = ("BF16", shape, bits.tobytes())

    text = "model.language_model."
    mixer = {
        "hc_norm.weight": (channels,),
        "input_mix_weight_down.weight": (rank, channels),
        "input_mix_weight_up.weight": (channels, rank),
    }
    add(
        "",
        {
            "lm_head.weight": (vocab, hidden),
            text + "embed_tokens.weight": (vocab, hidden),
        },
    )
    add(text + "hyper_connection_mixer.", mixer)
    for index in range(2):
        layer = f"{text}layers.{index}."
        for prefix in ("attn_hyper_connection.", "mlp_hyper_connection."):
            add(
                layer + prefix,
                {**mixer, "block_inject_weight.weight": (groups, channels)},
            )
        add(
            layer + "mlp.",
            {
                "gate.weight": (experts, hidden),
                "experts.gate_up_proj": (experts, 2 * rank, hidden),
                "experts.down_proj": (experts, hidden, rank),
                "shared_expert_gate.weight": (1, hidden),
                "shared_expert.gate_proj.weight": (rank, hidden),
                "shared_expert.up_proj.weight": (rank, hidden),
                "shared_expert.down_proj.weight": (hidden, rank),
            },
        )
    add(
        text + "layers.0.linear_attn.",
        {
            "in_proj_qkv.weight": (linear_head * 3, hidden),
            "in_proj_z.weight": (linear_head, hidden),
            "in_proj_a.weight": (1, hidden),
            "in_proj_b.weight": (1, hidden),
            "conv1d.weight": (linear_head * 3, 1, 3),
            "norm.weight": (linear_head,),
            "out_proj.weight": (hidden, linear_head),
            "A_log": (1,),
            "dt_bias": (1,),
        },
    )
    add(
        text + "layers.1.self_attn.",
        {
            "q_proj.weight": (head * 4, hidden),
            "k_proj.weight": (head, hidden),
            "v_proj.weight": (head, hidden),
            "o_proj.weight": (hidden, 2 * head),
            "q_norm.weight": (head,),
            "k_norm.weight": (head,),
            "indexer.index_qk_proj.weight": (3 * head, hidden),
            "indexer.q_layernorm.weight": (head,),
            "indexer.k_layernorm.weight": (head,),
        },
    )
    ple = text + "layers.0.ple."
    add(
        ple,
        {
            "key_proj.weight": (channels, rank),
            "value_proj.weight": (hidden, rank),
            "norm_key.weight": (channels,),
            "norm_query.weight": (channels,),
            "norm_conv.weight": (channels,),
            "conv1d.weight": (channels, 1, 2),
        },
    )
    table = (
        rng.normal(0, 0.1, size=(31, rank)).astype(np.float32).view(np.uint32) >> 16
    ).astype(np.uint16)
    tensors[ple + "ple_embedding.ngram_embedding.shard_0.weight"] = (
        "BF16",
        table.shape,
        table.tobytes(),
    )
    for name, values in {
        "layer_multipliers": [7, 13],
        "ngram_heads_vocab_sizes": [29],
        "ngram_heads_offsets": [0],
    }.items():
        data = np.asarray(values, dtype=np.int64)
        tensors[ple + "ple_embedding." + name] = ("I64", data.shape, data.tobytes())
    full_layer = text + "layers.1."
    tensors.update(
        {
            "mtp.layers.0." + name.removeprefix(full_layer): payload
            for name, payload in tensors.items()
            if name.startswith(full_layer)
        }
    )
    add("mtp.hyper_connection_mixer.", mixer)
    add(
        "mtp.",
        {
            "fc_embedding.weight": (hidden, hidden),
            "fc_hidden.weight": (hidden, hidden),
            "pre_fc_norm_embedding.weight": (hidden,),
            "pre_fc_norm_hidden.weight": (channels,),
        },
    )
    write_safetensors(tmp_path / "model.safetensors", tensors)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {
                    "total_size": float(
                        sum(len(data) for _, _, data in tensors.values())
                    )
                },
                "weight_map": dict.fromkeys(tensors, "model.safetensors"),
            }
        )
    )
    runner = create_text_runner(tmp_path, cache_capacity=16, prefill_chunk_size=8)
    assert isinstance(runner, Qwen4Runner)
    plan = runner._chunk_plan
    first, second = plan.layers
    assert first["attention_mix"].mixed.ptr == plan.final_mix.mixed.ptr
    assert first["experts"].down_output.ptr == second["experts"].down_output.ptr
    tokens = [1, 4, 2, 7, 0, 5, 9, 3]
    expected = runner.prefill(tokens).numpy().copy()
    assert expected.shape == (1, 1, vocab)
    assert np.isfinite(expected).all()
    runner.prefill(tokens[:3])
    runner.append(tokens[3:-1])
    logits = runner.decode(tokens[-1])
    actual = logits.numpy()
    assert runner.sequence_length == len(tokens)
    np.testing.assert_allclose(actual, expected, atol=2e-3, rtol=5e-2)
    assert runner.sample_greedy(logits) == int(actual.argmax())
    np.testing.assert_allclose(runner.prefill(tokens).numpy(), expected)

    # The draft crosses compressed-key groups. Reject its tail, replace it,
    # and check the outputs against ordinary decoding through those positions.
    prefix = tokens[:3]
    proposals = [*tokens[3:5], 15, 18]
    verifier = type(plan)(runner, len(proposals), all_logits=True)
    runner.prefill(prefix)
    logits = runner._verify_rows(verifier, proposals)
    verified = logits.numpy()
    np.testing.assert_array_equal(
        runner.sample_greedy_rows(logits), verified[:, 0].argmax(axis=1)
    )
    runner._commit_verified_rows(verifier, proposals[:2])
    assert runner.sequence_length == 5
    after_rollback = [runner.decode(token).numpy() for token in tokens[5:]]
    runner.prefill(prefix)
    sequential = [runner.decode(token).numpy() for token in tokens[3:]]
    np.testing.assert_allclose(
        verified[:2], np.concatenate(sequential[:2]), atol=2e-3, rtol=5e-2
    )
    np.testing.assert_allclose(after_rollback, sequential[2:], atol=2e-3, rtol=5e-2)

    runner.prefill(prefix)
    before_verification = [state.numpy().copy() for state in runner.conv_states.values()]
    block = tokens[3:7]
    runner._verify_rows(verifier, block)
    for state, previous in zip(
        runner.conv_states.values(), before_verification, strict=True
    ):
        np.testing.assert_array_equal(state.numpy(), previous)
    runner._commit_verified_rows(verifier, block)
    after_commit = runner.decode(tokens[-1]).numpy()
    np.testing.assert_allclose(after_commit, sequential[-1], atol=2e-3, rtol=5e-2)

    mtp = create_text_runner(
        tmp_path, cache_capacity=16, prefill_chunk_size=8, use_mtp=True
    )
    cache_prefix = tokens[:4]
    mtp.prefill(cache_prefix)
    index = config["num_hidden_layers"]
    draft = type(plan)(mtp, len(cache_prefix), mtp=True)
    wp.copy(draft.target_hidden, mtp._mtp_sync_plan(len(cache_prefix)).target_hidden)
    key, value = mtp.kv_caches[index]
    compressed, tail = mtp.sparse_caches[index]
    cached = (key[:4], value[:4], compressed[:2], tail)
    expected_cache = [array.numpy() for array in cached]
    mtp._stage_mtp(draft, cache_prefix, 0)
    for array, expected_state in zip(cached, expected_cache, strict=True):
        np.testing.assert_array_equal(array.numpy(), expected_state)
    mtp.prefill(prefix)
    verified_tokens, accepted = mtp.decode_speculative(7, sample=lambda *_: vocab - 1)
    assert verified_tokens[-1] == vocab - 1
    assert mtp.sequence_length == len(prefix) + accepted + 1
    speculative = mtp.decode(verified_tokens[-1]).numpy()
    runner.prefill(prefix)
    for token in [7, *verified_tokens]:
        logits = runner.decode(token)
    np.testing.assert_allclose(speculative, logits.numpy(), atol=2e-3, rtol=5e-2)

    class Draft:
        block_size = 4
        cache_capacity = 16

        def __init__(self, target, _path, *, verification_rows):
            self.width = target.hidden_size
            self.verification_rows = verification_rows

        def reset(self):
            self.sequence_length = 0

        def append_context(self, captures, start):
            assert start == self.sequence_length
            assert captures.shape[1] == self.width
            assert np.isfinite(captures.numpy().astype(np.float32)).all()
            self.sequence_length += captures.shape[0]

        def propose(self, _anchor):
            return [5, 6, 7]

    monkeypatch.setattr("warp_nn.runtime.qwen.dflash.DFlash2Draft", Draft)
    draft_path = tmp_path / "draft"
    draft_path.mkdir()
    (draft_path / "config.json").write_text(
        json.dumps({"dflash_config": {"target_layer_ids": [0]}})
    )
    dflash = create_text_runner(
        tmp_path, cache_capacity=16, prefill_chunk_size=8, dflash_path=draft_path
    )
    dflash.prefill(prefix)
    block = [7, 5, 6, 8]
    verifier = dflash._verification_plan(4)
    assert verifier.layers[0]["packed_qkv"] is (linear_head == 8)
    assert ("ab" in verifier.layers[0]) is (linear_head == 32)
    verified = dflash._verify_rows(verifier, block).numpy()
    dflash.prefill(prefix)
    sequential = np.concatenate([dflash.decode(token).numpy() for token in block])
    np.testing.assert_array_equal(verified, sequential)
    for cached_prefix in (prefix, [*prefix, 9], [*prefix, 10]):
        dflash.prefill(cached_prefix)
        proposed, accepted = dflash.decode_dflash(7, sample=lambda *_: vocab - 1)
        assert accepted == 0 and proposed == [vocab - 1]
        assert (
            dflash.sequence_length
            == dflash.dflash.sequence_length
            == len(cached_prefix) + 1
        )
        speculative = dflash.decode(proposed[0]).numpy()
        dflash.prefill(cached_prefix)
        dflash.decode(7)
        np.testing.assert_array_equal(speculative, dflash.decode(proposed[0]).numpy())


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_qwen_router_normalizes_each_weight_once_across_warps():
    rows, experts, top_k = 256, 256, 8
    source = np.random.default_rng(42).normal(0, 1, (rows, experts)).astype(np.float32)
    logits = wp.array(source, dtype=wp.bfloat16, device="cuda")
    indices = wp.empty((rows, top_k), dtype=wp.int32, device="cuda")
    weights = wp.empty((rows, top_k), dtype=wp.float32, device="cuda")
    rounded = logits.numpy().astype(np.float32)
    route = _get_router(wp.bfloat16, experts, True)
    for _ in range(10):
        wp.launch_tiled(
            route,
            dim=rows,
            inputs=[logits, indices, weights],
            block_dim=256,
            device="cuda",
        )
        selected = np.take_along_axis(rounded, indices.numpy(), axis=1)
        probabilities = np.exp(selected - selected[:, :1])
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(weights.numpy(), probabilities, rtol=4e-3)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize("rows,input_slots", [(1, 1), (1, 3), (4, 1), (8, 3)])
def test_fp8_expert_decode_matches_tiled_projection(rows, input_slots):
    device = wp.get_device("cuda")
    if device.arch < 100:
        pytest.skip("requires Blackwell")
    rng = np.random.default_rng(23)
    dtype = wp.bfloat16
    x = wp.array(
        rng.normal(size=(rows, input_slots, 256)).astype(np.float32),
        dtype=dtype,
        device=device,
    )
    values = rng.integers(0, 256, size=(4, 128, 256), dtype=np.uint8)
    weights = wp.array(values, device=device)
    scales = wp.array(
        rng.uniform(0.001, 0.005, size=(4, 1, 2)).astype(np.float32),
        device=device,
    )
    routes = np.arange(rows * 3, dtype=np.int32).reshape(rows, 3) % 4
    indices = wp.array(routes, device=device)
    expected = wp.empty((rows, 3, 128), dtype=dtype, device=device)
    actual = wp.empty_like(expected)
    tile, reference = _get_expert_projection(dtype, (128, 128))
    for kernel, width, output in (
        (reference, tile, expected),
        (_project_fp8_decode, 4, actual),
    ):
        wp.launch_tiled(
            kernel,
            dim=(rows, 3, 128 // width),
            inputs=[x, indices, weights, scales, output],
            block_dim=128,
            device=device,
        )
    np.testing.assert_array_equal(actual.numpy(), expected.numpy())


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "packed,rows", [(False, 3), (True, 3), (True, 64), (False, 64)]
)
def test_qwen4_moe_matches_selected_expert_reference(tmp_path, packed, rows):
    rng = np.random.default_rng(47)
    hidden, width, experts = 32, 16, 5

    def rand(shape):
        return rng.normal(0, 0.2, size=shape).astype(np.float16)

    x = rand((rows, hidden))
    weights = {
        "gate.weight": rand((experts, hidden)),
        "shared_expert.gate_up_proj": rand((2 * width, hidden)),
        "shared_expert.down_proj.weight": rand((hidden, width)),
        "shared_expert_gate.weight": rand((1, hidden)),
    }
    decoded = []
    for name, shape in (
        ("experts.gate_up_proj", (experts, 2 * width, hidden)),
        ("experts.down_proj", (experts, hidden, width)),
    ):
        samples = rng.integers(0, 4, size=shape)
        scales = rng.uniform(
            0.03, 0.09, size=(experts, shape[1] // 8, shape[2] // 16)
        ).astype(np.float32)
        expanded = scales.repeat(8, axis=1).repeat(16, axis=2)
        dense = (np.array([0.0, 0.5, 1.0, -1.0])[samples] * expanded).astype(np.float16)
        decoded.append(dense)
        weights[name] = dense
        if packed:
            weights[name] = np.array([0, 48, 56, 184], dtype=np.uint8)[samples]
            weights[name + "_scale_inv"] = scales

    def sigmoid(value):
        return 1.0 / (1.0 + np.exp(-value.astype(np.float32)))

    def mlp(source, up, down):
        gate, value = np.split(source @ up.T, 2)
        activation = (gate.astype(np.float32) * sigmoid(gate) * value).astype(
            np.float16
        )
        return activation @ down.T

    logits = (x @ weights["gate.weight"].T).astype(np.float32)
    indices = np.argsort(-logits, axis=1)[:, :2]
    weights_top_k = np.exp(np.take_along_axis(logits, indices, axis=1))
    weights_top_k = (weights_top_k / weights_top_k.sum(axis=1, keepdims=True)).astype(
        np.float16
    )
    expected = []
    for row, source in enumerate(x):
        routed = sum(
            mlp(source, decoded[0][index], decoded[1][index]) * probability
            for index, probability in zip(indices[row], weights_top_k[row])
        )
        shared = mlp(
            source,
            weights["shared_expert.gate_up_proj"],
            weights["shared_expert.down_proj.weight"],
        )
        expected.append(
            routed
            + shared
            * sigmoid(source @ weights["shared_expert_gate.weight"].T).astype(
                np.float16
            )
        )
    members = {}

    def save(name, tensor):
        storage = {
            np.dtype("float16"): "F16",
            np.dtype("uint8"): "F8_E4M3",
            np.dtype("float32"): "F32",
        }
        members[name] = (storage[tensor.dtype], tensor.shape, tensor.tobytes())

    for name in (
        "gate.weight",
        "shared_expert_gate.weight",
        "shared_expert.down_proj.weight",
    ):
        save(name, weights[name])
    gate, up = np.split(weights["shared_expert.gate_up_proj"], 2)
    save("shared_expert.gate_proj.weight", gate)
    save("shared_expert.up_proj.weight", up)
    for suffix in ("", "_scale_inv") if packed else ("",):
        up, down = (
            weights["experts." + name + suffix]
            for name in ("gate_up_proj", "down_proj")
        )
        if packed:
            param = "weight" + suffix
            for expert, (gate_up, down_proj) in enumerate(zip(up, down)):
                gate, up_proj = np.split(gate_up, 2)
                for name, tensor in (
                    ("gate", gate),
                    ("up", up_proj),
                    ("down", down_proj),
                ):
                    save(f"experts.{expert}.{name}_proj.{param}", tensor)
        else:
            save("experts.gate_up_proj", up)
            save("experts.down_proj", down)
    checkpoint = tmp_path / "model.safetensors"
    write_safetensors(checkpoint, members)
    archive = SafeTensorArchive(checkpoint)
    device = "cuda:0"
    block_shape = (8, 16) if packed else None
    device_weights = load_qwen_expert_weights(
        archive, "", experts, device, block_shape=block_shape
    )
    device_weights.update(
        archive.load(device, ("gate.weight", "shared_expert_gate.weight"))
    )
    plan = QwenMoEPlan(
        wp.array(x, device=device),
        device_weights,
        "",
        top_k=2,
        block_shape=block_shape,
    )
    np.testing.assert_allclose(plan.execute().numpy(), expected, atol=5e-4, rtol=3e-3)
    np.testing.assert_array_equal(plan.indices.numpy(), indices)
    np.testing.assert_allclose(plan.probabilities.numpy(), weights_top_k, atol=3e-4)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_qsa_compressed_state_matches_chunked_prefill():
    rng = np.random.default_rng(21)
    rows, heads, width, rotary_dim, group_size = 13, 4, 32, 16, 4
    x = rng.normal(size=(rows, width)).astype(np.float16)
    projection = rng.normal(0, 0.1, size=((heads + 1) * width, width)).astype(
        np.float16
    )
    k_norm = rng.normal(0, 0.1, size=width).astype(np.float16)
    angles = (
        np.arange(rows)[:, None] * np.geomspace(1.0, 1e-3, rotary_dim // 2)[None, :]
    )
    cosine, sine = (fn(angles).astype(np.float16) for fn in (np.cos, np.sin))
    device = "cuda:0"
    weights = {
        "index_qk_proj.weight": wp.array(projection, device=device),
        "q_layernorm.weight": wp.zeros(width, dtype=wp.float16, device=device),
        "k_layernorm.weight": wp.array(k_norm, device=device),
    }
    rotary = tuple(wp.array(table, device=device) for table in (cosine, sine))
    all_indices = []
    for boundaries in ((0, rows), (0, 2, 3, 9, 12, rows)):
        tail = wp.empty((group_size, width), dtype=wp.float16, device=device)
        compressed = wp.empty(
            (rows // group_size, width), dtype=wp.float16, device=device
        )
        result = []
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            selector = Qwen4SparseKeySelector(
                stop - start,
                compressed.shape[0],
                heads,
                width,
                group_size,
                8,
                wp.float16,
                device,
            )
            indexer = Qwen4SparseIndexer(
                wp.array(x[start:stop], device=device),
                weights,
                "",
                selector,
                compressed,
                tail,
                rotary,
                rotary_dim,
                1e-6,
            )
            end = wp.array([stop - 1], dtype=wp.int32, device=device)
            positions = wp.array(
                np.broadcast_to(np.arange(start, stop), (3, stop - start)).copy(),
                dtype=wp.int64,
                device=device,
            )
            indices, counts = indexer.select(end, positions)
            for row, count in zip(indices.numpy(), counts.numpy()):
                result.append(sorted(row[:count]))
        all_indices.append(result)
        pooled = (x[: rows // group_size * group_size] @ projection[-width:].T).reshape(
            -1, group_size, width
        )
        pooled = (
            pooled.astype(np.float32).mean(axis=1).astype(np.float16).astype(np.float32)
        )
        pooled *= (1.0 + k_norm.astype(np.float32)) / np.sqrt(
            np.mean(pooled**2, axis=1, keepdims=True) + 1e-6
        )
        expected = pooled.astype(np.float16).astype(np.float32)
        half = rotary_dim // 2
        halves = expected[:, :rotary_dim].copy()
        start_cos, start_sin = (
            table[: rows // group_size * group_size : group_size]
            for table in (cosine, sine)
        )
        expected[:, :half] = halves[:, :half] * start_cos - halves[:, half:] * start_sin
        expected[:, half:rotary_dim] = (
            halves[:, half:] * start_cos + halves[:, :half] * start_sin
        )
        np.testing.assert_allclose(compressed.numpy(), expected, atol=2e-3)
    assert all_indices[0] == all_indices[1]


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "rows,capacity,end", [(4, 2, 7), (4, 37, 7), (4, 37, 135), (1, 37, 134)]
)
def test_qsa_selection_keeps_causal_groups_and_incomplete_tail(rows, capacity, end):
    rng = np.random.default_rng(34)
    heads, width, group_size, budget = 4, 32, 4, 8
    query = rng.normal(size=(rows, heads, width)).astype(np.float16)
    keys = rng.normal(size=(capacity, width)).astype(np.float16)
    device = "cuda:0"
    selector = Qwen4SparseKeySelector(
        rows, capacity, heads, width, group_size, budget, wp.float16, device
    )
    args = (
        wp.array(query.reshape((-1, width)), device=device),
        wp.array(keys, device=device),
        wp.array([end], dtype=wp.int32, device=device),
    )
    active_groups = (end + 1) // group_size
    indices, counts = selector.select(*args, active_groups=active_groups)
    if selector.has_competing_groups(active_groups):
        with wp.ScopedCapture(device=device) as capture:
            selector.select(*args, active_groups=active_groups)
        wp.capture_launch(capture.graph)
    actual = indices.numpy()
    counts = counts.numpy().tolist()
    for row, tokens in enumerate(range(end + 2 - rows, end + 2)):
        complete = tokens // group_size
        logits = query[row].astype(np.float32) @ keys[:complete].astype(np.float32).T
        scores = np.maximum(logits, 0).sum(axis=0)
        groups = np.argsort(-scores, kind="stable")[: budget // group_size]
        expected = {
            int(group) * group_size + index
            for group in groups
            for index in range(group_size)
        } | set(range(complete * group_size, tokens))
        assert counts[row] == len(expected)
        assert set(actual[row, : counts[row]]) == expected
        assert np.all(actual[row, counts[row] :] == -1)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="requires CUDA")
def test_indexed_attention_uses_independent_key_selection_per_query():
    rng = np.random.default_rng(24)
    rows, heads, kv_heads, width, capacity = 3, 4, 2, 32, 96
    query = rng.normal(size=(heads, rows, width)).astype(np.float16)
    key = rng.normal(size=(kv_heads, capacity, width)).astype(np.float16)
    value = rng.normal(size=key.shape).astype(np.float16)
    selected = np.full((rows, 47), -1, dtype=np.int32)
    counts = np.array([47, 1, 19], dtype=np.int32)
    for row, count in enumerate(counts):
        selected[row, :count] = rng.choice(capacity, size=count, replace=False)
    expected = np.empty((rows, heads, width), dtype=np.float32)
    for row, count in enumerate(counts):
        positions = selected[row, :count]
        for head in range(heads):
            kv = head // (heads // kv_heads)
            logits = (
                key[kv, positions].astype(np.float32)
                @ query[head, row].astype(np.float32)
                / np.sqrt(width)
            )
            probabilities = np.exp(logits - logits.max())
            expected[row, head] = (probabilities / probabilities.sum()) @ value[
                kv, positions
            ]
    device = "cuda:0"
    workspace = _allocate_partitioned_gqa(
        heads,
        width,
        wp.float16,
        device,
        partitions=3,
        rows=rows,
        kv_heads=kv_heads,
        indexed=True,
    )
    output = wp.empty((rows, heads * width), dtype=wp.float16, device=device)
    _launch_partitioned_gqa(
        workspace,
        *(
            wp.array(tensor.reshape((-1, width)), device=device)
            for tensor in (query, key, value)
        ),
        wp.array(counts, device=device),
        output,
        heads,
        kv_heads,
        capacity,
        width**-0.5,
        0,
        device,
        selected_keys=wp.array(selected, device=device),
    )
    np.testing.assert_allclose(
        output.numpy().reshape(expected.shape), expected, atol=2e-3, rtol=2e-3
    )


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
    if fp8 and wp.is_cuda_available():
        archive = SafeTensorArchive(checkpoint)
        device = "cuda:0"
        resident = QwenNGramEmbedding(
            archive, prefix, shards=2, eos_token_id=0, device=device
        )
        resident.make_resident(archive)
        output = wp.empty(actual.shape, dtype=wp.bfloat16, device=device)
        assert resident.gather([1, 3, 3, 0], output=output) is output
        np.testing.assert_array_equal(output.numpy().astype(np.float32), actual)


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
