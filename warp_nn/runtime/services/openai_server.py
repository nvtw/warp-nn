# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Minimal dependency-free OpenAI Chat Completions server."""

from __future__ import annotations

import base64
import codecs
import copy
import json
import struct
import threading
import time
import uuid
import zlib
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlsplit

import numpy as np

from warp_nn.runtime.chat import (
    ChatEncodingCache,
    Runner,
    Tokenizer,
    TokenGeneration,
    is_eos_token,
    split_reasoning,
    split_tool_prefix,
)
from warp_nn.runtime.formats.image import decode_photo_rgb8, decode_png_rgb8
from warp_nn.runtime.services.agent_context import compact_messages, compaction_limit
from warp_nn.runtime.services.batching import (
    BatchRequest,
    ContinuousBatchScheduler,
    SchedulerOverloadedError,
)
from warp_nn.runtime.services.autoregressive_batching import (
    AutoregressiveBatchExecutor,
    AutoregressiveBatchPayload,
)


class APIError(Exception):
    def __init__(self, message: str, status: int = 400, param: str | None = None):
        super().__init__(message)
        self.status = status
        self.param = param


_IMAGE_FORMATS = {"image/png": "PNG", "image/jpeg": "JPEG", "image/webp": "WEBP"}
_MAX_IMAGE_PIXELS = 16_777_216
_MAX_REQUEST_IMAGE_PIXELS = 2 * _MAX_IMAGE_PIXELS
_MAX_IMAGES = 16


class _ScheduledRunner:
    """Present scheduler token events through the ordinary Runner interface."""

    def __init__(self, scheduler, cache_capacity, payload_factory, max_new_tokens):
        self.scheduler = scheduler
        self.cache_capacity = cache_capacity
        self.payload_factory = payload_factory
        self.max_new_tokens = max_new_tokens
        self.handle = None
        self._events = None

    def prefill(self, token_ids):
        prompt_ids = tuple(int(token) for token in token_ids)
        available = self.cache_capacity - len(prompt_ids)
        try:
            self.handle = self.scheduler.submit(
                BatchRequest(
                    self.payload_factory(prompt_ids),
                    len(prompt_ids),
                    min(self.max_new_tokens, available),
                    retain_prefix=True,
                )
            )
        except SchedulerOverloadedError as error:
            raise APIError("Server is busy", status=429) from error
        self._events = self.handle.iter_events()
        return self

    def append(self, token_ids):
        return self.prefill(token_ids)

    def decode(self, _token_id):
        return self

    def sample_greedy(self, _logits):
        if self._events is None:
            raise RuntimeError("scheduled runner has not been prefilled")
        for event in self._events:
            if event.token is not None:
                return int(event.token)
        raise RuntimeError("scheduled generation ended without a token")

    def cancel(self):
        if self.handle is not None and not self.handle.future.done():
            self.handle.cancel()


def _text_content(content: object, param: str) -> str | None:
    if content is None or isinstance(content, str):
        return content
    if isinstance(content, list):
        text = []
        for part in content:
            if (
                not isinstance(part, Mapping)
                or part.get("type") != "text"
                or not isinstance(part.get("text"), str)
            ):
                raise APIError("Only text message content is supported", param=param)
            text.append(part["text"])
        return "".join(text)
    raise APIError("Message content must be text", param=param)


def _image_content(content, param):
    parts = []
    for index, part in enumerate(content):
        if isinstance(part, Mapping) and part.get("type") == "image_url":
            image = part.get("image_url")
            url = image.get("url") if isinstance(image, Mapping) else None
            header, separator, _ = (
                url.partition(",") if isinstance(url, str) else ("", "", "")
            )
            mime = header.removeprefix("data:").removesuffix(";base64")
            if (
                not separator
                or mime not in _IMAGE_FORMATS
                or header != f"data:{mime};base64"
            ):
                raise APIError(
                    "Send image_url.url as an inline base64 PNG, JPEG, or WebP data URL.",
                    param=f"{param}.{index}.image_url.url",
                )
            if image.get("detail", "auto") not in ("auto", "low", "high", "original"):
                raise APIError(
                    "Invalid image detail", param=f"{param}.{index}.image_url.detail"
                )
            parts.append({"type": "image_url", "image_url": url})
        else:
            parts.append({"type": "text", "text": _text_content([part], param)})
    return parts


def _decode_images(messages):
    remaining = _MAX_REQUEST_IMAGE_PIXELS
    for index, message in enumerate(messages):
        content = message["content"]
        if not isinstance(content, list):
            yield message
            continue
        parts = []
        for part_index, part in enumerate(content):
            if part["type"] == "text":
                parts.append(part)
                continue
            try:
                header, encoded = part["image_url"].split(",", 1)
                mime = header.removeprefix("data:").removesuffix(";base64")
                data = base64.b64decode(encoded, validate=True)
                limit = min(_MAX_IMAGE_PIXELS, remaining)
                pixels = (
                    decode_png_rgb8(data, maximum_pixels=limit)
                    if mime == "image/png"
                    else decode_photo_rgb8(
                        data, _IMAGE_FORMATS[mime], maximum_pixels=limit
                    )
                )
                remaining -= pixels.shape[0] * pixels.shape[1]
            except (ValueError, struct.error, zlib.error) as error:
                raise APIError(
                    f"Could not read image: {error}",
                    param=f"messages.{index}.content.{part_index}.image_url.url",
                ) from error
            parts.append({"type": "image", "image": pixels})
        yield {**message, "content": parts}


def _messages(value: object, *, allow_images=False) -> list[dict[str, object]]:
    if not isinstance(value, list) or not value:
        raise APIError("messages must be a non-empty array", param="messages")
    result = []
    image_count = 0
    for index, message in enumerate(value):
        if not isinstance(message, Mapping) or message.get("role") not in (
            "system",
            "developer",
            "user",
            "assistant",
            "tool",
        ):
            raise APIError("Invalid message role", param=f"messages.{index}.role")
        item = dict(message)
        content = item.get("content")
        param = f"messages.{index}.content"
        if isinstance(content, list) and any(
            isinstance(part, Mapping) and part.get("type") == "image_url"
            for part in content
        ):
            if not allow_images:
                raise APIError(
                    "Image input requires a vision model with batching disabled.",
                    param=param,
                )
            if item["role"] not in ("user", "tool"):
                raise APIError(
                    "Image input is supported in user and tool messages.", param=param
                )
            item["content"] = _image_content(content, param)
            image_count += sum(part["type"] == "image_url" for part in item["content"])
            if image_count > _MAX_IMAGES:
                raise APIError(
                    f"Use at most {_MAX_IMAGES} images per request.", param=param
                )
        else:
            item["content"] = _text_content(content, param)
        if item["content"] is None and item["role"] != "assistant":
            raise APIError(
                "Only assistant messages may have null content",
                param=f"messages.{index}.content",
            )
        result.append(item)
    return result


def _same_visible_assistant(
    current: Mapping[str, object], expected: Mapping[str, object]
) -> bool:
    ignored = {"reasoning", "reasoning_content"}
    if any(key in current and current[key] != expected.get(key) for key in ignored):
        return False
    return {key: value for key, value in current.items() if key not in ignored} == {
        key: value for key, value in expected.items() if key not in ignored
    }


class ChatCompletions:
    """Translate OpenAI chat requests to a shared text-generation runner.

    Unspecified sampling settings follow the tokenizer's defaults for each
    request's thinking mode. Explicit server settings override those defaults;
    explicit request settings take precedence over both.
    """

    def __init__(
        self,
        model: str,
        runner: Runner,
        tokenizer: Tokenizer,
        max_new_tokens: int = 4096,
        enable_thinking: bool = False,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        presence_penalty: float | None = None,
        reasoning_effort: str | None = None,
        preserve_thinking: bool = True,
        max_batch_size: int = 1,
        batch_wait_ms: float = 2.0,
        use_dflash: bool = False,
        use_mtp: bool = False,
        multimodal_processor=None,
    ):
        if use_dflash and max_batch_size != 1:
            raise ValueError("DFlash currently requires max_batch_size=1")
        if use_mtp and (use_dflash or max_batch_size != 1):
            raise ValueError("MTP requires max_batch_size=1 and cannot use DFlash")
        self.use_dflash = use_dflash
        self.use_mtp = use_mtp
        self.multimodal_processor = multimodal_processor
        self.model = model
        self.runner = runner
        self.tokenizer = tokenizer
        self.max_new_tokens = max_new_tokens
        self.enable_thinking = enable_thinking
        self.temperature = temperature
        self.top_p = top_p
        self.top_k = top_k
        self.presence_penalty = presence_penalty
        self.reasoning_effort = reasoning_effort
        self.preserve_thinking = preserve_thinking
        self.lock = threading.Lock()
        self._chat_encoder = ChatEncodingCache(tokenizer)
        self._cached_ids: list[int] = []
        self._cached_has_images = False
        self._cache_serial = 0
        self._continuation = None
        if max_batch_size not in (1, 2, 4, 8):
            raise ValueError("max_batch_size must be 1, 2, 4, or 8")
        if batch_wait_ms < 0.0:
            raise ValueError("batch_wait_ms must be non-negative")
        self.max_batch_size = max_batch_size
        self._batch_scheduler = None
        if max_batch_size > 1:
            if not callable(getattr(runner, "create_batch_decoder", None)):
                raise ValueError("continuous batching requires a native batch decoder")
            executor = AutoregressiveBatchExecutor(runner, tokenizer, max_batch_size)
            self._batch_scheduler = ContinuousBatchScheduler(
                executor,
                max_active=max_batch_size,
                idle_wait_ms=batch_wait_ms,
            )

    def _sampling_parameters(self, request):
        from warp_nn.runtime.sampling import validate_sampling

        template_kwargs = request.get("chat_template_kwargs") or {}
        if not isinstance(template_kwargs, Mapping):
            raise APIError(
                "chat_template_kwargs must be an object", param="chat_template_kwargs"
            )
        thinking = template_kwargs.get(
            "enable_thinking", request.get("enable_thinking", self.enable_thinking)
        )
        if not isinstance(thinking, bool):
            raise APIError("thinking controls must be boolean")
        defaults = {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": 0,
            "presence_penalty": 0.0,
        }
        if hasattr(self.tokenizer, "sampling_defaults"):
            defaults.update(self.tokenizer.sampling_defaults(thinking))
        values = {
            name: request.get(
                name, getattr(self, name) if getattr(self, name) is not None else value
            )
            for name, value in defaults.items()
        }
        try:
            temperature = float(values["temperature"])
            top_p = float(values["top_p"])
            top_k = int(values["top_k"])
            presence_penalty = float(values["presence_penalty"])
            validate_sampling(temperature, top_k, top_p, presence_penalty)
        except (TypeError, ValueError, OverflowError) as error:
            raise APIError("invalid sampling parameter") from error
        seed = request.get("seed")
        if seed is not None and (
            isinstance(seed, bool) or not isinstance(seed, int) or seed < 0
        ):
            raise APIError("seed must be a non-negative integer", param="seed")
        return temperature, top_p, top_k, presence_penalty, seed

    def complete(
        self,
        request: Mapping[str, object],
        emit: Callable[[dict[str, object]], None] | None = None,
    ):
        if self._batch_scheduler is not None:
            return self._complete_batched(request, emit)
        if request.get("model") not in (None, self.model):
            raise APIError(
                f"Model {request['model']!r} is not available",
                status=404,
                param="model",
            )
        if request.get("n", 1) != 1:
            raise APIError("Only n=1 is supported", param="n")
        if request.get("stop") not in (None, [], ""):
            raise APIError("Custom stop sequences are not supported", param="stop")
        messages = _messages(
            request.get("messages"), allow_images=self.multimodal_processor is not None
        )
        has_images = any(isinstance(message["content"], list) for message in messages)
        cacheable = not has_images or callable(
            getattr(self.tokenizer, "encode_chat_suffix", None)
        )
        tools = request.get("tools")
        if tools is not None and not isinstance(tools, list):
            raise APIError("tools must be an array", param="tools")
        tool_choice = request.get("tool_choice")
        if tool_choice not in (None, "auto", "none"):
            raise APIError(
                "Supported tool choices are auto and none.", param="tool_choice"
            )
        if tool_choice == "none":
            tools = None
        response_format = request.get("response_format")
        if response_format is not None and (
            not isinstance(response_format, Mapping)
            or response_format.get("type") != "text"
        ):
            raise APIError(
                "Only text response_format is supported.", param="response_format"
            )
        template_kwargs = request.get("chat_template_kwargs") or {}
        if not isinstance(template_kwargs, Mapping):
            raise APIError(
                "chat_template_kwargs must be an object", param="chat_template_kwargs"
            )
        enable_thinking = template_kwargs.get(
            "enable_thinking", request.get("enable_thinking", self.enable_thinking)
        )
        preserve_thinking = template_kwargs.get(
            "preserve_thinking",
            request.get("preserve_thinking", self.preserve_thinking),
        )
        reasoning_effort = request.get("reasoning_effort", self.reasoning_effort)
        if not isinstance(enable_thinking, bool) or not isinstance(
            preserve_thinking, bool
        ):
            raise APIError("thinking controls must be boolean")
        if reasoning_effort is not None and reasoning_effort not in (
            "low",
            "medium",
            "high",
            "xhigh",
        ):
            raise APIError(
                "reasoning_effort must be low, medium, high, or xhigh",
                param="reasoning_effort",
            )
        temperature, top_p, top_k, presence_penalty, seed = self._sampling_parameters(
            request
        )
        max_tokens = request.get(
            "max_completion_tokens", request.get("max_tokens", self.max_new_tokens)
        )
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise APIError(
                "max tokens must be a positive integer", param="max_completion_tokens"
            )
        max_tokens = min(max_tokens, self.max_new_tokens)

        completion_id = "chatcmpl-" + uuid.uuid4().hex
        created = int(time.time())
        generated = []
        decoder = codecs.getincrementaldecoder("utf-8")("replace")
        stream_filter = (
            self.tokenizer.stream_filter()
            if hasattr(self.tokenizer, "stream_filter")
            else None
        )
        tool_marker = self.tokenizer.tool_call_start if tools else None
        tool_start = getattr(self.tokenizer, "tool_call_start_token_id", None)
        reasoning_end = getattr(self.tokenizer, "reasoning_end_token_id", None)
        pending = ""
        tool_started = bool(tools) and not tool_marker
        reasoning_pending = ""
        reasoning_done = stream_filter is not None or not enable_thinking

        response_started = False

        def emit_content(text: str, token_id=None):
            nonlocal pending, tool_started
            if emit is None or not text:
                return
            if tool_started:
                pending += text
            elif tool_marker and token_id is not None and token_id == tool_start:
                pending, tool_started = text, True
            elif tool_marker and tool_start is None:
                text, pending, tool_started = split_tool_prefix(
                    pending + text, tool_marker
                )
                if text:
                    emit(self._chunk(completion_id, created, {"content": text}))
            else:
                emit(self._chunk(completion_id, created, {"content": text}))

        def emit_text(text: str, final: bool = False, token_id=None):
            nonlocal reasoning_pending, reasoning_done
            if reasoning_done:
                emit_content(text, token_id)
                return
            if reasoning_end is not None:
                if token_id == reasoning_end:
                    reasoning_done = True
                elif emit is not None and text:
                    emit(
                        self._chunk(completion_id, created, {"reasoning_content": text})
                    )
                return
            text = reasoning_pending + text
            before, marker, after = text.partition("</think>")
            if marker:
                if emit is not None and before:
                    emit(
                        self._chunk(
                            completion_id, created, {"reasoning_content": before}
                        )
                    )
                reasoning_pending = ""
                reasoning_done = True
                emit_content(after.lstrip())
                return
            keep = 0 if final else min(len(text), len("</think>") - 1)
            while keep and not "</think>".startswith(text[-keep:]):
                keep -= 1
            streamable = text[:-keep] if keep else text
            reasoning_pending = text[-keep:] if keep else ""
            if emit is not None and streamable:
                emit(
                    self._chunk(
                        completion_id, created, {"reasoning_content": streamable}
                    )
                )

        tokens_before_compaction = None
        with self.lock:
            self._cache_serial += 1
            cache_serial = self._cache_serial
            controls = (
                copy.deepcopy(tools),
                enable_thinking,
                reasoning_effort,
                preserve_thinking,
            )
            continuation = self._continuation
            self._continuation = None
            cached_prefix = (
                self._cached_ids if self._cached_has_images == has_images else []
            )

            def can_append(ids):
                return (
                    cached_prefix
                    and len(cached_prefix) < len(ids)
                    and ids[: len(cached_prefix)] == cached_prefix
                    and hasattr(self.runner, "append")
                )

            canonical_prefix = None
            suffix = None
            if continuation is not None and controls == continuation[2]:
                prior_messages, assistant = continuation[:2]
                assistant_index = len(prior_messages)
                if (
                    len(messages) > assistant_index + 1
                    and messages[:assistant_index] == prior_messages
                    and messages[assistant_index].get("role") == "assistant"
                    and _same_visible_assistant(messages[assistant_index], assistant)
                ):
                    canonical_prefix = [*prior_messages, assistant]
                    suffix = messages[assistant_index + 1 :]
            try:
                encoding_kwargs = {
                    "tools": tools,
                    "enable_thinking": enable_thinking,
                    "reasoning_effort": reasoning_effort,
                    "preserve_thinking": preserve_thinking,
                }

                def encode_media(items):
                    return self.multimodal_processor.encode_chat(
                        list(_decode_images(items)), **encoding_kwargs
                    )

                multimodal_prompt = None
                if has_images:
                    prompt_ids = None
                    if (
                        cached_prefix
                        and canonical_prefix is not None
                        and not any(
                            isinstance(message["content"], list) for message in suffix
                        )
                    ):
                        prompt_ids = self._chat_encoder.try_token_continuation(
                            canonical_prefix, suffix, **encoding_kwargs
                        )
                    if prompt_ids is None or not can_append(prompt_ids):
                        multimodal_prompt = encode_media(messages)
                        prompt_ids = list(multimodal_prompt.token_ids)
                        if cacheable:
                            self._chat_encoder.remember_tokens(
                                messages, encoding_kwargs, prompt_ids
                            )
                elif canonical_prefix is not None:
                    prompt_ids = self._chat_encoder.encode_continuation(
                        canonical_prefix, suffix, **encoding_kwargs
                    )
                else:
                    prompt_ids = self._chat_encoder.encode_chat(
                        messages, **encoding_kwargs
                    )
                capacity = self.runner.cache_capacity
                limit = compaction_limit(capacity, max_tokens)
                if len(prompt_ids) > limit:
                    projected_media = None
                    projected_ids = None

                    def encode_projection(items):
                        nonlocal projected_media, projected_ids
                        projected_media = (
                            encode_media(items)
                            if any(isinstance(item["content"], list) for item in items)
                            else None
                        )
                        projected_ids = list(
                            projected_media.token_ids
                            if projected_media is not None
                            else self.tokenizer.encode_chat(items, **encoding_kwargs)
                        )
                        return projected_ids

                    compacted = compact_messages(messages, encode_projection, limit)
                    if compacted is None and len(prompt_ids) >= capacity:
                        compacted = compact_messages(
                            messages, encode_projection, capacity - 1
                        )
                    if compacted is not None:
                        tokens_before_compaction = len(prompt_ids)
                        prompt_ids, multimodal_prompt = projected_ids, projected_media
                        has_images = multimodal_prompt is not None
                        # Clients keep the original transcript. Its token prefix
                        # cannot be used to extend this projected prompt.
                        cacheable = False
                        cached_prefix = []
            except (KeyError, TypeError, ValueError) as error:
                raise APIError(str(error), param="messages") from error
            available = self.runner.cache_capacity - len(prompt_ids)
            if available <= 0:
                raise APIError(
                    "Prompt exceeds the model context window",
                    status=400,
                    param="messages",
                )
            request_max_tokens = min(max_tokens, available)
            self._cached_ids = []
            if multimodal_prompt is not None:
                logits = self.runner.prefill_multimodal(multimodal_prompt)
            elif can_append(prompt_ids):
                logits = self.runner.append(prompt_ids[len(cached_prefix) :])
            else:
                logits = self.runner.prefill(prompt_ids)
            generation = TokenGeneration(
                self.runner,
                self.tokenizer,
                logits,
                request_max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                presence_penalty=presence_penalty,
                use_dflash=self.use_dflash,
                use_mtp=self.use_mtp and not has_images,
                rng=np.random.default_rng(seed),
            )
            for token_id in generation:
                if emit is not None and not response_started:
                    emit(
                        self._chunk(
                            completion_id, created, {"role": "assistant", "content": ""}
                        )
                    )
                    response_started = True
                generated.append(token_id)
                if is_eos_token(self.tokenizer, token_id):
                    break
                text = decoder.decode(
                    self.tokenizer.token_bytes(
                        token_id, skip_special_tokens=stream_filter is None
                    )
                )
                if stream_filter:
                    text = stream_filter.feed(text)
                emit_text(text, token_id=token_id)
            cached_completion = (
                generated[:-1]
                if generated and is_eos_token(self.tokenizer, generated[-1])
                else generated
            )
            self._cached_ids = (
                []
                if generation.pending or not cacheable
                else [*prompt_ids, *cached_completion]
            )
            self._cached_has_images = has_images
            if cacheable:
                self._chat_encoder.extend_raw(generated)
        tail = decoder.decode(b"", final=True)
        if stream_filter:
            tail = stream_filter.feed(tail, final=True)
        emit_text(tail, final=True)

        parse_tokens = getattr(self.tokenizer, "parse_response_tokens", None)
        if parse_tokens:
            text, reasoning, tool_calls = parse_tokens(
                generated, enable_thinking=enable_thinking, tools=tools
            )
        else:
            decoded = self.tokenizer.decode(generated, skip_special_tokens=True)
            text, reasoning = (
                (decoded, None)
                if stream_filter
                else split_reasoning(decoded, enable_thinking)
            )
            text, tool_calls = self.tokenizer.parse_tool_calls(
                text, **({"tools": tools} if tools else {})
            )
        finish_reason = (
            "tool_calls"
            if tool_calls
            else (
                "stop"
                if generated and is_eos_token(self.tokenizer, generated[-1])
                else "length"
            )
        )
        message: dict[str, object] = {"role": "assistant", "content": text or None}
        if reasoning is not None:
            message["reasoning_content"] = reasoning
            message["reasoning"] = reasoning
        if tool_calls:
            message["tool_calls"] = [
                {
                    "id": "call_" + uuid.uuid4().hex,
                    "type": "function",
                    "function": {
                        "name": call["name"],
                        "arguments": json.dumps(
                            call["arguments"], ensure_ascii=False, separators=(",", ":")
                        ),
                    },
                }
                for call in tool_calls
            ]
        if cacheable and generated and is_eos_token(self.tokenizer, generated[-1]):
            with self.lock:
                if self._cache_serial == cache_serial:
                    self._continuation = (
                        copy.deepcopy(messages),
                        copy.deepcopy(message),
                        controls,
                    )
        usage = {
            "prompt_tokens": len(prompt_ids),
            "completion_tokens": len(generated),
            "total_tokens": len(prompt_ids) + len(generated),
        }
        if tokens_before_compaction is not None:
            usage["warp_nn_compaction"] = {
                "prompt_tokens_before": tokens_before_compaction
            }
        if emit is not None:
            if tool_calls:
                stream_calls = [
                    {"index": index, **tool_call}
                    for index, tool_call in enumerate(message["tool_calls"])
                ]
                emit(self._chunk(completion_id, created, {"tool_calls": stream_calls}))
            elif pending:
                emit(self._chunk(completion_id, created, {"content": pending}))
            emit(self._chunk(completion_id, created, {}, finish_reason))
        return {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": self.model,
            "choices": [
                {"index": 0, "message": message, "finish_reason": finish_reason}
            ],
            "usage": usage,
        }

    def _complete_batched(self, request, emit):
        """Reuse the established response path around a scheduled runner proxy."""

        temperature, top_p, top_k, presence_penalty, seed = self._sampling_parameters(
            request
        )
        max_tokens = request.get(
            "max_completion_tokens", request.get("max_tokens", self.max_new_tokens)
        )
        if (
            isinstance(max_tokens, bool)
            or not isinstance(max_tokens, int)
            or max_tokens <= 0
        ):
            raise APIError(
                "max tokens must be a positive integer", param="max_completion_tokens"
            )
        max_tokens = min(max_tokens, self.max_new_tokens)

        proxy = _ScheduledRunner(
            self._batch_scheduler,
            self.runner.cache_capacity,
            lambda prompt_ids: AutoregressiveBatchPayload(
                prompt_ids,
                temperature,
                top_k,
                top_p,
                presence_penalty,
                seed,
            ),
            max_tokens,
        )
        local = ChatCompletions(
            self.model,
            proxy,
            self.tokenizer,
            self.max_new_tokens,
            self.enable_thinking,
            0.0,
            1.0,
            0,
            0.0,
            self.reasoning_effort,
            self.preserve_thinking,
        )
        scheduled_request = dict(request)
        scheduled_request.update(
            temperature=0.0, top_p=1.0, top_k=0, presence_penalty=0.0
        )
        scheduled_request.pop("seed", None)
        try:
            return local.complete(scheduled_request, emit)
        finally:
            proxy.cancel()

    def close(self):
        if self._batch_scheduler is not None:
            self._batch_scheduler.close()

    def _chunk(
        self,
        completion_id: str,
        created: int,
        delta: dict[str, object],
        finish_reason=None,
    ):
        return {
            "id": completion_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        }


class OpenAIHTTPServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self,
        address,
        backend: ChatCompletions,
        api_key: str | None = None,
        *,
        chat_html: bytes | None = None,
        max_inflight: int = 8,
    ):
        if max_inflight < 1:
            raise ValueError("max_inflight must be positive")
        self.backend = backend
        self.api_key = api_key
        self.chat_html = chat_html
        self.desktop_tools = None
        self.inference_slots = threading.BoundedSemaphore(max_inflight)
        super().__init__(address, OpenAIRequestHandler)

    def server_close(self):
        self.backend.close()
        super().server_close()


class OpenAIRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def setup(self):
        self.request.settimeout(30)
        super().setup()

    @property
    def _server(self) -> OpenAIHTTPServer:
        return self.server  # type: ignore[return-value]

    def do_GET(self):
        self.request_id = uuid.uuid4().hex
        path = urlsplit(self.path).path
        if path == "/healthz":
            self._json(200, {"status": "ready"})
        elif path == "/" and self._server.chat_html is not None:
            body = self._server.chat_html
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)
        elif path == "/v1/models":
            self._json(
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": self._server.backend.model,
                            "object": "model",
                            "owned_by": "warp-nn",
                            "capabilities": {
                                "image_input": getattr(
                                    self._server.backend, "multimodal_processor", None
                                )
                                is not None
                                and getattr(self._server.backend, "max_batch_size", 1)
                                == 1,
                            },
                        }
                    ],
                },
            )
        elif path == "/desktop/tools" and self._server.desktop_tools:
            try:
                self._authorize()
                self._json(200, self._server.desktop_tools.describe())
            except APIError as error:
                self._error(error)
        else:
            self._error(APIError("Not found", status=404))

    def do_POST(self):
        self.request_id = uuid.uuid4().hex
        admitted = False
        close_after_request = self.close_connection
        # Early rejections can leave an unread body in the HTTP input stream.
        self.close_connection = True
        try:
            path = urlsplit(self.path).path
            desktop = self._server.desktop_tools if path == "/desktop/tools" else None
            if path != "/v1/chat/completions" and desktop is None:
                raise APIError("Not found", status=404)
            self._authorize()
            if desktop is None:
                admitted = self._server.inference_slots.acquire(blocking=False)
                if not admitted:
                    raise APIError("Server is busy. Retry shortly.", status=429)
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError as error:
                raise APIError("Invalid Content-Length header") from error
            limit = 32 if desktop is None else 8
            if length > limit * 1024 * 1024:
                raise APIError(f"Request body exceeds {limit} MiB.", status=413)
            if length <= 0:
                raise APIError("Invalid request body size")
            body = self.rfile.read(length)
            if len(body) != length:
                raise APIError("Incomplete request body")
            request = json.loads(body)
            del body
            self.close_connection = close_after_request
            if not isinstance(request, Mapping):
                raise APIError("Request body must be a JSON object")
            if desktop is not None:
                self._json(200, {"content": desktop.execute(request)})
            else:
                stream = request.get("stream", False)
                if not isinstance(stream, bool):
                    raise APIError("stream must be a boolean", param="stream")
                if stream:
                    self._stream(request)
                else:
                    self._json(200, self._server.backend.complete(request))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self._error(APIError("Request body must be valid JSON"))
        except APIError as error:
            if not getattr(self, "_stream_started", False):
                self._error(error)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True
        except Exception as error:
            self.log_error("request %s failed: %s", self.request_id, error)
            if not getattr(self, "_stream_started", False):
                self._error(APIError("Inference failed", status=500))
        finally:
            if admitted:
                self._server.inference_slots.release()

    def _authorize(self):
        if (
            self._server.api_key is not None
            and self.headers.get("Authorization") != f"Bearer {self._server.api_key}"
        ):
            raise APIError("Invalid API key", status=401)

    def _stream(self, request: Mapping[str, object]):
        stream_options = request.get("stream_options")
        if stream_options is None:
            stream_options = {}
        if not isinstance(stream_options, Mapping):
            raise APIError("stream_options must be an object", param="stream_options")
        include_usage = stream_options.get("include_usage", False)
        if not isinstance(include_usage, bool):
            raise APIError(
                "include_usage must be a boolean", param="stream_options.include_usage"
            )
        started = False

        def emit(chunk):
            nonlocal started
            if not started:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                self._stream_started = True
                started = True
            self.wfile.write(
                b"data: "
                + json.dumps(chunk, ensure_ascii=False).encode("utf-8")
                + b"\n\n"
            )
            self.wfile.flush()

        response = self._server.backend.complete(request, emit)
        if include_usage:
            usage = {**response, "object": "chat.completion.chunk", "choices": []}
            emit(
                {
                    key: usage[key]
                    for key in ("id", "object", "created", "model", "choices", "usage")
                }
            )
        self.wfile.write(b"data: [DONE]\n\n")
        self.wfile.flush()

    def _json(self, status: int, value: object):
        body = json.dumps(value, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        if self.close_connection:
            self.send_header("Connection", "close")
        if status == 429:
            self.send_header("Retry-After", "1")
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self):
        if hasattr(self, "request_id"):
            self.send_header("X-Request-ID", self.request_id)
        super().end_headers()

    def _error(self, error: APIError):
        self._json(
            error.status,
            {
                "error": {
                    "message": str(error),
                    "type": "invalid_request_error",
                    "param": error.param,
                    "code": None,
                }
            },
        )

    def log_message(self, format, *args):
        request_id = getattr(self, "request_id", None)
        suffix = f" [{request_id}]" if request_id else ""
        print(f"{self.client_address[0]} - {format % args}{suffix}")
