# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Ranked byte-pair encoding and the Qwen4 text chat protocol."""

import base64
import json
from collections.abc import Mapping
from pathlib import Path

from warp_nn.runtime.tokenizers import (
    ByteLevelTokenizer,
    _BYTE_ENCODER,
    _parse_qwen_tool_body,
    tool_string_parameters,
)
from warp_nn.runtime.qwen.vision import QwenVisionContent

_TOOL_HEADER = (
    "# Tools\n\n"
    "You may call one or more functions to assist with the user query.\n\n"
    "You are provided with function signatures within <tools></tools> XML tags:\n"
    "<tools>\n"
)
_TOOL_EXAMPLE = (
    "<function={function-name}>\n"
    "<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n"
    "</function>\n"
)


def _text(content):
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list) and all(
        isinstance(part, Mapping) and part.get("type") == "text" for part in content
    ):
        return "".join(part["text"] for part in content)
    raise ValueError("Qwen4 text chat requires text content")


def _as_text(value):
    return value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)


def _ordered_messages(messages):
    """Align contiguous tool results with the preceding assistant call order."""
    start = 0
    order = {}
    while start < len(messages):
        message = messages[start]
        role = message["role"]
        if role == "assistant":
            order = {
                call.get("id"): index
                for index, call in enumerate(message.get("tool_calls") or ())
            }
        if role != "tool":
            yield message
            start += 1
            continue
        end = start + 1
        while end < len(messages) and messages[end]["role"] == "tool":
            end += 1
        run = messages[start:end]
        if all(
            item.get("tool_call_id") is not None and item["tool_call_id"] in order
            for item in run
        ):
            run = sorted(run, key=lambda item: order[item["tool_call_id"]])
        yield from run
        start = end


class Qwen4Tokenizer(ByteLevelTokenizer):
    """Encode text and control segments separately using Qwen4's native vocabulary."""

    supports_reasoning_effort = default_enable_thinking = True
    separate_vision_controls = True

    def __init__(self, directory, *, vocab_size=None):
        directory = Path(directory)
        config = json.loads(
            (directory / "tokenizer_config.json").read_text(encoding="utf-8")
        )
        vocabulary = {}
        with (directory / "tiktoken.model").open("rb") as stream:
            for line in stream:
                encoded, rank = line.split()
                token = "".join(
                    _BYTE_ENCODER[byte]
                    for byte in base64.b64decode(encoded, validate=True)
                )
                vocabulary[token] = int(rank)
        generation = directory / "generation_config.json"
        added_tokens = {
            int(index): token for index, token in config["added_tokens_decoder"].items()
        }
        for index in range(len(vocabulary), vocab_size or 0):
            added_tokens.setdefault(
                index, {"content": f"<|reserved_token_{index}|>", "special": True}
            )
        super().__init__(
            {
                "model": {
                    "type": "BPE",
                    "vocab": vocabulary,
                    "merges": [],
                    "ranked_vocabulary": True,
                    "ignore_merges": True,
                },
                "tokenizer_config": config,
                "generation_config": json.loads(generation.read_text(encoding="utf-8"))
                if generation.is_file()
                else {},
                "added_tokens": [
                    {"id": token_id, **token}
                    for token_id, token in added_tokens.items()
                ],
            }
        )
        self.reasoning_end_token_id = self._added_tokens["</think>"]
        self.tool_call_start_token_id = self._added_tokens["<tool_call>"]
        self._call_end = self._added_tokens["</tool_call>"]

    def generation_prefix(self, enable_thinking):
        return "<think>" if enable_thinking else "<think></think>"

    def token_bytes(self, token_id, skip_special_tokens=False):
        if token_id in (
            self.reasoning_end_token_id,
            self.tool_call_start_token_id,
            self._call_end,
        ):
            return super().token_bytes(token_id)
        return super().token_bytes(token_id, skip_special_tokens)

    def encode_chat(
        self,
        messages,
        *,
        tools=None,
        add_generation_prompt=True,
        enable_thinking=True,
        reasoning_effort=None,
        preserve_thinking=True,
    ):
        effort = {"medium": "high"}.get(reasoning_effort, reasoning_effort)
        if effort is None:
            effort = "high" if enable_thinking else "off"
        if (
            effort not in ("low", "high", "xhigh", "off")
            or (effort == "off") == enable_thinking
        ):
            raise ValueError("Qwen4 reasoning effort must agree with enable_thinking")
        ids = self.encode("<|im_start|>system\n")
        ids.extend(
            self.encode(f"Reasoning effort is set to {effort}.", allow_special=False)
        )
        if tools:
            ids.extend(self.encode("\n\n" + _TOOL_HEADER))
            for tool in tools:
                function = (
                    tool
                    if tool.get("type") == "function"
                    else {"type": "function", "function": tool.get("function", tool)}
                )
                ids.extend(
                    self.encode(
                        json.dumps(function, ensure_ascii=False), allow_special=False
                    )
                )
                ids.extend(self.encode("\n"))
            ids.extend(
                self.encode(
                    "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                )
            )
            ids.extend(self.encode("<tool_call>\n"))
            ids.extend(self.encode(_TOOL_EXAMPLE, allow_special=False))
            ids.extend(self.encode("</tool_call>"))
        ids.extend(self.encode("<|im_end|>\n"))
        messages = list(_ordered_messages(list(messages)))
        ids.extend(
            self._encode_messages(
                messages, preserve_thinking, enable_thinking, add_generation_prompt
            )
        )
        return ids

    def encode_chat_suffix(
        self,
        assistant,
        suffix,
        *,
        enable_thinking=True,
        preserve_thinking=True,
        add_generation_prompt=True,
        **_,
    ):
        """Render turns following an already cached assistant terminator."""
        if not preserve_thinking and any(
            message["role"] == "user" for message in suffix
        ):
            return None
        ordered = list(_ordered_messages([assistant, *suffix]))
        ids = self.encode("\n")
        ids.extend(
            self._encode_messages(
                ordered[1:], preserve_thinking, enable_thinking, add_generation_prompt
            )
        )
        return ids

    def _encode_messages(
        self, messages, preserve_thinking, enable_thinking, add_generation_prompt
    ):
        last_user = max(
            (
                index
                for index, message in enumerate(messages)
                if message["role"] == "user"
            ),
            default=-1,
        )
        ids = []
        for index, message in enumerate(messages):
            role = "system" if message["role"] == "developer" else message["role"]
            if role not in ("system", "user", "assistant", "tool"):
                raise ValueError(f"Unsupported Qwen4 chat role {role!r}")
            content = message.get("content")
            vision_content = isinstance(content, QwenVisionContent)
            if vision_content and role not in ("user", "tool"):
                raise ValueError("Qwen4 vision input requires a user or tool message")
            if not vision_content:
                content = _text(content)
            ids.extend(self.encode(f"<|im_start|>{role}\n"))
            if role == "assistant":
                reasoning = _text(
                    message.get("reasoning_content", message.get("reasoning"))
                )
                if preserve_thinking or index >= last_user:
                    reasoning = reasoning.strip()
                else:
                    reasoning = ""
                ids.extend(self.encode("<think>"))
                ids.extend(self.encode(reasoning, allow_special=False))
                ids.extend(self.encode("</think>"))
                content = content.strip()
            if vision_content:
                for part in content.parts:
                    ids.extend(
                        self.encode(part, allow_special=False)
                        if isinstance(part, str)
                        else part
                    )
            else:
                ids.extend(self.encode(content, allow_special=False))
            if role == "assistant":
                for call in message.get("tool_calls") or ():
                    function = call.get("function", call)
                    arguments = function.get("arguments") or {}
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, Mapping):
                        raise ValueError("Qwen4 tool arguments must be a JSON object")
                    body = [f"<function={function['name']}>\n"]
                    body.extend(
                        f"<parameter={name}>\n{_as_text(value)}\n</parameter>\n"
                        for name, value in arguments.items()
                    )
                    ids.extend(self.encode("<tool_call>\n"))
                    ids.extend(
                        self.encode(
                            "".join(body) + "</function>\n", allow_special=False
                        )
                    )
                    ids.extend(self.encode("</tool_call>"))
            ids.extend(
                self.encode("\n<|im_end|>\n" if role == "tool" else "<|im_end|>\n")
            )
        if add_generation_prompt:
            ids.extend(self.encode("<|im_start|>assistant\n"))
            ids.extend(self.encode("<think>"))
            if not enable_thinking:
                ids.extend(self.encode("</think>"))
        return ids

    def parse_response_tokens(self, token_ids, *, enable_thinking, tools=None):
        """Interpret only actual protocol IDs as reasoning and tool delimiters."""
        tokens = list(token_ids)
        reasoning = None
        if enable_thinking:
            if self.reasoning_end_token_id not in tokens:
                return "", self.decode(tokens, skip_special_tokens=True), []
            stop = tokens.index(self.reasoning_end_token_id)
            reasoning = self.decode(tokens[:stop], skip_special_tokens=True).strip()
            tokens = tokens[stop + 1 :]
        calls, parts = [], []
        if tools:
            schemas = tool_string_parameters(tools)
            start = 0
            while self.tool_call_start_token_id in tokens[start:]:
                begin = tokens.index(self.tool_call_start_token_id, start)
                try:
                    end = tokens.index(self._call_end, begin + 1)
                except ValueError:
                    break
                body = self.decode(tokens[begin + 1 : end], skip_special_tokens=False)
                call = _parse_qwen_tool_body(body, schemas)
                if call is not None:
                    parts.append(
                        self.decode(tokens[start:begin], skip_special_tokens=True)
                    )
                    calls.append(call)
                else:
                    parts.append(
                        self.decode(tokens[start : end + 1], skip_special_tokens=False)
                    )
                start = end + 1
            tokens = tokens[start:]
        parts.append(self.decode(tokens, skip_special_tokens=True))
        return "".join(parts).strip(), reasoning, calls
