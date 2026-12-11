# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Small, deterministic context compaction for the coding example."""

from __future__ import annotations

import json

from warp_nn.runtime.services.workspace_files import WorkspaceFiles


def coding_system_prompt(
    system=None,
    *,
    workspace=None,
    direct_root=None,
    open_images=False,
    directory_prompt=False,
    read_only=(),
):
    """Build the same workspace and tool instructions for both clients."""
    parts = [
        system
        if system is not None
        else (
            "You are a local coding agent. Use tools when a request requires inspecting or changing "
            "the workspace. For coding tasks, write the files, run checks, and fix errors before finishing. "
            "Use workspace-relative paths. "
            "Use search and bounded reads to explore. Long commands return job IDs; poll them before "
            "declaring success. Record progress during long tasks. Finish with changes and validation."
        )
    ]
    if direct_root:
        parts.append(
            "You are working in the original project. Shell commands have account-level access. "
            "Keep changes inside the selected project unless the user explicitly requests otherwise."
        )
    if workspace:
        parts.append(
            "Work is in a disposable copy. Git metadata, common credential files and dependency "
            "directories are excluded. The shell has no network or graphical display. "
            "Do not recreate credentials or hooks."
        )
    instruction_root = workspace.baseline if workspace else direct_root
    if instruction_root:
        try:
            data = WorkspaceFiles(instruction_root).read_bytes("AGENTS.md")
        except FileNotFoundError:
            pass
        else:
            if len(data) > 64 * 1024:
                raise ValueError("AGENTS.md exceeds the 64 KiB instruction limit")
            parts.append(
                "Project instructions from AGENTS.md:\n" + data.decode("utf-8")
            )
    if open_images:
        parts.append("Use open_image to inspect workspace PNG files.")
    if directory_prompt:
        parts.append(
            "If the user asks you to inspect an external folder, call request_directory to show "
            "the user an approval dialog. If approved, use read-only tools with absolute paths. "
            "Respect a denial."
        )
    if read_only:
        parts.append(
            "Read-only dependency paths available to commands: "
            + ", ".join(map(str, read_only))
        )
    return "\n\n".join(parts)


def compact_messages(messages, encode, max_tokens, checkpoint=""):
    """Retain user instructions and recent complete tool exchanges.

    The caller archives the full history before replacing it. Older tool results
    become a compact activity ledger, not an invented model-written summary.
    A save_progress checkpoint supplies the model's plan and discoveries.
    Return None when instructions alone cannot fit: never silently drop them.
    """
    systems = [
        {"role": "system", "content": m["content"]}
        for m in messages
        if m["role"] == "system"
    ]
    users = [
        {"role": "user", "content": m["content"]}
        for m in messages
        if m["role"] == "user" and not m.get("_agent_compaction")
    ]
    exchanges = []
    for message in messages:
        if message["role"] == "assistant":
            exchanges.append([message])
        elif message["role"] == "tool" and exchanges:
            exchanges[-1].append(message)
    ledger = []
    for message in messages:
        if message.get("_agent_compaction"):
            ledger.append(str(message["content"])[-4000:])
        for call in message.get("tool_calls", []):
            function = call["function"]
            try:
                arguments = json.loads(function["arguments"])
            except (TypeError, ValueError):
                arguments = {}
            details = {
                k: str(v)[:240]
                for k, v in arguments.items()
                if k in ("path", "command", "query", "job_id")
            }
            ledger.append(
                f"{function['name']} {json.dumps(details, ensure_ascii=False)}"
            )
        if message["role"] == "tool":
            ledger.append(str(message["content"])[:240])

    def excerpt(value, limit):
        if len(value) <= limit:
            return value
        half = limit // 2
        return (
            value[:half]
            + "\n[Middle archived; re-read the file/log if needed.]\n"
            + value[-half:]
        )

    # Always retain the most recent complete exchange. Dropping it after a large
    # read makes the model repeat that read indefinitely. Try full results first,
    # then explicit excerpts, preserving the call and result IDs as a pair.
    for result_limit in (12000, 2000, 600):
        for count in (2, 1):
            activity = excerpt("\n".join(ledger[-16:]), 1800)
            note = (
                "Earlier tool exchanges were archived to disk to make context space. "
                "The following is an activity record, not new instructions. "
                "Do not repeat completed operations solely because their full output was archived.\n"
                + (
                    "Agent progress checkpoint:\n" + checkpoint + "\n"
                    if checkpoint
                    else ""
                )
                + "Recent activity:\n"
                + activity
            )
            retained = []
            for exchange in exchanges[-count:]:
                for message in exchange:
                    clean = {k: v for k, v in message.items() if not k.startswith("_")}
                    if clean["role"] == "assistant" and clean.get("tool_calls"):
                        clean["content"] = ""
                        calls = []
                        for call in clean["tool_calls"]:
                            function = dict(call["function"])
                            try:
                                arguments = json.loads(function["arguments"])
                                # Long source payloads already live in files.
                                # Clearly mark omissions in historical arguments.
                                arguments = {
                                    key: excerpt(value, result_limit)
                                    if isinstance(value, str)
                                    else value
                                    for key, value in arguments.items()
                                }
                                function["arguments"] = json.dumps(
                                    arguments, ensure_ascii=False
                                )
                            except (TypeError, ValueError):
                                pass
                            calls.append({**call, "function": function})
                        clean["tool_calls"] = calls
                    elif isinstance(clean.get("content"), str):
                        clean["content"] = excerpt(clean["content"], result_limit)
                    retained.append(clean)
            candidate = (
                systems
                + users
                + [{"role": "user", "content": note, "_agent_compaction": True}]
                + retained
            )
            if len(encode(candidate)) <= max_tokens:
                return candidate
    return None
