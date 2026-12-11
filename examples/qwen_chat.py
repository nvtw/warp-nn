# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Chat with a tested Qwen3.8, Qwen4, Muse-Glimmer, or Nemotron Omni checkpoint.

Download the wanted Hugging Face repository to the standard local model root::

    hf download unsloth/Qwen3.8-27B-GGUF --include '*BF16*.gguf' mmproj-F16.gguf --local-dir ~/Models/warp-nn/Qwen/Qwen3.8-27B-GGUF
    hf download esatapedico/Qwen3.8-27B-NVFP4-MTP-GGUF --local-dir ~/Models/warp-nn/Qwen/Qwen3.8-27B-NVFP4-MTP-GGUF
    hf download z-lab/Qwen3.8-27B-DFlash2
    hf download unsloth/Muse-Glimmer-30B-GGUF --local-dir ~/Models/warp-nn/unsloth/Muse-Glimmer-30B-GGUF
    hf download meta-models/Muse-Glimmer-30B-assistant
    hf download nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16 --local-dir ~/Models/warp-nn/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-BF16
    hf download nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4 --local-dir ~/Models/warp-nn/nvidia/Nemotron-3-Nano-Omni-30B-A3B-Reasoning-NVFP4

For Qwen3.8 vision, pass ``mmproj-F16.gguf`` via ``--vision-path``. Qwen4
and Nemotron Omni include their own vision weights. Enable them with
``--multimodal``.
Run the locally installed BF16 Qwen3.8 model with sampled DFlash2 acceleration::

    .venv/bin/python examples/qwen_chat.py /home/twidmer/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF --dflash-path /home/twidmer/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4 --reasoning-effort medium --cache-capacity 262144 --prefill-chunk-size 2048

Use the checkpoint's embedded MTP head for speculative decoding::

    .venv/bin/python examples/qwen_chat.py /home/twidmer/.lmstudio/models/unsloth/Qwen3.8-27B-GGUF --mtp --reasoning-effort medium --cache-capacity 262144 --prefill-chunk-size 2048

Run Muse Glimmer BF16 with its official DFlash assistant::

    .venv/bin/python examples/qwen_chat.py /home/twidmer/.lmstudio/models/unsloth/Muse-Glimmer-30B-GGUF --dflash-path /home/twidmer/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-30B-assistant/snapshots/e8192f3a8f617f74be2ce220360c89ef4789f39f --reasoning-effort medium --cache-capacity 131072 --prefill-chunk-size 2048

The DFlash2 draft is published at
https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2. The default Qwen3.8 sampling
policy follows its official model card; medium reasoning avoids the xhigh
mode's extra instruction unless explicitly requested.
"""

import argparse
import codecs
from collections import deque
from contextlib import ExitStack, nullcontext
import json
import os
import shlex
import sys
import threading
import time
from pathlib import Path
from uuid import uuid4

import numpy as np

from warp_nn.runtime import (
    create_multimodal_processor,
    QwenMultimodalProcessor,
    create_text_runner,
    create_tokenizer,
)
from warp_nn.runtime.chat import (
    ChatEncodingCache,
    ChatSessionStore,
    is_eos_token,
    TokenGeneration,
    ReasoningStream,
    repair_interrupted_tool_calls,
    split_tool_prefix,
)
from warp_nn.runtime.autoregressive import PromptCancelled
from warp_nn.runtime.services.agent_context import compact_messages, compaction_limit
from warp_nn.runtime.services.coding_tools import (
    CodingTools,
    OpenedImage,
    desktop_directory_prompt,
    direct_workspace,
)
from warp_nn.runtime.sampling import validate_sampling


_REPETITION_NGRAM = 64
_REPETITION_LIMIT = 3


class _EscapeMonitor:
    """Read line input while the model or a tool owns the main thread."""

    def __init__(self, steering=None, followups=None, draft=""):
        self.cancelled = threading.Event()
        self.steering = steering
        self.followups = followups
        self._draft = list(draft)
        self._escape = None
        self._escape_sequence = False
        self._done = threading.Event()
        self._terminal_state = None
        self._thread = None

    def __enter__(self):
        if not sys.stdin.isatty():
            return self
        if os.name != "nt":
            import termios
            import tty

            self._terminal_state = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin.fileno())
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def __exit__(self, *_):
        self._done.set()
        if self._thread:
            self._thread.join(0.2)
        if self._terminal_state is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._terminal_state)

    def _watch(self):
        if os.name != "nt":
            import select

            decoder = codecs.getincrementaldecoder(sys.stdin.encoding or "utf-8")(
                "replace"
            )

            def read():
                readable, _, _ = select.select([sys.stdin], [], [], 0.05)
                return (
                    decoder.decode(os.read(sys.stdin.fileno(), 128)) if readable else ""
                )
        else:
            import msvcrt

            def read():
                while not self._done.wait(0.01):
                    if msvcrt.kbhit():
                        key = msvcrt.getwch()
                        if key in ("\x00", "\xe0"):
                            msvcrt.getwch()
                            return ""
                        return key
                    break
                return ""

        while not self._done.is_set() and not self.cancelled.is_set():
            for key in read():
                self._key(key)
                if self.cancelled.is_set():
                    break
            if self._escape is not None and time.monotonic() - self._escape >= 0.06:
                self._escape = None
                self.cancelled.set()

    def _key(self, key):
        if self._escape_sequence:
            if "@" <= key <= "~":
                self._escape_sequence = False
            return
        if self._escape is not None:
            self._escape = None
            if key in ("\r", "\n") and self.steering is not None:
                self._submit(followup=True)
            elif key in ("[", "O"):
                self._escape_sequence = True
            else:
                self.cancelled.set()
            return
        if key == "\x1b":
            self._escape = time.monotonic()
        elif self.steering is not None:
            if key in ("\r", "\n"):
                self._submit()
            elif key in ("\x08", "\x7f"):
                if self._draft:
                    self._draft.pop()
            elif key == "\x15":
                self._draft.clear()
            elif key.isprintable() and len(self._draft) < 8192:
                self._draft.append(key)

    @property
    def draft(self):
        return "".join(self._draft)

    def _submit(self, *, followup=False):
        text = "".join(self._draft).strip()
        self._draft.clear()
        if text.startswith("/queue "):
            text = text[7:].strip()
            followup = True
        if not text:
            return
        queue = self.followups if followup else self.steering
        if len(queue) >= 16:
            print("\n[Input queue is full.]", flush=True)
            return
        queue.append(text)
        label = "Follow-up queued" if followup else "Steering queued"
        print(f"\n[{label}: {text}]", flush=True)


def _read_prompt(draft):
    if not draft:
        return input("You: ")
    try:
        import readline
    except ImportError:
        return draft + input(f"You: {draft}")
    readline.set_startup_hook(lambda: readline.insert_text(draft))
    try:
        return input("You: ")
    finally:
        readline.set_startup_hook()


def _generate(
    runner,
    tokenizer,
    logits,
    limit,
    temperature,
    cached_ids,
    tool_marker=None,
    top_p=1.0,
    top_k=0,
    presence_penalty=0.0,
    rng=None,
    cancelled=None,
    use_dflash=False,
    use_mtp=False,
    hide_reasoning=False,
    tools=None,
):
    generated = []
    decoder = codecs.getincrementaldecoder("utf-8")("replace")
    pending = ""
    tool_started = False
    stream = TokenGeneration(
        runner,
        tokenizer,
        logits,
        limit,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        presence_penalty=presence_penalty,
        rng=rng,
        use_dflash=use_dflash,
        use_mtp=use_mtp,
        cancelled=cancelled,
    )
    seen_ngrams = {}
    repetitive = False
    reasoning_complete = not hide_reasoning
    thinking_status = hide_reasoning and sys.stdout.isatty()
    if hide_reasoning:
        print("Thinking…", end="" if thinking_status else "\n", flush=True)
    stream_filter = (
        tokenizer.stream_filter() if hasattr(tokenizer, "stream_filter") else None
    )
    reasoning_filter = (
        ReasoningStream() if hide_reasoning and stream_filter is None else None
    )
    reasoning_end = getattr(tokenizer, "reasoning_end_token_id", None)
    tool_start = getattr(tokenizer, "tool_call_start_token_id", None)
    for token_id in stream:
        generated.append(token_id)
        if is_eos_token(tokenizer, token_id):
            break
        if len(generated) >= _REPETITION_NGRAM:
            ngram = tuple(generated[-_REPETITION_NGRAM:])
            occurrences = seen_ngrams.get(ngram, 0) + 1
            seen_ngrams[ngram] = occurrences
            if occurrences >= _REPETITION_LIMIT:
                generated.pop()
                repetitive = True
                break
        text = decoder.decode(
            tokenizer.token_bytes(token_id, skip_special_tokens=stream_filter is None)
        )
        if stream_filter:
            text = stream_filter.feed(text)
        if reasoning_filter:
            text = reasoning_filter.feed(
                text,
                reasoning_end=token_id == reasoning_end
                if reasoning_end is not None
                else None,
            )
        if not reasoning_complete:
            if text:
                reasoning_complete = True
                if thinking_status:
                    print("\r\033[2K", end="", flush=True)
            elif thinking_status and len(generated) % 32 == 0:
                print(f"\rThinking… {len(generated)} tokens", end="", flush=True)
        if text:
            if tool_started:
                pending += text
            elif tool_marker and token_id == tool_start:
                pending, tool_started = text, True
            elif tool_marker and tool_start is None:
                text, pending, tool_started = split_tool_prefix(
                    pending + text, tool_marker
                )
                print(text, end="", flush=True)
            else:
                print(text, end="", flush=True)
        cached_ids.append(token_id)
    if stream.pending or repetitive:
        cached_ids.clear()
    tail = decoder.decode(b"", final=True)
    if stream_filter:
        tail = stream_filter.feed(tail, final=True)
    if reasoning_filter:
        tail = reasoning_filter.feed(tail, final=True)
    if tool_started:
        pending += tail
    elif tool_marker and tool_start is None:
        text, pending, tool_started = split_tool_prefix(pending + tail, tool_marker)
        print(text, end="", flush=True)
    else:
        print(tail, end="", flush=True)
    parse_tokens = getattr(tokenizer, "parse_response_tokens", None)
    if parse_tokens:
        text, reasoning, calls = parse_tokens(
            generated, enable_thinking=hide_reasoning, tools=tools
        )
        message = {"role": "assistant", "content": text, "reasoning_content": reasoning}
    else:
        response = tokenizer.decode(generated, skip_special_tokens=True)
        text, calls = (
            tokenizer.parse_tool_calls(
                response, **({"tools": tools} if tools is not None else {})
            )
            if tool_marker
            else (response, [])
        )
        message = {
            "role": "assistant",
            "content": tokenizer.generation_prefix(hide_reasoning) + text,
        }
    message["_raw_token_ids"] = list(generated)
    if pending and not calls:
        print(pending, end="", flush=True)
    if repetitive:
        print("\n[Stopped repetitive output; retry the request.]", flush=True)
    return generated, message, calls


def _show_tool_result(result):
    print(result)


def _prepare_chat_prompt(
    processor, encoder, messages, options, cached_ids, cancelled=None
):
    if cancelled is not None and cancelled():
        raise PromptCancelled()
    if processor is None:
        return encoder.encode_chat(messages, use_local_tokens=True, **options), None
    media_options = (
        {**options, "cancelled": cancelled}
        if isinstance(processor, QwenMultimodalProcessor)
        else options
    )
    if callable(getattr(processor.tokenizer, "encode_chat_suffix", None)):
        if cached_ids:
            continued = encoder.try_local_continuation(messages, **options)
            if (
                continued is not None
                and len(cached_ids) < len(continued)
                and continued[: len(cached_ids)] == cached_ids
            ):
                return continued, None
        prompt = processor.encode_chat(messages, **media_options)
        return encoder.remember_tokens(messages, options, prompt.token_ids), prompt
    prompt = processor.encode_chat(messages, **media_options)
    return list(prompt.token_ids), prompt


def _parse_image_command(command):
    """Return an image path and optional same-turn question."""
    try:
        parts = shlex.split(command)
    except ValueError as error:
        raise ValueError(f"invalid /image command: {error}") from error
    if not parts or parts[0] != "/image" or len(parts) < 2:
        raise ValueError(
            "usage: /image PATH [question] (quote paths containing spaces)"
        )
    return Path(parts[1]).expanduser(), " ".join(parts[2:])


def _image_message(text, paths):
    return [
        *({"type": "image", "image": str(path)} for path in paths),
        {"type": "text", "text": text},
    ]


def _parse_media_command(command, kind):
    """Return a media path and optional same-turn question."""
    try:
        parts = shlex.split(command)
    except ValueError as error:
        raise ValueError(f"invalid /{kind} command: {error}") from error
    if not parts or parts[0] != f"/{kind}" or len(parts) < 2:
        raise ValueError(
            f"usage: /{kind} PATH [question] (quote paths containing spaces)"
        )
    return Path(parts[1]).expanduser(), " ".join(parts[2:])


def _media_message(text, media):
    content = []
    for kind, path in media:
        content.append({"type": kind, kind: str(path)})
    content.append({"type": "text", "text": text})
    return content


def _resume_session(store, command):
    """Resolve ``/resume [ID]``, prompting from recent chats when needed."""
    requested = command.partition(" ")[2].strip()
    sessions = store.list_sessions()
    if not sessions:
        print(f"No saved chats in {store.directory}.")
        return None
    if not requested:
        print("Saved chats:")
        for index, session in enumerate(sessions[:20], 1):
            model = Path(str(session.get("model", ""))).name or "unknown model"
            updated = str(session.get("updated_at", "")).replace("T", " ")[:19]
            print(
                f"  {index:2}. {session.get('title') or 'Untitled chat'} "
                f"[{model}, {updated}, {session['id']}]"
            )
        try:
            requested = input("Resume number or ID (blank to cancel): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return None
        if not requested:
            return None
    if requested.isdecimal():
        index = int(requested) - 1
        if not 0 <= index < min(20, len(sessions)):
            print("Saved-chat number is outside the displayed list.")
            return None
        requested = str(sessions[index]["id"])
    try:
        return store.load(requested)
    except FileNotFoundError:
        print(f"Saved chat not found: {requested}")
    except ValueError as error:
        print(error)
    return None


def _portable_history(document):
    """Discard tokenizer-specific cached IDs when reloading visible messages."""
    messages = document["messages"]
    for message in messages:
        message.pop("_raw_token_ids", None)
    repair_interrupted_tool_calls(messages)
    return messages


def _continue_history(document, system):
    messages = [
        message
        for message in _portable_history(document)
        if message["role"] != "system"
    ]
    return (
        messages
        if system is None
        else [{"role": "system", "content": system}, *messages]
    )


def _save_partial_reply(messages, message, prefix):
    message.pop("_raw_token_ids", None)
    if message["content"].removeprefix(prefix) or message.get("reasoning_content"):
        messages.append(message)


def _resume_workspace(paths):
    for index, path in enumerate(paths[:20], 1):
        print(f"  {index:2}. {path.name}")
    try:
        selected = input("Resume workspace number (blank to cancel): ").strip()
    except (EOFError, KeyboardInterrupt):
        return None
    if (
        selected.isdecimal()
        and len(selected) <= 2
        and 1 <= int(selected) <= min(20, len(paths))
    ):
        return paths[int(selected) - 1]
    if selected:
        print("Workspace number is outside the displayed list.")
    return None


def _review_workspace(workspace, *, show_changes=False):
    try:
        patch = workspace.review()
        changes = workspace.directory / "changes.txt"
        if show_changes:
            print(changes.read_text(encoding="utf-8"))
        print(f"Review changes in {patch} and {changes}.")
    except (OSError, ValueError) as error:
        print(f"[Could not review changes: {error}]")


def _enable_command_completion(cleanup, *, multimodal, omni, coding):
    if not sys.stdin.isatty():
        return
    try:
        import readline
    except ImportError:
        return
    commands = ["/new", "/resume", "/session", "/help", "/quit"]
    if multimodal:
        commands.extend(("/image", "/media", "/clear-media"))
        if omni:
            commands.extend(("/audio", "/video"))
    if coding:
        commands.extend(("/diff", "/file"))
    commands.append("/compact")

    def complete(text, index):
        matches = [command for command in commands if command.startswith(text)]
        return (
            matches[index]
            if readline.get_begidx() == 0 and index < len(matches)
            else None
        )

    cleanup.callback(readline.set_completer, readline.get_completer())
    cleanup.callback(readline.set_completer_delims, readline.get_completer_delims())
    readline.set_completer(complete)
    readline.set_completer_delims(" \t\n")
    readline.parse_and_bind(
        "bind ^I rl_complete" if "libedit" in readline.__doc__ else "tab: complete"
    )


def _help(multimodal: bool, omni: bool, coding_tools: bool) -> None:
    print("Commands:")
    print("  /new (/clear)       start a new chat (the current chat stays saved)")
    print("  /resume [NUMBER|ID] list or resume an automatically saved chat")
    print("  /session            show the current conversation and model")
    print("  /compact            archive and shorten active context")
    if multimodal:
        print("  /image PATH [TEXT]  queue an image or ask about it immediately")
        if omni:
            print("  /audio PATH [TEXT]  queue audio or ask about it immediately")
            print("  /video PATH [TEXT]  queue video or ask about it immediately")
        print("  /media              list queued attachments")
        print("  /clear-media        discard queued attachments")
    if coding_tools:
        print("  coding tools are requested naturally in the prompt")
        print("  /diff               write review files for the current workspace")
        print("  /file PATH [TEXT]   attach an excerpt from a workspace file")
        print("  While working: Enter steers, Alt+Enter or /queue TEXT follows up.")
    print("  /help               show this help")
    print("  /quit (/exit)       save and close the chat")


def main(argv=None, *, coding_agent=False):
    with ExitStack() as cleanup:
        return _main(argv, coding_agent=coding_agent, cleanup=cleanup)


def _main(argv, *, coding_agent, cleanup):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "model_dir",
        type=Path,
        help="Directory containing a supported local model",
    )
    parser.add_argument("--system", help="Optional system message")
    parser.add_argument(
        "-p", "--prompt", help="Run one request (including tool steps), then exit"
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        help="Optional response limit; defaults to the remaining KV-cache capacity",
    )
    parser.add_argument("--max-tool-rounds", type=int)
    parser.add_argument("--cache-capacity", type=int)
    parser.add_argument("--prefill-chunk-size", type=int, default=256)
    speculation = parser.add_mutually_exclusive_group()
    speculation.add_argument(
        "--dflash-path",
        type=Path,
        help="Qwen3.8 DFlash2 draft directory",
    )
    speculation.add_argument(
        "--mtp",
        action="store_true",
        help="Enable Qwen's embedded MTP speculative decoder",
    )
    parser.add_argument(
        "--weight-quantization",
        choices=("q8_0",),
        help="Opt-in projection-weight compression during model loading",
    )
    parser.add_argument(
        "--vision-path",
        type=Path,
        help="Qwen3.8 mmproj GGUF; enables /image commands",
    )
    parser.add_argument(
        "--multimodal",
        action="store_true",
        help="Enable embedded image/audio/video encoders supported by the model",
    )
    parser.add_argument(
        "--yarn",
        action="store_true",
        help="Explicitly extend RoPE to cache capacity with YaRN",
    )
    parser.add_argument(
        "--yarn-factor", type=float, help="Optional YaRN extension factor"
    )
    parser.add_argument("--temperature", type=float)
    parser.add_argument("--top-p", type=float)
    parser.add_argument("--top-k", type=int)
    parser.add_argument("--presence-penalty", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--thinking", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "high", "xhigh"),
        help="Set the model's reasoning effort",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--chat-dir",
        type=Path,
        help="Saved-chat directory (default: XDG state directory)",
    )
    parser.add_argument(
        "--coding-agent",
        "--tools",
        action="store_true",
        help="Enable file and available sandboxed-shell tools",
    )
    parser.add_argument(
        "--trusted-folder",
        "--cwd",
        type=Path,
        required=False,
        help="Root allowed for coding tools",
    )
    parser.add_argument(
        "--unsafe-shell",
        action="store_true",
        help="Work in place with account permissions, after explicit confirmation",
    )
    parser.add_argument(
        "--confirm-direct-access",
        action="store_true",
        help="Acknowledge direct account access for unattended use",
    )
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-workspace",
        type=Path,
        help="Resume a retained coding-agent session directory",
    )
    resume.add_argument(
        "-c",
        "--continue",
        dest="continue_workspace",
        action="store_true",
        help="Continue the latest coding workspace for this project",
    )
    resume.add_argument(
        "-r",
        "--resume",
        dest="choose_workspace",
        action="store_true",
        help="Choose a retained coding workspace for this project",
    )
    parser.add_argument(
        "--workspace-exclude",
        action="append",
        default=[],
        help="Exclude a relative glob from the disposable copy (repeatable)",
    )
    parser.add_argument(
        "--sandbox-read-only",
        action="append",
        type=Path,
        default=[],
        help="Expose a trusted dependency directory read-only (repeatable)",
    )
    parser.add_argument("--sandbox-memory-gib", type=int, default=8)
    parser.add_argument("--sandbox-workspace-gib", type=int, default=2)
    args = parser.parse_args(argv)
    args.coding_agent = args.coding_agent or coding_agent
    if args.max_tool_rounds is None:
        args.max_tool_rounds = 64 if args.coding_agent else 8
    if args.cache_capacity is None:
        args.cache_capacity = 32768 if args.coding_agent else 1024
    workspace_session = None
    direct_state = None
    if args.sandbox_memory_gib < 1 or args.sandbox_workspace_gib < 1:
        parser.error("sandbox memory and workspace budgets must be positive")
    if (args.resume_workspace or args.continue_workspace or args.choose_workspace) and (
        not args.coding_agent or args.unsafe_shell
    ):
        parser.error("workspace resumption requires sandboxed coding tools")
    if args.choose_workspace and args.prompt is not None:
        parser.error(
            "--resume needs interactive input; use --continue or --resume-workspace with --prompt"
        )
    if args.max_tool_rounds < 1:
        parser.error("--max-tool-rounds must be positive")
    if (
        coding_agent
        and args.trusted_folder is None
        and not (
            args.resume_workspace or args.continue_workspace or args.choose_workspace
        )
    ):
        parser.error("provide --trusted-folder or --resume-workspace")
    if args.confirm_direct_access and not args.unsafe_shell:
        parser.error("--confirm-direct-access requires --unsafe-shell")
    if args.unsafe_shell:
        if not args.coding_agent:
            parser.error("--unsafe-shell requires --tools")
        if args.workspace_exclude or args.sandbox_read_only:
            parser.error(
                "workspace exclusions and sandbox read-only paths require sandboxed mode"
            )
        try:
            args.trusted_folder, direct_state = cleanup.enter_context(
                direct_workspace(
                    args.trusted_folder, acknowledged=args.confirm_direct_access
                )
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
    if args.coding_agent and not args.unsafe_shell:
        from warp_nn.runtime.services.sandbox import is_sandbox_available

        if not is_sandbox_available():
            parser.error(
                "coding-agent execution requires Linux Landlock ABI >= 6, libseccomp and Bash"
            )
    try:
        args.sandbox_read_only = [
            path.expanduser().resolve(strict=True) for path in args.sandbox_read_only
        ]
    except OSError as error:
        parser.error(str(error))
    if args.coding_agent and not args.unsafe_shell:
        from warp_nn.runtime.services.workspace_session import WorkspaceSession

        try:
            if args.continue_workspace or args.choose_workspace:
                paths = WorkspaceSession.recent(args.trusted_folder or Path.cwd())
                if not paths:
                    parser.error("no retained coding workspaces for this project")
                args.resume_workspace = (
                    paths[0] if args.continue_workspace else _resume_workspace(paths)
                )
                if args.resume_workspace is None:
                    return
            workspace_session = (
                WorkspaceSession(args.resume_workspace.expanduser())
                if args.resume_workspace
                else WorkspaceSession.create(
                    args.trusted_folder or Path.cwd(),
                    exclude=args.workspace_exclude,
                    max_bytes=args.sandbox_workspace_gib * 1024**3,
                    parent=WorkspaceSession.state_directory(),
                )
            )
        except (OSError, ValueError) as error:
            parser.error(str(error))
        args.trusted_folder = workspace_session.root
        cleanup.callback(workspace_session.close)
        print(f"Disposable workspace: {workspace_session.root}")
        print(
            f"Session retained in {workspace_session.directory}; original repository is unchanged."
        )
    multimodal = args.multimodal or args.vision_path is not None
    processor = create_multimodal_processor(args.model_dir) if multimodal else None
    tokenizer = processor.tokenizer if processor else create_tokenizer(args.model_dir)
    open_images = processor is not None and getattr(
        tokenizer, "separate_vision_controls", False
    )
    directory_prompt = (
        desktop_directory_prompt()
        if (workspace_session or direct_state) and args.prompt is None
        else None
    )
    thinking = (
        tokenizer.default_enable_thinking if args.thinking is None else args.thinking
    )
    defaults = tokenizer.sampling_defaults(thinking)
    sampling = {
        name: getattr(args, name) if getattr(args, name) is not None else value
        for name, value in defaults.items()
    }
    temperature, top_p = sampling["temperature"], sampling["top_p"]
    top_k, presence_penalty = sampling["top_k"], sampling["presence_penalty"]
    try:
        validate_sampling(temperature, top_k, top_p, presence_penalty)
    except ValueError as error:
        parser.error(str(error))
    if args.max_new_tokens is not None and args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive")
    if args.dflash_path is not None and multimodal:
        parser.error("--dflash-path does not support multimodal input")
    if args.mtp and multimodal:
        parser.error("--mtp does not support multimodal input")
    if args.yarn_factor is not None and (not args.yarn or args.yarn_factor < 1.0):
        parser.error("--yarn-factor requires --yarn and must be at least 1")
    if args.reasoning_effort and not thinking:
        parser.error("--reasoning-effort requires thinking mode")
    if args.reasoning_effort and not tokenizer.supports_reasoning_effort:
        parser.error("this model's chat template does not support --reasoning-effort")
    rng = np.random.default_rng(args.seed)

    rope_scaling = None
    if args.yarn:
        rope_scaling = {"rope_type": "yarn"}
        if args.yarn_factor is not None:
            rope_scaling["factor"] = args.yarn_factor
    runner_options = {"rope_scaling": rope_scaling} if rope_scaling else {}
    if args.weight_quantization:
        runner_options["weight_quantization"] = args.weight_quantization
    if args.dflash_path is not None:
        runner_options["dflash_path"] = args.dflash_path
    if args.mtp:
        runner_options["use_mtp"] = True
    if args.vision_path is not None:
        runner_options["vision_path"] = args.vision_path
    runner = create_text_runner(
        args.model_dir,
        device=args.device,
        cache_capacity=args.cache_capacity,
        prefill_chunk_size=args.prefill_chunk_size,
        **runner_options,
    )
    system = args.system
    if args.coding_agent:
        from warp_nn.runtime.services.agent_context import coding_system_prompt

        try:
            system = coding_system_prompt(
                system,
                workspace=workspace_session,
                direct_root=args.trusted_folder if direct_state else None,
                open_images=open_images,
                directory_prompt=directory_prompt is not None,
                read_only=args.sandbox_read_only,
            )
        except (OSError, ValueError) as error:
            parser.error(f"could not load project instructions: {error}")
    messages = [] if system is None else [{"role": "system", "content": system}]
    chat_dir = args.chat_dir
    if workspace_session:
        chat_dir = (
            chat_dir / workspace_session.directory.name
            if chat_dir is not None
            else workspace_session.directory / "chats"
        )
    elif direct_state:
        chat_dir = (
            chat_dir / f"direct-{direct_state.name}"
            if chat_dir
            else direct_state / "chats"
        )
    session_store = ChatSessionStore(args.model_dir, chat_dir)
    session_id = session_store.new_id()
    save_warning = None

    def save_session():
        nonlocal save_warning
        try:
            path = session_store.save(session_id, messages)
        except (OSError, TypeError, ValueError) as error:
            warning = str(error)
            if warning != save_warning:
                print(f"[Could not save chat: {error}]")
                save_warning = warning
            return None
        save_warning = None
        return path

    pending_media = []
    cached_ids = []
    cached_media_count = 0
    chat_encoder = ChatEncodingCache(tokenizer)
    shell = "unsafe" if args.unsafe_shell else "sandbox"
    from warp_nn.runtime.services.sandbox import SandboxLimits

    coding_tools = (
        CodingTools(
            args.trusted_folder,
            shell=shell,
            limits=SandboxLimits(
                memory_bytes=args.sandbox_memory_gib * 1024**3,
                workspace_bytes=args.sandbox_workspace_gib * 1024**3,
            ),
            read_only=args.sandbox_read_only,
            open_images=open_images,
            directory_prompt=directory_prompt,
            state_dir=(
                workspace_session.directory / "logs"
                if workspace_session
                else direct_state / "logs"
                if direct_state
                else None
            ),
        )
        if args.coding_agent
        else None
    )
    if workspace_session:
        cleanup.callback(_review_workspace, workspace_session)
    cleanup.callback(save_session)
    if coding_tools:
        cleanup.callback(coding_tools.close)

    recent = []
    if args.resume_workspace:
        recent = session_store.list_sessions()
        if recent:
            session_id = str(recent[0]["id"])
            messages = _continue_history(session_store.load(session_id), system)
            print(f"Resumed: {recent[0].get('title') or session_id}")
        try:
            workspace_session.mark_used()
        except OSError as error:
            print(f"[Could not update workspace recency: {error}]")
    if (
        args.resume_workspace
        and coding_tools
        and coding_tools.checkpoint
        and not recent
    ):
        messages.append(
            {
                "role": "user",
                "content": "Progress from the prior workspace session:\n"
                + coding_tools.checkpoint,
                "_agent_compaction": True,
            }
        )

    print(
        "Enter /new for a fresh conversation, /resume to reopen one, or /help for commands."
    )
    print(f"Chats are saved automatically in {session_store.directory}.")
    print(
        f"Sampling: temperature={temperature:g}, top_p={top_p:g}, top_k={top_k}, "
        f"presence_penalty={presence_penalty:g}; thinking={'on' if thinking else 'off'}."
    )
    if processor:
        print(
            "Use /image PATH to queue an image, or /image PATH QUESTION to ask "
            "about it immediately."
        )
        if hasattr(processor, "audio_config"):
            print("Nemotron Omni also accepts /audio PATH and /video PATH.")
        print("Use /media to list queued attachments or /clear-media to remove them.")
    print("Press Esc to stop a response and return to user input.")
    if os.name == "nt":
        print("Press Ctrl-Z then Enter at an empty prompt to save and close the chat.")
    else:
        print("Press Ctrl-D at an empty prompt to save and close the chat.")
    print(
        "The first response may spend a few minutes compiling Warp kernels with no GPU activity."
    )
    if coding_tools:
        print(f"Coding project: {coding_tools.root}")
        if args.prompt is None:
            print(
                "While working, type and press Enter to steer or Alt+Enter to queue a follow-up."
            )
        if directory_prompt is not None:
            print("External folder requests open a desktop approval dialog.")
        if not coding_tools.shell_available:
            print(
                "Sandboxed shell unavailable on this host; command execution is disabled."
            )
    prompts = iter([args.prompt]) if args.prompt is not None else None
    steering, followups = deque(), deque()
    input_draft = ""
    last_context = None
    encode_options = {
        "enable_thinking": thinking,
        "tools": coding_tools.schemas if coding_tools else None,
        "reasoning_effort": args.reasoning_effort,
    }

    context_limit = compaction_limit(args.cache_capacity, args.max_new_tokens)

    def compact_context(prompt_length=None, cancelled=None):
        nonlocal cached_media_count, last_context, chat_encoder
        trial_encoder = ChatEncodingCache(tokenizer)
        prepared = None

        def encode(items):
            nonlocal prepared
            prepared = _prepare_chat_prompt(
                processor, trial_encoder, items, encode_options, [], cancelled
            )
            return prepared[0]

        if prompt_length is None:
            prompt_length = len(encode(messages))
        checkpoint = coding_tools.checkpoint if coding_tools else ""
        compacted = compact_messages(
            messages, encode, min(context_limit, prompt_length - 1), checkpoint
        )
        if compacted is None and prompt_length >= args.cache_capacity:
            compacted = compact_messages(
                messages, encode, args.cache_capacity - 1, checkpoint
            )
        if compacted is None:
            return None
        archive_dir = session_store.directory / "archives"
        archive_dir.mkdir(parents=True, exist_ok=True, mode=0o700)
        archive = archive_dir / f"{session_id}-{time.time_ns()}.json"
        archive.write_text(
            json.dumps(messages, ensure_ascii=False, default=str), encoding="utf-8"
        )
        archive.chmod(0o600)
        messages[:] = compacted
        cached_ids.clear()
        cached_media_count = 0
        last_context = len(prepared[0])
        chat_encoder = trial_encoder
        save_session()
        print(f"[Context compacted; full history retained in {archive}.]")
        return prepared

    if prompts is None:
        _enable_command_completion(
            cleanup,
            multimodal=processor is not None,
            omni=hasattr(processor, "audio_config"),
            coding=coding_tools is not None,
        )
    while True:
        try:
            if steering:
                prompt = "\n\n".join(steering)
                steering.clear()
            elif followups:
                prompt = followups.popleft()
            else:
                prompt = (
                    next(prompts) if prompts is not None else _read_prompt(input_draft)
                ).strip()
                input_draft = ""
        except (EOFError, KeyboardInterrupt, StopIteration):
            print()
            break
        if not prompt:
            continue
        if prompt in ("/quit", "/exit"):
            break
        if prompt == "/help":
            _help(
                processor is not None,
                hasattr(processor, "audio_config"),
                coding_tools is not None,
            )
            continue
        if prompt == "/resume" or prompt.startswith("/resume "):
            save_session()
            document = _resume_session(session_store, prompt)
            if document is None:
                continue
            messages = (
                _continue_history(document, system)
                if workspace_session or direct_state
                else _portable_history(document)
            )
            last_context = None
            session_id = str(document["id"])
            pending_media.clear()
            cached_ids.clear()
            cached_media_count = 0
            chat_encoder.reset()
            saved_model = str(document.get("model", ""))
            print(f"Resumed: {document.get('title') or session_id}")
            if saved_model and saved_model != session_store.model:
                print(
                    f"Note: this chat was created with {Path(saved_model).name}; "
                    f"it will continue with {Path(session_store.model).name}."
                )
            continue
        if prompt == "/session":
            print(f"Chat: {session_id} · Model: {Path(session_store.model).name}")
            if last_context is not None:
                print(
                    f"Last prompt: {last_context:,} / {args.cache_capacity:,} context tokens"
                )
            if workspace_session:
                print(f"Workspace: {workspace_session.directory}")
            continue
        if prompt == "/diff" and workspace_session:
            _review_workspace(workspace_session, show_changes=True)
            continue
        if prompt == "/compact":
            try:
                if not compact_context():
                    print(
                        "There is no older exchange to compact, or the retained prompt exceeds the available context."
                    )
            except (OSError, ValueError) as error:
                print(f"[Could not compact context: {error}]")
            continue
        if prompt in ("/clear", "/new"):
            save_session()
            session_id = session_store.new_id()
            messages = [] if system is None else [{"role": "system", "content": system}]
            pending_media.clear()
            last_context = None
            cached_ids.clear()
            cached_media_count = 0
            chat_encoder.reset()
            print("Started a new chat. The previous chat remains saved.")
            continue

        if coding_tools and (prompt == "/file" or prompt.startswith("/file ")):
            try:
                path, question = _parse_media_command(prompt, "file")
            except ValueError as error:
                print(error)
                continue
            result = coding_tools.execute(
                "read_file", {"path": str(path), "line_end": 100}
            )
            if result.startswith("Error:"):
                print(result)
                continue
            excerpt = result[:6000]
            if len(result) > len(excerpt):
                excerpt += "\n[Excerpt truncated; use read_file for more.]"
            prompt = f"{question or 'Review this file.'}\n\nFile excerpt from {str(path)!r}:\n{excerpt}"

        if prompt in ("/images", "/media"):
            selected = (
                [item for item in pending_media if item[0] == "image"]
                if prompt == "/images"
                else pending_media
            )
            if selected:
                print("Attachments queued for the next message:")
                for kind, path in selected:
                    print(f"  {kind}: {path}")
            else:
                print("No matching attachments are queued.")
            continue
        if prompt in ("/clear-images", "/clear-media"):
            if prompt == "/clear-images":
                pending_media[:] = [
                    item for item in pending_media if item[0] != "image"
                ]
            else:
                pending_media.clear()
            print("Queued attachments cleared.")
            continue
        media_kind = next(
            (
                kind
                for kind in ("image", "audio", "video")
                if prompt == f"/{kind}" or prompt.startswith(f"/{kind} ")
            ),
            None,
        )
        if media_kind is not None:
            if processor is None:
                print(
                    "Media input is disabled; restart with --vision-path "
                    "MMPROJ.gguf or --multimodal."
                )
                continue
            if media_kind != "image" and not hasattr(processor, "audio_config"):
                print(f"/{media_kind} is supported by Nemotron Omni only.")
                continue
            try:
                media_path, question = _parse_media_command(prompt, media_kind)
            except ValueError as error:
                print(error)
                continue
            if not media_path.is_file():
                print(f"Media file not found: {media_path}")
                continue
            pending_media.append((media_kind, media_path.resolve()))
            if not question:
                print(f"Queued {media_kind}: {pending_media[-1][1]}")
                continue
            prompt = question

        content = _media_message(prompt, pending_media) if pending_media else prompt
        pending_media.clear()
        messages.append({"role": "user", "content": content})
        save_session()
        monitor = (
            _EscapeMonitor(steering, followups, input_draft)
            if coding_tools and prompts is None
            else _EscapeMonitor()
        )
        with monitor as cancel:
            for tool_round in range(args.max_tool_rounds):
                try:
                    token_ids, multimodal_prompt = _prepare_chat_prompt(
                        processor,
                        chat_encoder,
                        messages,
                        encode_options,
                        cached_ids,
                        cancelled=cancel.cancelled.is_set,
                    )
                    if len(token_ids) > context_limit:
                        prepared = compact_context(
                            len(token_ids), cancel.cancelled.is_set
                        )
                        if prepared is not None:
                            token_ids, multimodal_prompt = prepared
                except PromptCancelled:
                    cached_ids.clear()
                    cached_media_count = 0
                    chat_encoder.reset()
                    print("[Cancelled.]")
                    break
                last_context = len(token_ids)
                if len(token_ids) >= args.cache_capacity:
                    if tool_round == 0:
                        messages.pop()
                        save_session()
                    print(
                        "The conversation no longer fits in the KV cache; use /clear or a larger --cache-capacity."
                    )
                    break
                print("Assistant: ", end="", flush=True)
                prefix_is_cached = (
                    bool(cached_ids) and token_ids[: len(cached_ids)] == cached_ids
                )
                media_count = (
                    len(multimodal_prompt.media) if multimodal_prompt is not None else 0
                )
                if processor is not None and multimodal_prompt is None:
                    media_count = cached_media_count
                interruptible = getattr(runner, "interruptible_prefill", None)
                try:
                    with (
                        interruptible(cancel.cancelled.is_set)
                        if interruptible is not None
                        else nullcontext()
                    ):
                        if prefix_is_cached and media_count == cached_media_count:
                            logits = runner.append(token_ids[len(cached_ids) :])
                        elif multimodal_prompt is not None and multimodal_prompt.media:
                            logits = runner.prefill_multimodal(multimodal_prompt)
                        else:
                            logits = runner.prefill(token_ids)
                        if cancel.cancelled.is_set():
                            raise PromptCancelled()
                except PromptCancelled:
                    cached_ids.clear()
                    cached_media_count = 0
                    chat_encoder.reset()
                    print("[Cancelled.]")
                    break
                cached_ids = list(token_ids)
                cached_media_count = media_count
                cache_limit = args.cache_capacity - len(token_ids)
                generation_limit = (
                    cache_limit
                    if args.max_new_tokens is None
                    else min(args.max_new_tokens, cache_limit)
                )
                generated, message, calls = _generate(
                    runner,
                    tokenizer,
                    logits,
                    generation_limit,
                    temperature,
                    cached_ids,
                    tool_marker=tokenizer.tool_call_start if coding_tools else None,
                    top_p=top_p,
                    top_k=top_k,
                    presence_penalty=presence_penalty,
                    rng=rng,
                    cancelled=cancel.cancelled.is_set,
                    use_dflash=args.dflash_path is not None,
                    use_mtp=args.mtp,
                    hide_reasoning=thinking,
                    tools=coding_tools.schemas if coding_tools else None,
                )
                if processor is None or callable(
                    getattr(tokenizer, "encode_chat_suffix", None)
                ):
                    chat_encoder.extend_raw(generated)
                print()
                if cancel.cancelled.is_set():
                    _save_partial_reply(
                        messages, message, tokenizer.generation_prefix(thinking)
                    )
                    save_session()
                    cached_ids.clear()
                    chat_encoder.reset()
                    print("[Cancelled.]")
                    break
                completed = bool(generated) and is_eos_token(tokenizer, generated[-1])
                if not completed:
                    cached_ids.clear()
                    chat_encoder.reset()
                if len(generated) == generation_limit and not completed:
                    limit_option = (
                        "--cache-capacity"
                        if generation_limit == cache_limit
                        else "--max-new-tokens"
                    )
                    print(
                        f"[Stopped at the {generation_limit}-token limit; increase {limit_option} or use /clear.]"
                    )
                if not completed:
                    _save_partial_reply(
                        messages, message, tokenizer.generation_prefix(thinking)
                    )
                    save_session()
                    break
                if not calls:
                    messages.append(message)
                    save_session()
                    break
                tool_calls = []
                for call in calls:
                    call_id = f"call_{uuid4().hex}"
                    arguments = json.dumps(
                        call["arguments"], ensure_ascii=False, separators=(",", ":")
                    )
                    tool_calls.append(
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": call["name"], "arguments": arguments},
                        }
                    )
                message["tool_calls"] = tool_calls
                messages.append(message)
                save_session()
                for call, tool_call in zip(calls, tool_calls):
                    if steering:
                        message.pop("_raw_token_ids", None)
                        repair_interrupted_tool_calls(
                            messages,
                            reason="Skipped after user steering. This tool was not executed.",
                        )
                        cached_ids.clear()
                        chat_encoder.reset()
                        save_session()
                        break
                    print(
                        f"[tool] {call['name']}({json.dumps(call['arguments'], ensure_ascii=False)})"
                    )
                    result = coding_tools.execute(
                        call["name"],
                        call["arguments"],
                        cancelled=cancel.cancelled.is_set,
                    )
                    if isinstance(result, OpenedImage):
                        text = f"Opened image {result.name!r}."
                        _show_tool_result(text)
                        result = _media_message(text, [("image", result.snapshot)])
                    else:
                        _show_tool_result(result)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tool_call["id"],
                            "content": result,
                        }
                    )
                    save_session()
                    if cancel.cancelled.is_set():
                        message.pop("_raw_token_ids", None)
                        repair_interrupted_tool_calls(messages)
                        cached_ids.clear()
                        cached_media_count = 0
                        chat_encoder.reset()
                        save_session()
                        print("[Cancelled.]")
                        break
                if cancel.cancelled.is_set() or steering:
                    break
                if tool_round == args.max_tool_rounds - 1:
                    print(f"[Stopped after {args.max_tool_rounds} tool rounds.]")
        if monitor.cancelled.is_set():
            steering.clear()
            followups.clear()
            input_draft = ""
        else:
            input_draft = monitor.draft


if __name__ == "__main__":
    main()
