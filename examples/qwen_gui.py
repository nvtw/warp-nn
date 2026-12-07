# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Qwen chat window using Python's Tk desktop toolkit."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
from queue import Empty, Queue
import re
from textwrap import shorten
import threading
import time
from urllib.request import Request, urlopen

try:
    import tkinter as tk
    from tkinter import filedialog, font, messagebox, ttk
except ImportError:
    tk = None


INK = "#202c2e"
MUTED = "#526464"
PAPER = "#f9f7f1"
WHITE = "#fffdf8"
LINE = "#d9ded4"
SIDEBAR = "#193637"
SIDEBAR_TEXT = "#f0f1e8"
SIDEBAR_MUTED = "#c2d3cc"
ACCENT = "#b94a34"
ACCENT_ACTIVE = "#a53f2c"
USER = "#e5efea"
MAX_PNG_BYTES = 4 * 1024 * 1024
DEFAULT_MODEL = Path.home() / "Models" / "warp-nn" / "Qwen" / "Qwen4-35B-A3B-FP8"


class GenerationStopped(Exception):
    pass


def read_attachment(path: Path) -> str:
    with path.open("rb") as image:
        data = image.read(MAX_PNG_BYTES + 1)
    if not data.startswith(b"\x89PNG\r\n\x1a\n") or len(data) > MAX_PNG_BYTES:
        raise ValueError("Choose a PNG image up to 4 MiB.")
    return "data:image/png;base64," + base64.b64encode(data).decode("ascii")


def message_text(message):
    content = message.get("content") or ""
    if not isinstance(content, list):
        return content
    return "\n".join(part["text"] for part in content if part.get("type") == "text")


def local_backend(args):
    from warp_nn.runtime import (
        ChatCompletions,
        QwenMultimodalProcessor,
        create_text_runner,
        create_tokenizer,
    )

    runner = create_text_runner(
        args.model_dir, device=args.device, cache_capacity=args.cache_capacity
    )
    tokenizer = create_tokenizer(args.model_dir)
    model = args.model_dir.name
    service = ChatCompletions(
        model,
        runner,
        tokenizer,
        max_new_tokens=args.max_tokens,
        multimodal_processor=QwenMultimodalProcessor(tokenizer),
    )
    return model, service.complete


def remote_backend(args):
    if __package__:
        from .openai_client import _base_url, _json_request
    else:
        from openai_client import _base_url, _json_request

    url = _base_url(args.url)
    model = (
        args.model_id or _json_request(url + "/models", args.api_key)["data"][0]["id"]
    )
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    def complete(request, emit):
        query = Request(
            url + "/chat/completions",
            data=json.dumps({**request, "model": model, "stream": True}).encode(),
            headers=headers,
        )
        message = {"role": "assistant", "content": ""}
        done = False
        with urlopen(query, timeout=3600) as response:
            for line in response:
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if "error" in event:
                    raise RuntimeError(event["error"].get("message", "Server error."))
                emit(event)
                for choice in event.get("choices", ()):
                    delta = choice.get("delta", {})
                    for key in ("content", "reasoning_content"):
                        if delta.get(key):
                            message[key] = message.get(key, "") + delta[key]
        if not done:
            raise RuntimeError("The connection closed before the response finished.")
        return {"choices": [{"message": message}]}

    return model, complete


def demo_backend(_args):
    def complete(_request, emit):
        text = (
            "The desktop interface is running in demo mode. Connect a model to "
            "generate an answer.\n\n"
            "You can try selecting text, attaching a PNG, or starting a new chat."
        )
        for word in text.split(" "):
            time.sleep(0.035)
            emit({"choices": [{"delta": {"content": word + " "}}]})
        return {"choices": [{"message": {"role": "assistant", "content": text}}]}

    return "Qwen4 · Demo", complete


class ChatWorker:
    """Keep model and network work off the window thread."""

    def __init__(self, args):
        self.args = args
        self.jobs = Queue()
        self.events = Queue()
        self.cancel = threading.Event()
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self):
        factory = (
            demo_backend
            if self.args.demo
            else remote_backend
            if self.args.url
            else local_backend
        )
        try:
            model, complete = factory(self.args)
        except Exception as error:
            self.events.put(("startup_error", str(error)))
            return
        self.events.put(("ready", model))
        while (request := self.jobs.get()) is not None:
            try:
                result = complete(request, self._stream)
                message = result["choices"][0]["message"]
                if self.cancel.is_set():
                    raise GenerationStopped
            except GenerationStopped:
                self.events.put(("stopped", None))
            except Exception as error:
                self.events.put(("error", str(error)))
            else:
                self.events.put(("complete", message))

    def _stream(self, event):
        if self.cancel.is_set():
            raise GenerationStopped
        for choice in event.get("choices", ()):
            delta = choice.get("delta", {})
            if text := delta.get("content"):
                self.events.put(("delta", text))
            elif delta.get("reasoning_content"):
                self.events.put(("thinking", None))


class ChatWindow:
    def __init__(self, root, args):
        self.root = root
        self.args = args
        self.worker = ChatWorker(args)
        self.store = None
        self.model = None
        self.messages = []
        self.pending = None
        self.attachment = None
        self.session = None
        self.sessions = []
        self.histories = {}
        self.titles = {}
        self.status = tk.StringVar(
            value="Connecting…" if args.url else "Loading checkpoint…"
        )
        self.thinking = tk.BooleanVar()
        root.title("Qwen4 Chat")
        root.geometry("1080x760")
        root.minsize(700, 540)
        root.configure(bg=PAPER)
        root.protocol("WM_DELETE_WINDOW", self._close)
        family = font.nametofont("TkDefaultFont").actual("family")
        self.regular = (family, 11)
        self.small = (family, 10)
        self.bold = (family, 11, "bold")
        self._build()
        root.after(30, self._drain)

    @staticmethod
    def _button(parent, text, command, *, primary=False, dark=False):
        bg = ACCENT if primary else "#27494a" if dark else WHITE
        fg = "white" if primary or dark else INK
        return tk.Button(
            parent,
            text=text,
            command=command,
            relief="flat",
            bd=0,
            padx=15,
            pady=9,
            bg=bg,
            fg=fg,
            activebackground=ACCENT_ACTIVE if primary else "#dbe8e1",
            activeforeground="white" if primary else INK,
            disabledforeground="#828c89",
            cursor="hand2",
            highlightthickness=0,
        )

    def _build(self):
        root = self.root
        sidebar = tk.Frame(root, bg=SIDEBAR, width=230)
        sidebar.pack(side="left", fill="y")
        sidebar.pack_propagate(False)
        tk.Label(
            sidebar,
            text="Qwen4",
            bg=SIDEBAR,
            fg=SIDEBAR_TEXT,
            font=(self.regular[0], 25, "bold"),
        ).pack(anchor="w", padx=22, pady=(27, 16))
        self.new = self._button(sidebar, "+  New chat", self._new, dark=True)
        self.new.pack(fill="x", padx=17)
        tk.Label(
            sidebar,
            text="Conversations",
            bg=SIDEBAR,
            fg=SIDEBAR_MUTED,
            font=self.small,
        ).pack(anchor="w", padx=22, pady=(30, 8))
        self.history = tk.Listbox(
            sidebar,
            bg=SIDEBAR,
            fg=SIDEBAR_TEXT,
            selectbackground="#365c59",
            selectforeground="white",
            bd=0,
            highlightthickness=0,
            activestyle="none",
            exportselection=False,
            font=self.regular,
        )
        self.history.pack(fill="both", expand=True, padx=17, pady=(0, 20))
        self.history.bind("<<ListboxSelect>>", self._select)

        main = tk.Frame(root, bg=PAPER)
        main.pack(side="left", fill="both", expand=True)
        header = tk.Frame(main, bg=PAPER)
        header.pack(fill="x", padx=26, pady=(18, 12))
        self.heading = tk.Label(
            header, text="New conversation", bg=PAPER, fg=INK, font=self.bold
        )
        self.heading.pack(anchor="w")
        self.model_name = tk.Label(header, text="", bg=PAPER, fg=MUTED, font=self.small)
        self.model_name.pack(anchor="w", pady=(3, 0))
        tk.Frame(main, bg=LINE, height=1).pack(fill="x")

        chat = tk.Frame(main, bg=PAPER)
        chat.pack(fill="both", expand=True)
        self.transcript = tk.Text(
            chat,
            state="disabled",
            wrap="word",
            bg=PAPER,
            fg=INK,
            height=8,
            padx=28,
            pady=20,
            spacing1=3,
            spacing3=3,
            bd=0,
            highlightthickness=0,
            font=self.regular,
            selectbackground="#c7dfd4",
            selectforeground=INK,
        )
        self.transcript.pack(side="left", expand=True, fill="both")
        scroll = ttk.Scrollbar(chat, orient="vertical", command=self.transcript.yview)
        scroll.pack(side="right", fill="y")
        self.transcript.configure(yscrollcommand=scroll.set)
        self.transcript.tag_configure(
            "hero", font=(self.regular[0], 24, "bold"), spacing1=34
        )
        self.transcript.tag_configure("muted", foreground=MUTED, font=self.small)
        self.transcript.tag_configure("author", font=self.bold, spacing1=14)
        self.transcript.tag_configure(
            "user", background=USER, lmargin1=18, lmargin2=18, rmargin=12
        )
        self.transcript.tag_configure(
            "code", background="#eaece5", font="TkFixedFont", lmargin1=12, lmargin2=12
        )

        bottom = tk.Frame(main, bg=PAPER)
        bottom.pack(fill="x", padx=24, pady=(6, 18))
        composer = tk.Frame(
            bottom,
            bg=WHITE,
            highlightbackground=LINE,
            highlightcolor="#98afa3",
            highlightthickness=1,
        )
        composer.pack(fill="x")
        self.chip = tk.Label(
            composer, bg=WHITE, fg=MUTED, font=self.small, cursor="hand2"
        )
        self.chip.bind("<Button-1>", lambda _event: self._remove_attachment())
        self.entry = tk.Text(
            composer,
            height=3,
            wrap="word",
            bg=WHITE,
            fg=INK,
            insertbackground=INK,
            bd=0,
            highlightthickness=0,
            padx=14,
            pady=10,
            font=self.regular,
        )
        self.entry.pack(fill="x")
        self.entry.bind("<Return>", self._enter)
        actions = tk.Frame(composer, bg=WHITE)
        actions.pack(fill="x", padx=8, pady=(0, 8))
        self.attach = self._button(actions, "+  Attach PNG", self._attach)
        self.attach.pack(side="left")
        tk.Checkbutton(
            actions,
            text="Think",
            variable=self.thinking,
            font=self.small,
            bg=WHITE,
            fg=INK,
            activebackground=WHITE,
            selectcolor=USER,
            highlightthickness=0,
        ).pack(side="left", padx=6)
        self.send = self._button(actions, "Send", self._send, primary=True)
        self.send.pack(side="right")
        self.stop = self._button(actions, "Stop", self._stop)
        self.stop.pack(side="right", padx=5)
        tk.Label(
            bottom,
            textvariable=self.status,
            bg=PAPER,
            fg=MUTED,
            font=self.small,
            anchor="w",
            wraplength=520,
        ).pack(fill="x", pady=(7, 0))
        self._render()
        self._controls()
        self.entry.focus_set()

    def _insert(self, text, tag=None):
        transcript = self.transcript
        transcript.configure(state="normal")
        transcript.insert("end", text, tag or ())
        transcript.configure(state="disabled")

    def _clear_from(self, index):
        self.transcript.configure(state="normal")
        self.transcript.delete(index, "end")
        self.transcript.configure(state="disabled")

    def _render(self):
        self._clear_from("1.0")
        if not self.messages:
            self._insert("What would you like to explore?\n", "hero")
            self._insert(
                "Write a message or attach a PNG to ask about an image.\n", "muted"
            )
        for message in self.messages:
            self._show_message(message)
        self.transcript.see("end")

    def _show_message(self, message):
        user = message["role"] == "user"
        self._insert("You\n" if user else "Qwen4\n", "author")
        if name := message.get("_attachment_name"):
            self._insert(f"Attached · {name}\n", "muted")
        text = message_text(message)
        if user:
            self._insert(text + "\n", "user")
        else:
            for index, chunk in enumerate(
                re.split(r"^\s*```[^\n]*\n?", text, flags=re.M)
            ):
                self._insert(chunk, "code" if index % 2 else None)
            self._insert("\n")
        self._insert("\n")

    def _controls(self):
        busy = self.pending is not None
        self.send.configure(state="normal" if self.model and not busy else "disabled")
        self.stop.configure(state="normal" if busy else "disabled")
        for control in (self.new, self.attach, self.history, self.entry):
            control.configure(state="disabled" if busy else "normal")

    def _enter(self, event):
        if event.state & 1:
            return None
        self._send()
        return "break"

    def _attach(self):
        path = filedialog.askopenfilename(
            parent=self.root, title="Attach a PNG", filetypes=[("PNG images", "*.png")]
        )
        if not path:
            return
        try:
            self.attachment = Path(path).name, read_attachment(Path(path))
        except (OSError, ValueError) as error:
            messagebox.showerror("Cannot attach image", str(error), parent=self.root)
            return
        self.chip.configure(text=f"{self.attachment[0]}  ×")
        self.chip.pack(before=self.entry, anchor="w", padx=14, pady=(8, 0))

    def _remove_attachment(self):
        if self.pending is None:
            self.attachment = None
            self.chip.pack_forget()

    def _send(self):
        if self.pending is not None or self.model is None:
            return
        text = self.entry.get("1.0", "end-1c").strip()
        if not text and self.attachment is None:
            return
        user = {"role": "user", "content": text}
        if self.attachment is not None:
            name, url = self.attachment
            user["_attachment_name"] = name
            user["content"] = [
                {"type": "text", "text": text},
                {"type": "image_url", "image_url": {"url": url}},
            ]
        if not self.messages:
            self._clear_from("1.0")
        self.transcript.mark_set("pending_start", "end-1c")
        self.transcript.mark_gravity("pending_start", "left")
        self._show_message(user)
        self.transcript.mark_set("answer_start", "end-1c")
        self.transcript.mark_gravity("answer_start", "left")
        self._insert("Qwen4\n", "author")
        self.transcript.see("end")
        self.pending = user
        self.status.set("Preparing response…")
        self._controls()
        self.worker.cancel.clear()
        self.worker.jobs.put(
            {
                "messages": [
                    {
                        key: value
                        for key, value in message.items()
                        if key != "_attachment_name"
                    }
                    for message in [*self.messages, user]
                ],
                "enable_thinking": self.thinking.get(),
                "max_completion_tokens": self.args.max_tokens,
            }
        )

    def _stop(self):
        self.worker.cancel.set()
        self.status.set("Stopping…")
        self.stop.configure(state="disabled")

    def _drain(self):
        chunks = []
        for _ in range(200):
            try:
                event, data = self.worker.events.get_nowait()
            except Empty:
                break
            if event == "delta":
                chunks.append(data)
            elif event == "thinking":
                if not self.worker.cancel.is_set():
                    self.status.set("Thinking…")
            else:
                chunks.clear()
                self._handle_event(event, data)
        if chunks and not self.worker.cancel.is_set():
            self._insert("".join(chunks))
            self.status.set("Responding…")
            self.transcript.see("end")
        self.root.after(30, self._drain)

    def _handle_event(self, event, data):
        if event == "ready":
            self.model = data
            self.model_name.configure(text=data)
            self.status.set("Demo mode" if self.args.demo else "Ready")
            self._init_store()
        elif event == "startup_error":
            self.status.set(f"Could not start: {data}")
        else:
            pending = self.pending
            self.pending = None
            if event == "complete":
                self.messages = [*self.messages, pending, data]
                self.entry.configure(state="normal")
                self.entry.delete("1.0", "end")
                self._remove_attachment()
                self.status.set("Ready")
                self._save()
                self._clear_from("answer_start")
                self._show_message(data)
                self.transcript.see("end")
            elif event == "stopped":
                self.status.set("Stopped. Your draft is still in the composer.")
            else:
                self.status.set(data or "Request failed.")
            if event != "complete":
                if self.messages:
                    self._clear_from("pending_start")
                else:
                    self._render()
        self._controls()

    def _init_store(self):
        if self.args.demo:
            return
        try:
            from warp_nn.runtime.chat import ChatSessionStore
            from warp_nn.utils.paths import application_state_dir
        except ImportError:
            return
        self.store = ChatSessionStore(
            self.args.model_dir if not self.args.url else self.model,
            application_state_dir() / "desktop-chats",
        )
        self._refresh_history()

    def _save(self):
        if self.session is None:
            self.session = (
                self.store.new_id() if self.store else str(len(self.histories))
            )
        self.histories[self.session] = self.messages
        if self.store is not None:
            try:
                self.store.save(self.session, self.messages)
            except (OSError, ValueError) as error:
                self.status.set(f"Could not save this chat: {error}")
        self._refresh_history()

    def _refresh_history(self):
        stored = self.store.list_sessions() if self.store else []
        titles = {item["id"]: item["title"] for item in stored}
        for session, messages in reversed(tuple(self.histories.items())):
            titles.setdefault(
                session,
                message_text(messages[0]).replace("\n", " ").strip()[:60]
                or "Image chat",
            )
        self.sessions = list(titles)
        self.titles = titles
        self.history.configure(state="normal")
        self.history.delete(0, "end")
        for index, (session, title) in enumerate(titles.items()):
            self.history.insert("end", shorten(title, width=27, placeholder="…"))
            if session == self.session:
                self.history.selection_set(index)
                self.heading.configure(text=title)

    def _select(self, _event):
        selection = self.history.curselection()
        if not selection or self.pending is not None:
            return
        session = self.sessions[selection[0]]
        try:
            messages = self.histories.get(session)
            if messages is None:
                messages = self.store.load(session)["messages"]
        except (OSError, ValueError) as error:
            self.status.set(f"Could not open this chat: {error}")
            return
        self.session, self.messages = session, messages
        self.heading.configure(text=self.titles[session])
        self._render()

    def _new(self):
        self.session = None
        self.messages = []
        self.history.selection_clear(0, "end")
        self.heading.configure(text="New conversation")
        self.entry.delete("1.0", "end")
        self._remove_attachment()
        self._render()
        self.entry.focus_set()
        if self.model:
            self.status.set("Demo mode" if self.args.demo else "Ready")

    def _close(self):
        self.worker.cancel.set()
        self.worker.jobs.put(None)
        self.root.destroy()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        type=Path,
        nargs="?",
        default=Path(os.environ.get("WARP_NN_QWEN4_MODEL", DEFAULT_MODEL)),
    )
    parser.add_argument("--url", help="Use an existing OpenAI-compatible server")
    parser.add_argument("--model-id", help="Model ID for a remote server")
    parser.add_argument("--api-key", default=os.environ.get("WARP_NN_API_KEY"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-capacity", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument(
        "--demo", action="store_true", help="Try the interface without running a model"
    )
    args = parser.parse_args(argv)
    args.model_dir = args.model_dir.expanduser().resolve()
    if args.max_tokens < 1 or args.cache_capacity < 1:
        parser.error("token limits must be positive")
    if tk is None:
        parser.exit(
            1, "Python's Tkinter module is required (python3-tk on Debian/Ubuntu).\n"
        )
    try:
        root = tk.Tk()
    except tk.TclError as error:
        parser.exit(1, f"Could not open a desktop window: {error}\n")
    ChatWindow(root, args)
    root.mainloop()


if __name__ == "__main__":
    main()
