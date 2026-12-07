# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open the shared Warp-NN chat in a desktop browser window."""

import argparse
import base64
import os
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import threading
from urllib.parse import urlsplit
import webbrowser


class DesktopTools:
    """Share file tools with the authenticated local chat window."""

    names = {"list_files", "read_file", "open_image", "request_directory"}

    def __init__(self, tools):
        self.tools = tools
        self.schemas = [
            entry for entry in tools.schemas if entry["function"]["name"] in self.names
        ]
        self.enabled = {entry["function"]["name"] for entry in self.schemas}
        self.lock = threading.Lock()

    def execute(self, request):
        from warp_nn.runtime.services.coding_tools import OpenedImage

        name, arguments = request.get("name"), request.get("arguments")
        if (
            not isinstance(name, str)
            or name not in self.enabled
            or not isinstance(arguments, dict)
        ):
            return "Error: unsupported desktop tool call"
        with self.lock:
            result = self.tools.execute(name, arguments)
            if isinstance(result, OpenedImage):
                png = base64.b64encode(result.snapshot.read_bytes()).decode("ascii")
                return [
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{png}"},
                    },
                    {"type": "text", "text": f"Opened image {result.name!r}."},
                ]
        return result


def find_app_browser():
    """Find a browser that supports a Chromium app window."""
    names = ("google-chrome", "chromium", "chromium-browser", "microsoft-edge")
    for name in names:
        if executable := shutil.which(name):
            return executable
    for variable in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        if root := os.environ.get(variable):
            for relative in (
                "Microsoft/Edge/Application/msedge.exe",
                "Google/Chrome/Application/chrome.exe",
            ):
                executable = Path(root) / relative
                if executable.is_file():
                    return str(executable)
    for name in ("Google Chrome", "Microsoft Edge"):
        executable = Path("/Applications") / f"{name}.app/Contents/MacOS/{name}"
        if executable.is_file():
            return str(executable)
    return None


def open_chat(url, *, own_window=False):
    browser = find_app_browser()
    if browser:
        profile = []
        if own_window:
            state = Path(
                os.environ.get("LOCALAPPDATA")
                or os.environ.get("XDG_STATE_HOME")
                or Path.home() / ".local/state"
            )
            profile = [f"--user-data-dir={state / 'warp-nn' / 'chat-browser'}"]
        return subprocess.Popen(
            [
                browser,
                *profile,
                "--no-first-run",
                "--disable-background-mode",
                f"--app={url}",
            ]
        )
    if not webbrowser.open(url):
        print(f"Open {url} in your browser.", flush=True)
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "model_dir",
        nargs="?",
        type=Path,
        default=Path(
            os.environ.get(
                "WARP_NN_QWEN4_MODEL",
                Path.home() / "Models/warp-nn/Qwen/Qwen4-35B-A3B-FP8",
            )
        ),
    )
    parser.add_argument(
        "--url", help="Open the chat page of an existing Warp-NN server"
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--cache-capacity", type=int, default=32768)
    parser.add_argument("--max-tokens", type=int, default=4096)
    args = parser.parse_args(argv)
    if args.url:
        url = urlsplit(args.url)
        if url.scheme not in ("http", "https") or not url.hostname:
            parser.error("--url requires an HTTP or HTTPS server URL")
        open_chat(url._replace(path="/", query="", fragment="").geturl())
        return

    if __package__:
        from .openai_server import main as serve
    else:
        from openai_server import main as serve

    from warp_nn.runtime.services.coding_tools import (
        CodingTools,
        desktop_directory_prompt,
    )

    key = secrets.token_urlsafe(32)
    with tempfile.TemporaryDirectory(prefix="warp-nn-desktop-") as directory:
        state = Path(directory)
        workspace = state / "workspace"
        workspace.mkdir()
        prompt = desktop_directory_prompt() if os.open in os.supports_dir_fd else None
        tools = (
            CodingTools(
                workspace,
                shell="none",
                state_dir=state / "state",
                open_images=True,
                directory_prompt=prompt,
            )
            if prompt
            else None
        )

        def show(server):
            if tools is not None:
                server.desktop_tools = DesktopTools(tools)
            window = open_chat(
                f"http://127.0.0.1:{server.server_port}/#key={key}", own_window=True
            )
            if window is not None:

                def close_server():
                    window.wait()
                    server.shutdown()

                threading.Thread(target=close_server, daemon=True).start()

        try:
            serve(
                [
                    str(args.model_dir.expanduser()),
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(args.port),
                    "--device",
                    args.device,
                    "--cache-capacity",
                    str(args.cache_capacity),
                    "--max-new-tokens",
                    str(args.max_tokens),
                    "--no-thinking",
                    "--api-key",
                    key,
                ],
                on_ready=show,
            )
        finally:
            if tools is not None:
                tools.close()


if __name__ == "__main__":
    main()
