# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Open the shared Warp-NN chat in a desktop browser window."""

import argparse
import base64
from contextlib import ExitStack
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

    def __init__(self, tools, *, workspace=None, system=None, direct_id=None):
        self.tools = tools
        self.workspace = workspace
        self.system = system
        self.direct_id = direct_id
        self.schemas = [
            entry
            for entry in tools.schemas
            if workspace or direct_id or entry["function"]["name"] in self.names
        ]
        self.enabled = {entry["function"]["name"] for entry in self.schemas}
        self.lock = threading.Lock()
        self.cancelled = threading.Event()
        self.closed = False

    def describe(self):
        return {
            "tools": self.schemas,
            "system": self.system,
            "workspace": self.workspace.directory.name
            if self.workspace
            else self.direct_id,
            "direct": self.direct_id is not None,
            "review": self.workspace is not None,
            "root": str(self.tools.root) if self.workspace or self.direct_id else None,
        }

    def close(self):
        self.closed = True
        self.cancelled.set()
        self.tools.cancel_jobs()
        with self.lock:
            self.tools.close()
            if self.workspace:
                try:
                    patch = self.workspace.review()
                    print(f"Review changes in {patch}.", flush=True)
                except (OSError, ValueError) as error:
                    print(f"Could not write workspace review: {error}", flush=True)

    def execute(self, request):
        from warp_nn.runtime.services.coding_tools import OpenedImage

        if request.get("action") == "cancel":
            self.cancelled.set()
            self.tools.cancel_jobs()
            return "Stopped."
        if request.get("action") == "review" and self.workspace:
            with self.lock:
                patch = self.workspace.review()
            return f"Review patch: {patch}\nEdited files: {self.workspace.root}"
        name, arguments = request.get("name"), request.get("arguments")
        if (
            not isinstance(name, str)
            or name not in self.enabled
            or not isinstance(arguments, dict)
        ):
            return "Error: unsupported desktop tool call"
        with self.lock:
            if self.closed:
                return "Error: desktop session closed"
            self.cancelled.clear()
            result = self.tools.execute(
                name, arguments, cancelled=self.cancelled.is_set
            )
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
    if os.environ.get("WSL_DISTRO_NAME") and (explorer := shutil.which("explorer.exe")):
        subprocess.Popen([explorer, url])
    elif not webbrowser.open(url):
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
    coding = parser.add_mutually_exclusive_group()
    coding.add_argument(
        "--trusted-folder", type=Path, help="Start coding in a disposable copy"
    )
    coding.add_argument(
        "--resume-workspace", type=Path, help="Reopen a retained coding workspace"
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
    args = parser.parse_args(argv)
    if args.confirm_direct_access and not args.unsafe_shell:
        parser.error("--confirm-direct-access requires --unsafe-shell")
    if args.unsafe_shell and (
        args.url or args.resume_workspace or not args.trusted_folder
    ):
        parser.error(
            "--unsafe-shell requires --trusted-folder and a new local coding session"
        )
    if args.url:
        if args.trusted_folder or args.resume_workspace:
            parser.error("coding options require the local inference server")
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
        direct_workspace,
    )

    key = secrets.token_urlsafe(32)
    with ExitStack() as cleanup:
        coding_workspace = None
        direct_id = None
        system = None
        prompt = desktop_directory_prompt() if os.open in os.supports_dir_fd else None
        if args.unsafe_shell:
            from warp_nn.runtime.services.agent_context import coding_system_prompt

            try:
                workspace, direct_state = cleanup.enter_context(
                    direct_workspace(
                        args.trusted_folder, acknowledged=args.confirm_direct_access
                    )
                )
                direct_id = f"direct-{direct_state.name}"
                state = direct_state / "logs"
                system = coding_system_prompt(
                    direct_root=workspace,
                    open_images=True,
                    directory_prompt=prompt is not None,
                )
            except (OSError, ValueError) as error:
                parser.error(str(error))
        elif args.trusted_folder or args.resume_workspace:
            from warp_nn.runtime.services.agent_context import coding_system_prompt
            from warp_nn.runtime.services.sandbox import is_sandbox_available

            if not is_sandbox_available():
                parser.error(
                    "sandboxed coding needs Linux or WSL with Landlock ABI >= 6, libseccomp and Bash"
                )
            from warp_nn.runtime.services.workspace_session import WorkspaceSession

            try:
                coding_workspace = (
                    WorkspaceSession(args.resume_workspace.expanduser())
                    if args.resume_workspace
                    else WorkspaceSession.create(
                        args.trusted_folder, parent=WorkspaceSession.state_directory()
                    )
                )
                cleanup.callback(coding_workspace.close)
                system = coding_system_prompt(
                    workspace=coding_workspace,
                    open_images=True,
                    directory_prompt=prompt is not None,
                )
                coding_workspace.mark_used()
            except (OSError, ValueError) as error:
                parser.error(str(error))
            workspace = coding_workspace.root
            state = coding_workspace.directory / "logs"
            print(f"Disposable workspace: {workspace}", flush=True)
        else:
            state = Path(
                cleanup.enter_context(
                    tempfile.TemporaryDirectory(prefix="warp-nn-desktop-")
                )
            )
            workspace = state / "workspace"
            workspace.mkdir()
            state /= "state"
        backend = (
            DesktopTools(
                CodingTools(
                    workspace,
                    shell="unsafe"
                    if direct_id
                    else "sandbox"
                    if coding_workspace
                    else "none",
                    state_dir=state,
                    open_images=True,
                    directory_prompt=prompt,
                ),
                workspace=coding_workspace,
                system=system,
                direct_id=direct_id,
            )
            if coding_workspace or direct_id or prompt
            else None
        )
        if backend:
            cleanup.callback(backend.close)

        def show(server):
            if backend is not None:
                server.desktop_tools = backend
            suffix = "&coding=1" if coding_workspace or direct_id else ""
            window = open_chat(
                f"http://127.0.0.1:{server.server_port}/#key={key}{suffix}",
                own_window=True,
            )
            if window is not None:

                def close_server():
                    window.wait()
                    server.shutdown()

                threading.Thread(target=close_server, daemon=True).start()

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


if __name__ == "__main__":
    main()
