"""Shared options for the Qwen4 desktop, shell, and batch launchers."""

import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys


def choose_workspace():
    configured = os.environ.get("WARP_NN_QWEN4_WORKSPACE")
    if configured:
        return configured
    zenity = shutil.which("zenity")
    if zenity and (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        result = subprocess.run(
            [
                zenity,
                "--file-selection",
                "--directory",
                "--title=Qwen4 — Choose a project for sandboxed coding",
                f"--filename={Path.home()}{os.sep}",
            ],
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
        return result.stdout.rstrip("\n") if result.returncode == 0 else ""
    return input("Project to copy into a sandbox (blank to cancel): ").strip()


def coding_workspace_args(parser):
    if session := os.environ.get("WARP_NN_QWEN4_SESSION"):
        return ["--resume-workspace", str(Path(session).expanduser().resolve())]
    folder = choose_workspace()
    if not folder:
        return None
    path = Path(folder).expanduser().resolve()
    if not path.is_dir():
        parser.error(f"Project folder does not exist: {path}")
    return ["--trusted-folder", str(path)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=("chat", "image", "agent", "gui", "agent-gui", "api")
    )
    mode = parser.parse_args().mode
    model = (
        Path(
            os.environ.get(
                "WARP_NN_QWEN4_MODEL",
                Path.home() / "Models" / "warp-nn" / "Qwen" / "Qwen4-35B-A3B-FP8",
            )
        )
        .expanduser()
        .resolve()
    )
    if not (model / "config.json").is_file():
        parser.error(
            f"Qwen4 checkpoint not found at {model}. Set WARP_NN_QWEN4_MODEL to its folder."
        )
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    if mode == "api":
        from examples.openai_server import main as serve

        return serve([str(model)])

    workspace = coding_workspace_args(parser) if mode in ("agent", "agent-gui") else []
    if workspace is None:
        return
    if mode in ("gui", "agent-gui"):
        from examples.qwen_gui import main as gui

        return gui([str(model), *workspace])

    args = [str(model), "--cache-capacity", "131072" if mode == "agent" else "32768"]
    if mode != "chat":
        args.append("--multimodal")
    if mode == "agent":
        args.extend(("--coding-agent", "--reasoning-effort", "low", *workspace))
    else:
        args.append("--no-thinking")

    from examples.qwen_chat import main as chat

    chat(args)


if __name__ == "__main__":
    main()
