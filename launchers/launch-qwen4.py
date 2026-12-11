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
                "--title=Qwen4 Coding Agent — Choose a workspace",
                f"--filename={Path.home()}{os.sep}",
            ],
            stdout=subprocess.PIPE,
            text=True,
            check=False,
        )
        return result.stdout.rstrip("\n") if result.returncode == 0 else ""
    return input("Folder for the Qwen4 coding workspace (blank to cancel): ").strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("chat", "image", "agent", "gui", "agent-gui"))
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
    if mode in ("gui", "agent-gui"):
        from examples.qwen_gui import main as gui

        args = [str(model)]
        if mode == "agent-gui":
            session = os.environ.get("WARP_NN_QWEN4_SESSION")
            if session:
                args.extend(("--resume-workspace", session))
            else:
                folder = choose_workspace()
                if not folder:
                    return
                args.extend(("--trusted-folder", folder))
        return gui(args)

    args = [str(model), "--cache-capacity", "131072" if mode == "agent" else "32768"]
    if mode != "chat":
        args.append("--multimodal")
    if mode == "agent":
        args.extend(("--coding-agent", "--reasoning-effort", "low"))
        session = os.environ.get("WARP_NN_QWEN4_SESSION")
        if session:
            args.extend(
                ("--resume-workspace", str(Path(session).expanduser().resolve()))
            )
        else:
            folder = choose_workspace()
            if not folder:
                return
            path = Path(folder).expanduser().resolve()
            if not path.is_dir():
                parser.error(f"Workspace folder does not exist: {path}")
            args.extend(("--trusted-folder", str(path)))
    else:
        args.append("--no-thinking")

    from examples.qwen_chat import main as chat

    chat(args)


if __name__ == "__main__":
    main()
