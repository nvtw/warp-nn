# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import subprocess
import sys

import numpy as np
import pytest

from warp_nn.runtime.formats.image import write_png_rgb8
from warp_nn.runtime.services.coding_tools import (
    CodingTools,
    OpenedImage,
    direct_workspace,
)


def test_coding_tools_read_search_write_and_edit(tmp_path):
    tools = CodingTools(tmp_path)
    assert tools.execute(
        "write_file", {"path": "src/code.py", "content": "alpha\nbeta\n"}
    ).startswith("Wrote")
    assert "2 | beta" in tools.execute(
        "read_file", {"path": "src/code.py", "line_start": 2}
    )
    assert "code.py:1:alpha" in tools.execute(
        "search_files", {"query": "ALPHA", "path": "src"}
    )
    assert tools.execute(
        "edit_file", {"path": "src/code.py", "old_text": "beta", "new_text": "gamma"}
    ).startswith("Edited")
    assert (tmp_path / "src" / "code.py").read_text() == "alpha\ngamma\n"
    assert "src/code.py" in tools.execute(
        "list_files", {"path": ".", "pattern": "*.py"}
    )


def test_coding_tools_reject_paths_outside_trusted_folder(tmp_path):
    tools = CodingTools(tmp_path / "workspace")
    tools.root.mkdir()
    assert tools.execute("read_file", {"path": "../outside.txt"}).startswith(
        "Error: path is outside"
    )


def test_coding_tools_cancel_search(tmp_path):
    tools = CodingTools(tmp_path)
    tools._rg = None
    (tmp_path / "text.txt").write_text("text", encoding="utf-8")
    result = tools.execute("search_files", {"query": "text"}, cancelled=lambda: True)
    assert result == "Error: search cancelled"


def test_coding_tools_run_command(tmp_path):
    result = CodingTools(tmp_path, shell="unsafe").execute(
        "run_command", {"command": "echo hello"}
    )
    assert result.startswith("Exit code: 0")
    assert "hello" in result


def test_coding_tools_hide_unavailable_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "warp_nn.runtime.services.coding_tools.is_sandbox_available", lambda: False
    )
    tools = CodingTools(tmp_path)
    assert "run_command" not in {schema["function"]["name"] for schema in tools.schemas}
    assert "unknown tool" in tools.execute("run_command", {"command": "echo hello"})


def test_coding_tools_use_available_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "warp_nn.runtime.services.coding_tools.is_sandbox_available", lambda: True
    )
    monkeypatch.setattr(
        "warp_nn.runtime.services.coding_tools.run_sandboxed",
        lambda command, root, timeout, **kwargs: subprocess.CompletedProcess(
            command, 0, "hello", ""
        ),
    )
    result = CodingTools(tmp_path).execute("run_command", {"command": "echo hello"})
    assert result.startswith("Exit code: 0\nhello")


def test_coding_tools_fallback_search_does_not_follow_external_symlinks(tmp_path):
    outside = tmp_path / "private.txt"
    outside.write_text("private-needle")
    root = tmp_path / "workspace"
    root.mkdir()
    (root / "escape.txt").symlink_to(outside)
    tools = CodingTools(root, shell="none")
    tools._rg = None
    assert tools.execute("search_files", {"query": "private-needle"}) == "(no matches)"
    assert tools.execute(
        "write_file", {"path": "escape.txt", "content": "bad"}
    ).startswith("Wrote")
    assert not (root / "escape.txt").is_symlink()
    assert outside.read_text() == "private-needle"


def test_open_image_attaches_an_immutable_workspace_png(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    tools = CodingTools(
        root, shell="none", state_dir=tmp_path / "state", open_images=True
    )
    image = root / "test.png"
    write_png_rgb8(image, np.zeros((2, 2, 3), dtype=np.uint8))
    pixels = image.read_bytes()
    opened = tools.execute("open_image", {"path": "test.png"})
    assert isinstance(opened, OpenedImage)
    image.write_bytes(b"changed")
    assert opened.snapshot.read_bytes() == pixels
    assert tools.execute("open_image", {"path": "test.png"}).startswith("Error:")
    (root / "outside.png").symlink_to(opened.snapshot)
    assert tools.execute("open_image", {"path": "outside.png"}).startswith("Error:")
    assert tools.execute("open_image", {"path": str(opened.snapshot)}).startswith(
        "Error:"
    )
    tools.close()


def test_directory_approval_grants_session_reads_without_copying(tmp_path):
    root = tmp_path / "workspace"
    root.mkdir()
    external = tmp_path / "outside"
    external.mkdir()
    document = external / "notes.txt"
    document.write_text("approved content")
    write_png_rgb8(external / "probe.png", np.zeros((2, 2, 3), dtype=np.uint8))
    (external / "link.txt").symlink_to(tmp_path / "not-approved.txt")
    (tmp_path / "not-approved.txt").write_text("private content")
    answers = iter((False, True))
    requests = []

    def approve(path, reason):
        requests.append((path, reason))
        return next(answers)

    tools = CodingTools(root, open_images=True, directory_prompt=approve)
    request = {"path": str(external), "reason": "Inspect the documents"}
    assert "not granted" in tools.execute("request_directory", request)
    assert tools.execute("read_file", {"path": str(document)}).startswith("Error:")
    assert "access granted" in tools.execute("request_directory", request)
    assert requests == [(external, request["reason"])] * 2
    assert "notes.txt" in tools.execute("list_files", {"path": str(external)})
    assert "approved content" in tools.execute("read_file", {"path": str(document)})
    assert isinstance(
        tools.execute("open_image", {"path": str(external / "probe.png")}), OpenedImage
    )
    assert tools.execute("read_file", {"path": str(external / "link.txt")}).startswith(
        "Error:"
    )
    assert tools.execute(
        "write_file", {"path": str(document), "content": "bad"}
    ).startswith("Error:")
    assert not list(root.iterdir())
    assert document.read_text() == "approved content"
    tools.close()

    automatic = CodingTools(
        root,
        shell="none",
        directory_prompt=lambda path, reason: (requests.append((path, reason)) or True),
    )
    assert "notes.txt" in automatic.execute("list_files", {"path": str(external)})
    assert requests[-1][0] == external
    assert "approved content" in automatic.execute("read_file", {"path": str(document)})
    assert len(requests) == 3
    automatic.close()


def test_coding_example_requires_explicit_root_and_sandbox(tmp_path, monkeypatch):
    from examples.coding_agent import main

    monkeypatch.setattr(
        "examples.qwen_chat.create_tokenizer",
        lambda *args: pytest.fail("model loaded before validation"),
    )
    with pytest.raises(SystemExit) as error:
        main(["unused-model"], coding_agent=True)
    assert error.value.code == 2
    with pytest.raises(SystemExit) as error:
        main(
            ["unused-model", "--trusted-folder", str(tmp_path), "--unsafe-shell"],
            coding_agent=True,
        )
    assert error.value.code == 2
    monkeypatch.setattr(
        "warp_nn.runtime.services.sandbox.is_sandbox_available", lambda: False
    )
    with pytest.raises(SystemExit) as error:
        main(["unused-model", "--trusted-folder", str(tmp_path)], coding_agent=True)
    assert error.value.code == 2


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="requires Linux Bash")
def test_direct_mode_requires_acknowledgment_and_keeps_account_access(
    tmp_path, monkeypatch
):
    project = tmp_path / "project"
    project.mkdir()
    monkeypatch.setenv("WARP_NN_STATE_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("TEST_DIRECT_WORKSPACE", "account environment")
    monkeypatch.setattr("sys.stdin.isatty", lambda: False)
    with pytest.raises(ValueError, match="confirm direct access"):
        with direct_workspace(project):
            pytest.fail("unacknowledged direct access")
    with direct_workspace(project, acknowledged=True) as (root, state):
        with pytest.raises(ValueError, match="already using"):
            with direct_workspace(project, acknowledged=True):
                pytest.fail("duplicate direct session")
        tools = CodingTools(root, shell="unsafe", state_dir=state / "logs")
        try:
            assert tools.execute(
                "write_file", {"path": "in-place.txt", "content": "original"}
            ).startswith("Wrote")
            assert "Exit code: 0" in tools.execute(
                "run_command",
                {"command": 'printf "%s" "$TEST_DIRECT_WORKSPACE" > ../outside.txt'},
            )
            assert (project / "in-place.txt").read_text() == "original"
            assert (tmp_path / "outside.txt").read_text() == "account environment"
            running = tools.execute(
                "run_command", {"command": "sleep 30", "wait_seconds": 0}
            )
            job = running.split()[2].rstrip(".")
            assert "command cancelled" in tools.execute(
                "cancel_command", {"job_id": job}
            )
        finally:
            tools.close()
