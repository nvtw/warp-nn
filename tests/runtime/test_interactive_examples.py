# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES
# SPDX-License-Identifier: Apache-2.0

from examples.ace_step_chat import _parser as ace_parser
from collections import deque
from examples.interactive import TerminalProgress, output_path, parse_toggle
from examples.qwen_chat import _EscapeMonitor
from examples.qwen_image_chat import _parser as image_parser


def test_generation_examples_share_interactive_defaults(tmp_path, capsys):
    assert ace_parser().parse_args(["model"]).auto_open
    assert ace_parser().parse_args(["model"]).progress
    assert image_parser().parse_args(["model"]).auto_open
    image_args = image_parser().parse_args(["model"])
    assert image_args.progress
    assert image_args.num_images == 4
    assert parse_toggle("", True) is False
    assert parse_toggle("on", False) is True
    assert parse_toggle("off", True) is False

    first = output_path(tmp_path, "A bright summer anthem!", ".wav")
    first.touch()
    second = output_path(tmp_path, "A bright summer anthem!", ".wav")
    assert first.name.endswith("-a-bright-summer-anthem.wav")
    assert second.name.endswith("-a-bright-summer-anthem-2.wav")

    progress = TerminalProgress("Diffusion", width=4)
    progress(0, 2)
    progress(2, 2)
    assert capsys.readouterr().out.endswith("2/2\n")


def test_terminal_busy_input_distinguishes_steering_and_followups():
    steering, followups = deque(), deque()
    monitor = _EscapeMonitor(steering, followups)
    for key in "Use pytestx\x7f\nDocument it\x1b\r/queue Add tests\n\x1b[A":
        monitor._key(key)
    assert list(steering) == ["Use pytest"]
    assert list(followups) == ["Document it", "Add tests"]
    assert not monitor.cancelled.is_set()
