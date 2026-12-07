# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Dependency-free model execution, checkpoint loading, and generation runtime."""

import json
from pathlib import Path

from warp_nn.runtime.formats.gguf import (
    GGUFArchive,
    find_gguf_files,
    gguf_tokenizer_data,
)
from warp_nn.runtime.kimodo.runner import (
    KimodoConfig,
    KimodoRunner,
    decode_motion_features,
    save_motion_npz,
)
from warp_nn.runtime.kimodo.constraints import KimodoConstraints
from warp_nn.runtime.kimodo.motion import (
    blend_motions,
    make_seamless_loop,
    retarget_soma30_motion,
)
from warp_nn.runtime.kimodo.quadruped import PanQuadrupedPlan, PanQuadrupedRetargeter
from warp_nn.runtime.kimodo.rigging import load_makehuman_soma30
from warp_nn.runtime.kimodo.viewer import write_motion_html
from warp_nn.runtime.llama.encoder import LLM2VecRunner, Llama3Tokenizer
from warp_nn.runtime.onnx_runtime import OnnxRuntime
from warp_nn.runtime.services.openai_server import ChatCompletions, OpenAIHTTPServer
from warp_nn.runtime.muse.glimmer import (
    MuseGlimmerRunner,
    MuseGlimmerTokenizer,
    parse_atem_tool_calls,
)
from warp_nn.runtime.nemotron.runner import NemotronHRunner
from warp_nn.runtime.nemotron.audio import NemotronAudioConfig
from warp_nn.runtime.nemotron.omni import (
    NemotronMultimodalProcessor,
    NemotronMultimodalPrompt,
)
from warp_nn.runtime.qwen.qwen3 import Qwen3OnnxRunner, sample_token
from warp_nn.runtime.tokenizers import Qwen3Tokenizer, parse_qwen_tool_calls
from warp_nn.runtime.qwen.qwen35 import Qwen35Runner
from warp_nn.runtime.qwen.qwen4 import Qwen4Runner
from warp_nn.runtime.qwen.tokenizer import Qwen4Tokenizer
from warp_nn.runtime.qwen.vision import (
    QwenMultimodalProcessor,
    QwenMultimodalPrompt,
    QwenVisionEncoder,
)
from warp_nn.runtime.skinning import (
    RiggedMesh,
    deform_rigged_mesh,
    load_rigged_mesh,
    normalize_skin_weights,
    save_rigged_mesh,
    skinning_transforms,
)


def create_text_runner(path, **kwargs):
    """Create the matching text runner for a supported local model directory."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    if (directory / "model.onnx").is_file():
        return Qwen3OnnxRunner(directory / "model.onnx", **kwargs)
    config_path = directory / "config.json"
    if not config_path.is_file():
        archive = GGUFArchive(find_gguf_files(path))
        runner_types = {
            "muse-glimmer": MuseGlimmerRunner,
            "qwen35": Qwen35Runner,
        }
        try:
            runner_type = runner_types[archive.metadata.get("general.architecture")]
        except KeyError as exc:
            raise ValueError("Unsupported GGUF model architecture") from exc
        return runner_type(path, **kwargs)
    config = json.loads(config_path.read_text(encoding="utf-8"))
    runner_types = {
        "muse_glimmer": MuseGlimmerRunner,
        "nemotron_h": NemotronHRunner,
        "qwen4_moe": Qwen4Runner,
        "qwen4_moe_text": Qwen4Runner,
    }
    model_type = config.get("model_type")
    if config.get("llm_config", {}).get("model_type") == "nemotron_h":
        model_type = "nemotron_h"
    runner_type = runner_types.get(model_type, Qwen35Runner)
    return runner_type(path, **kwargs)


def create_tokenizer(path):
    """Create the matching dependency-free tokenizer for a model directory."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    config_path = directory / "config.json"
    config = (
        json.loads(config_path.read_text(encoding="utf-8"))
        if config_path.is_file()
        else None
    )
    if config is not None and config.get("model_type") == "muse_glimmer":
        return MuseGlimmerTokenizer(directory)
    if config is not None and config.get("model_type") in (
        "qwen4_moe",
        "qwen4_moe_text",
    ):
        return Qwen4Tokenizer(
            directory, vocab_size=config.get("text_config", config).get("vocab_size")
        )
    if (
        (directory / "tokenizer.json").is_file()
        or (directory / "vocab.json").is_file()
        and (directory / "merges.txt").is_file()
    ):
        return Qwen3Tokenizer(directory)
    if not config_path.is_file():
        archive = GGUFArchive(find_gguf_files(path))
        if archive.metadata.get("general.architecture") == "muse-glimmer":
            return MuseGlimmerTokenizer(path)
        return Qwen3Tokenizer(gguf_tokenizer_data(archive.metadata))
    if not (directory / "tokenizer.json").is_file():
        archive = GGUFArchive(find_gguf_files(path))
        return Qwen3Tokenizer(gguf_tokenizer_data(archive.metadata))
    return Qwen3Tokenizer(directory)


def create_multimodal_processor(path):
    """Create the matching dependency-free multimodal chat processor."""
    path = Path(path)
    directory = path if path.is_dir() else path.parent
    config_path = directory / "config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if config.get("llm_config", {}).get("model_type") == "nemotron_h":
            return NemotronMultimodalProcessor(
                create_tokenizer(directory),
                NemotronAudioConfig.from_document(config),
                video_temporal_patch_size=int(
                    config.get("video_temporal_patch_size", 2)
                ),
                video_target_patches=int(
                    config.get("vision_config", {}).get(
                        "video_target_num_patches", 1024
                    )
                ),
            )
    return QwenMultimodalProcessor(create_tokenizer(path))


__all__ = [
    "GGUFArchive",
    "RiggedMesh",
    "KimodoConfig",
    "KimodoConstraints",
    "KimodoRunner",
    "LLM2VecRunner",
    "Llama3Tokenizer",
    "OnnxRuntime",
    "ChatCompletions",
    "OpenAIHTTPServer",
    "PanQuadrupedPlan",
    "PanQuadrupedRetargeter",
    "NemotronHRunner",
    "NemotronMultimodalProcessor",
    "NemotronMultimodalPrompt",
    "MuseGlimmerRunner",
    "MuseGlimmerTokenizer",
    "Qwen3OnnxRunner",
    "Qwen35Runner",
    "Qwen4Runner",
    "Qwen4Tokenizer",
    "Qwen3Tokenizer",
    "QwenMultimodalProcessor",
    "QwenMultimodalPrompt",
    "QwenVisionEncoder",
    "create_multimodal_processor",
    "create_text_runner",
    "create_tokenizer",
    "decode_motion_features",
    "deform_rigged_mesh",
    "blend_motions",
    "load_rigged_mesh",
    "load_makehuman_soma30",
    "make_seamless_loop",
    "normalize_skin_weights",
    "parse_atem_tool_calls",
    "parse_qwen_tool_calls",
    "save_motion_npz",
    "save_rigged_mesh",
    "skinning_transforms",
    "retarget_soma30_motion",
    "write_motion_html",
    "sample_token",
]
