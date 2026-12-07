#!/usr/bin/env bash
set -euo pipefail

repo=/home/twidmer/Documents/git/warp-nn
model=/home/twidmer/.lmstudio/models/unsloth/Muse-Glimmer-30B-GGUF
ncu=/usr/local/cuda-13.2/bin/ncu
python_bin="$repo/.venv/bin/python"
report=/tmp/warp_nn_muse_attention_249k
summary="${report}.txt"
probe=$(mktemp /tmp/warp_nn_muse_attention_probe.XXXXXX.py)
trap 'rm -f "$probe"' EXIT

for path in "$repo" "$model" "$ncu" "$python_bin"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing required path: $path" >&2
        exit 1
    fi
done

cat >"$probe" <<'PY'
import ctypes

import warp as wp
from warp_nn.runtime import create_text_runner, create_tokenizer

model = "/home/twidmer/.lmstudio/models/unsloth/Muse-Glimmer-30B-GGUF"
tokenizer = create_tokenizer(model)
runner = create_text_runner(
    model,
    cache_capacity=250000,
    prefill_chunk_size=64,
    use_cublas=False,
    rope_scaling={"rope_type": "yarn", "factor": 2.0},
)
prompt = tokenizer.encode_chat(
    [{"role": "user", "content": "Give one short greeting."}],
    enable_thinking=False,
)
logits = runner.prefill(prompt)
token = runner.sample_greedy(logits)
runner.sequence_length = 249000
for _ in range(3):
    runner.decode(token)
wp.synchronize_device(runner.device)
cudart = ctypes.CDLL("libcudart.so")
if cudart.cudaProfilerStart() != 0:
    raise RuntimeError("cudaProfilerStart failed")
runner.decode(token)
wp.synchronize_device(runner.device)
if cudart.cudaProfilerStop() != 0:
    raise RuntimeError("cudaProfilerStop failed")
PY

cd "$repo"
export PYTHONPATH="$repo"
"$ncu" \
    --force-overwrite \
    --target-processes all \
    --graph-profiling node \
    --profile-from-start off \
    --kernel-name 'regex:.*partitioned_gqa_attention.*partial.*' \
    --launch-count 8 \
    --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    --section LaunchStats \
    --section Occupancy \
    --export "$report" \
    "$python_bin" "$probe"
"$ncu" --import "${report}.ncu-rep" --page details --print-details all >"$summary"
chmod 0644 "${report}.ncu-rep" "$summary"
echo "Nsight Compute report: ${report}.ncu-rep"
echo "Text summary: $summary"
