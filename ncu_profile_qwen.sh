#!/usr/bin/env bash
set -euo pipefail

repo=/home/twidmer/Documents/git/warp-nn
model=/home/twidmer/.lmstudio/models/esatapedico/Qwen3.8-27B-NVFP4-MTP-GGUF
ncu=/usr/local/cuda-13.2/bin/ncu
python_bin="$repo/.venv/bin/python"
report=/tmp/warp_nn_qwen_nvfp4_projection
summary="${report}.txt"
probe=$(mktemp /tmp/warp_nn_ncu_probe.XXXXXX.py)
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

model = "/home/twidmer/.lmstudio/models/esatapedico/Qwen3.8-27B-NVFP4-MTP-GGUF"
tokenizer = create_tokenizer(model)
runner = create_text_runner(
    model,
    cache_capacity=4096,
    prefill_chunk_size=64,
    use_cublas=True,
)
prompt = tokenizer.encode_chat(
    [{"role": "user", "content": "Give one short greeting."}],
    enable_thinking=False,
)
logits = runner.prefill(prompt)
token = runner.sample_greedy(logits)
runner.sequence_length = 1024
for _ in range(3):
    runner.decode(token)
wp.synchronize_device(runner.device)

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
runner.decode(token)
cudart.cudaProfilerStop()
wp.synchronize_device(runner.device)
PY

cd "$repo"
export PYTHONPATH="$repo"
"$ncu" \
    --force-overwrite \
    --target-processes all \
    --graph-profiling node \
    --profile-from-start off \
    --kernel-name 'regex:.*nvfp4_mma_linear.*kernel.*' \
    --launch-count 12 \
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
