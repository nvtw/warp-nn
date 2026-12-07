#!/usr/bin/env bash
set -euo pipefail

repo=/home/twidmer/Documents/git/warp-nn
model=/home/twidmer/.lmstudio/models/unsloth/Muse-Glimmer-30B-GGUF
ncu=/usr/local/cuda-13.2/bin/ncu
python_bin="$repo/.venv/bin/python"
report=/tmp/warp_nn_muse_suffix100k_full_attention
summary="${report}.txt"
probe=$(mktemp /tmp/warp_nn_muse_suffix100k.XXXXXX.py)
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
suffix = tokenizer.encode(" the" * 1100)[:1024]
runner = create_text_runner(
    model,
    cache_capacity=102400,
    prefill_chunk_size=1024,
    use_cublas=False,
)
for profile in (False, True):
    runner.reset()
    runner.sequence_length = 100000
    if profile:
        cudart = ctypes.CDLL("libcudart.so")
        if cudart.cudaProfilerStart() != 0:
            raise RuntimeError("cudaProfilerStart failed")
    runner.append(suffix)
    wp.synchronize_device(runner.device)
    if profile and cudart.cudaProfilerStop() != 0:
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
    --launch-skip 3 \
    --launch-count 1 \
    --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    --section LaunchStats \
    --section Occupancy \
    --section SourceCounters \
    --export "$report" \
    "$python_bin" "$probe"
"$ncu" \
    --import "${report}.ncu-rep" \
    --page details \
    --print-details all >"$summary"
chmod 0644 "${report}.ncu-rep" "$summary"
echo "Nsight Compute report: ${report}.ncu-rep"
echo "Text summary: $summary"
