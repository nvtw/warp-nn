#!/usr/bin/env bash
set -euo pipefail

repo=/home/twidmer/Documents/git/warp-nn
model=/home/twidmer/.lmstudio/models/esatapedico/Qwen3.8-27B-NVFP4-MTP-GGUF
draft=/home/twidmer/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4
ncu=/usr/local/cuda-13.2/bin/ncu
python_bin="$repo/.venv/bin/python"
report=/tmp/warp_nn_qwen_dflash_verifier_attention
probe=$(mktemp /tmp/warp_nn_qwen_dflash_verifier.XXXXXX.py)
trap 'rm -f "$probe"' EXIT

for path in "$repo" "$model" "$draft" "$ncu" "$python_bin"; do
    if [[ ! -e "$path" ]]; then
        echo "Missing required path: $path" >&2
        exit 1
    fi
done

if ! git -C "$repo" diff --quiet -- \
    warp_nn/runtime/kernels.py warp_nn/runtime/operators.py; then
    echo "Refusing to profile temporary attention edits; ask Codex to restore the clean source first." >&2
    exit 1
fi

cat >"$probe" <<'PY'
import ctypes

import warp as wp

from warp_nn.runtime import create_text_runner, create_tokenizer


MODEL = "/home/twidmer/.lmstudio/models/esatapedico/Qwen3.8-27B-NVFP4-MTP-GGUF"
DRAFT = "/home/twidmer/.cache/huggingface/hub/models--z-lab--Qwen3.8-27B-DFlash2/snapshots/50307d4c4cde6860d4eee73e2547cd786fe8e8a4"
CONTEXT = 249856
tokenizer = create_tokenizer(MODEL)
runner = create_text_runner(
    MODEL,
    cache_capacity=CONTEXT + 64,
    prefill_chunk_size=256,
    use_cublas=True,
    dflash_path=DRAFT,
)
prompt = tokenizer.encode_chat(
    [{"role": "user", "content": "Give one short greeting."}],
    enable_thinking=False,
)
token = runner.sample_greedy(runner.prefill(prompt))
runner.sequence_length = CONTEXT
runner.dflash.sequence_length = CONTEXT
for _ in range(4):
    output, _ = runner.decode_dflash(token)
    token = output[-1]
wp.synchronize_device(runner.device)

cudart = ctypes.CDLL("libcudart.so")
cudart.cudaProfilerStart()
runner.decode_dflash(token)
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
    --kernel-name 'regex:.*native_d256_gqa6_partial.*partial.*' \
    --launch-count 1 \
    --section SpeedOfLight \
    --section MemoryWorkloadAnalysis \
    --section LaunchStats \
    --section Occupancy \
    --export "$report" \
    "$python_bin" "$probe"
"$ncu" --import "${report}.ncu-rep" --page details --print-details all >"${report}.txt"
chmod 0644 "${report}.ncu-rep" "${report}.txt"
echo "Nsight Compute report: ${report}.ncu-rep"
echo "Text summary: ${report}.txt"
