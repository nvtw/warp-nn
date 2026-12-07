#!/usr/bin/env bash
set -u

launchers_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd) || exit
python_executable=${WARP_NN_QWEN4_PYTHON:-"$launchers_dir/../.venv/bin/python"}
if [[ ! -x "$python_executable" && -z ${WARP_NN_QWEN4_PYTHON:-} ]]; then
    python_executable=python3
fi

"$python_executable" -u "$launchers_dir/launch-qwen4.py" "$@"
status=$?
if (( status != 0 )) && [[ -t 0 ]]; then
    read -r -p "Press Enter to close. " _
fi
exit "$status"
