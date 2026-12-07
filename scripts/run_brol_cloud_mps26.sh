#!/usr/bin/env bash
# Run BROL with the CUDA launch geometry verified against the original RTX 5060 run.
set -euo pipefail

if (( $# == 0 )); then
    printf 'Usage: %s /path/to/locked/python SCRIPT [ARGS...]\n' "$0" >&2
    exit 2
fi

private_dir=$(mktemp -d "${TMPDIR:-/tmp}/brol-mps26.XXXXXXXX")
export CUDA_MPS_PIPE_DIRECTORY="$private_dir/pipe"
export CUDA_MPS_LOG_DIRECTORY="$private_dir/logs"
mkdir "$CUDA_MPS_PIPE_DIRECTORY" "$CUDA_MPS_LOG_DIRECTORY"

nvidia-cuda-mps-control -d
stop_mps() {
    printf 'quit\n' | timeout 10s nvidia-cuda-mps-control || true
}
trap stop_mps EXIT

export CUDA_MPS_ACTIVE_THREAD_PERCENTAGE=23
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
"$1" - <<'PY'
import torch

properties = torch.cuda.get_device_properties(0)
assert torch.__version__ == "2.11.0+cu128" and torch.version.cuda == "12.8"
assert properties.multi_processor_count == 26, properties
print(f"MPS effective SMs: {properties.multi_processor_count} on {properties.name}", flush=True)
PY

"$@"
