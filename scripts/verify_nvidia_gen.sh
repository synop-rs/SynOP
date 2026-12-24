#!/usr/bin/env bash
# One-command NVIDIA GPU Generation Verification & Benchmark Runner for SynOP.
# Usage on any new NVIDIA machine (H100 / H200 / B200 / A100 / L40S / RTX 4090 / T4):
#   bash scripts/verify_nvidia_gen.sh [--skip-build] [--skip-matrix]
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SKIP_BUILD=0
SKIP_MATRIX=0
for arg in "$@"; do
  case "$arg" in
    --skip-build) SKIP_BUILD=1 ;;
    --skip-matrix) SKIP_MATRIX=1 ;;
  esac
done

# 1. Detect Python & Rust environment
if [[ -f "$HOME/.cargo/env" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/.cargo/env"
fi

if [[ -n "${SYNOP_PYTHON:-}" ]]; then
  PY="$SYNOP_PYTHON"
elif [[ -x "/venv/main/bin/python" ]]; then
  PY="/venv/main/bin/python"
else
  PY="$(command -v python3)"
fi
VENV_DIR="$(cd "$(dirname "$PY")/.." && pwd)"

# Preload PyTorch's libgomp if present (avoids TLS static-block conflict with Rust OpenMP)
TORCH_GOMP="$("$PY" -c 'import os, torch; p=os.path.join(os.path.dirname(torch.__file__), "lib", "libgomp.so.1"); print(p if os.path.exists(p) else "")' 2>/dev/null || true)"
if [[ -n "$TORCH_GOMP" ]]; then
  export LD_PRELOAD="${TORCH_GOMP}${LD_PRELOAD:+:$LD_PRELOAD}"
fi

echo "=== [SynOP NVIDIA Gen Verifier] ==="
echo "Repo:   $REPO_DIR"
echo "Python: $PY"
nvidia-smi --query-gpu=index,name,compute_cap,memory.total --format=csv,noheader

# 2. Release build via maturin
if [[ "$SKIP_BUILD" -eq 0 ]]; then
  echo "--- [Stage 0] Building SynOP release wheel ---"
  cd "$REPO_DIR"
  MATURIN_BIN="${VENV_DIR}/bin/maturin"
  if [[ ! -x "$MATURIN_BIN" ]]; then
    MATURIN_BIN="$(command -v maturin)"
  fi
  VIRTUAL_ENV="$VENV_DIR" "$MATURIN_BIN" develop --release
fi

# Always run Python from /tmp to avoid shadowing installed editable package
cd /tmp

# 3. Stage 1: Hardware Generation Probe
echo "--- [Stage 1] Running NVIDIA Generation Probe ---"
PROBE_OUT="$("$PY" -u "$REPO_DIR/benchmarks/gpu_gen_probe.py")"
echo "$PROBE_OUT"
OUT_DIR="$(echo "$PROBE_OUT" | awk -F= '/^SYNOP_HW_OUT_DIR=/{print $2}' | tail -n 1)"
mkdir -p "$OUT_DIR"

# 4. Stage 2: Autograd, CudaGraph, Checkpoint & 18 Extended Backward Ops E2E
echo "--- [Stage 2] Running Track 2 E2E (CudaGraph, checkpoint, 14 ext-arch bwd) ---"
"$PY" -u "$REPO_DIR/tests/test_track2_e2e.py"

# 5. Stage 3: Full 117-row 11-DType 5-Metric Single-GPU Matrix
if [[ "$SKIP_MATRIX" -eq 0 ]]; then
  echo "--- [Stage 3] Running Full 117-Row 5-Metric Single-GPU Matrix ---"
  "$PY" -u "$REPO_DIR/benchmarks/arch_5metric_matrix.py" \
    --out-md "$OUT_DIR/arch_matrix.md" \
    --out-json "$OUT_DIR/arch_matrix.json"
fi

# 6. Stage 4: Multi-GPU SPMD 8-DType 25-Row Matrix + DDP/FSDP2/PP-1F1B/DCP E2E (when >= 2 GPUs)
GPU_COUNT="$("$PY" -c 'import torch; print(torch.cuda.device_count())')"
if [[ "$GPU_COUNT" -ge 2 ]]; then
  echo "--- [Stage 4] Detected ${GPU_COUNT} GPUs: Running 2-GPU 8-DType SPMD Matrix & E2E ---"
  "$PY" -u "$REPO_DIR/benchmarks/dist_2gpu_benchmark.py" \
    --out-md "$OUT_DIR/dist_2gpu_matrix.md" \
    --out-json "$OUT_DIR/dist_2gpu_matrix.json"
  "$PY" -u "$REPO_DIR/tests/test_sm120_final_e2e.py"
else
  echo "--- [Stage 4] Single GPU detected: Skipping multi-GPU SPMD suite ---"
fi

echo "=== [SynOP NVIDIA Gen Verifier COMPLETE] Reports saved in: $OUT_DIR ==="
