#!/usr/bin/env bash
# Start the gfx1103 HIP llama-server with the verified Enpitsu-JA settings.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
WORK="${WORK_DIR:-$ROOT/.build-gfx1103}"
MODELS_DIR="${MODELS_DIR:-$HOME/models/qwen4-enpitsu-ja}"
SDK="${SDK:-$WORK/sdk}"
ROCM="${ROCM:-$SDK/opt/rocm}"
LLAMA_SERVER="${LLAMA_SERVER:-$WORK/build/bin/llama-server}"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
CTX="${CTX:-8192}"
THREADS="${THREADS:-8}"
NGL="${NGL:-999}"
NP="${NP:-1}"
DRAFT_N="${DRAFT_N:-3}"
USE_SHORTLIST="${USE_SHORTLIST:-1}"
API_KEY="${API_KEY:-}"

SHARD1="$MODELS_DIR/Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00001-of-00002.gguf"
SHARD2="$MODELS_DIR/Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00002-of-00002.gguf"
SHORTLIST="${SHORTLIST:-$ROOT/config/shortlist-ja-code.txt}"
MMPROJ="${MMPROJ:-$MODELS_DIR/mmproj-BF16.gguf}"
IMAGE_MIN_TOKENS="${IMAGE_MIN_TOKENS:-1024}"
IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"

[[ -x "$LLAMA_SERVER" ]] || { echo "llama-server not found: $LLAMA_SERVER (run scripts/build-hip-gfx1103.sh)" >&2; exit 1; }
[[ -f "$SHARD1" && -f "$SHARD2" ]] || { echo "Enpitsu model shards not found in $MODELS_DIR (run scripts/download-enpitsu.sh)" >&2; exit 1; }
[[ -d "$ROCM" ]] || { echo "isolated ROCm SDK not found: $ROCM (run scripts/build-hip-gfx1103.sh)" >&2; exit 1; }

if [[ "$HOST" != "127.0.0.1" && "$HOST" != "localhost" && "$HOST" != "::1" && -z "$API_KEY" && "${ALLOW_INSECURE:-0}" != "1" ]]; then
  echo "Refusing to bind non-loopback host without API_KEY. Set API_KEY or ALLOW_INSECURE=1." >&2
  exit 1
fi

export ROCM_PATH="$ROCM"
export HIP_PATH="$ROCM"
export LD_LIBRARY_PATH="$ROCM/lib:$ROCM/lib/llvm/lib:$SDK/usr/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ROCBLAS_TENSILE_LIBPATH="$ROCM/lib/rocblas/library"
export HSA_USE_SVM=0
export GPU_PINNED_MIN_XFER_SIZE=4194304

args=(
  "$LLAMA_SERVER"
  -m "$SHARD1"
  --host "$HOST" --port "$PORT"
  --alias enpitsu
  --no-webui --jinja
  -np "$NP" -c "$((CTX * NP))" -ngl "$NGL" -fa on -ctk q8_0 -ctv q8_0
  -b 2048 -ub 1024 --kv-unified -t "$THREADS"
  --checkpoint-pinned-mib 0 --no-cache-idle-slots --fit off
)
if [[ "$NP" -gt 1 ]]; then
  args+=(--kv-unified-per-slot "$CTX")
fi
if [[ -f "$MMPROJ" ]]; then
  args+=(--mmproj "$MMPROJ" --image-min-tokens "$IMAGE_MIN_TOKENS" --image-max-tokens "$IMAGE_MAX_TOKENS")
  if [[ "${MMPROJ_CPU:-0}" == "1" ]]; then
    args+=(--no-mmproj-offload)
  fi
else
  args+=(--no-mmproj)
fi
if [[ -n "$API_KEY" ]]; then
  args+=(--api-key "$API_KEY")
fi
if [[ "$DRAFT_N" -gt 0 ]]; then
  args+=(--spec-type draft-mtp --spec-draft-n-max "$DRAFT_N" --spec-draft-n-ubatch 1024)
  if [[ "$USE_SHORTLIST" == "1" && -f "$SHORTLIST" ]]; then
    args+=(--spec-draft-shortlist "$SHORTLIST" --spec-draft-shortlist-n 32768)
  fi
fi

exec "${args[@]}"
