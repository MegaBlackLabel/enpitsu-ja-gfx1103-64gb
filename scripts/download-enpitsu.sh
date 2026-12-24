#!/usr/bin/env bash
# Download the Enpitsu-JA v2.1 Q4_K_M GGUF shards and verify SHA-256.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-$HOME/models/qwen4-enpitsu-ja}"
BASE_URL="https://huggingface.co/yasono-enpitsu/Qwen4-35B-A3B-Enpitsu-JA/resolve/main"
mkdir -p "$MODELS_DIR"

fetch() {
  local name="$1" sha="$2"
  local dest="$MODELS_DIR/$name"
  if [[ -f "$dest" ]] && (cd "$MODELS_DIR" && printf '%s  %s\n' "$sha" "$name" | sha256sum -c - >/dev/null 2>&1); then
    echo "OK (already verified): $name"
    return
  fi
  echo "Downloading: $name"
  curl -fL -C - --retry 5 --retry-delay 5 --progress-bar -o "$dest" "$BASE_URL/$name"
  (cd "$MODELS_DIR" && printf '%s  %s\n' "$sha" "$name" | sha256sum -c -)
}

fetch "Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00001-of-00002.gguf" \
  "0440c9d7527de0e4d0afd4c7e19b0bc2fd4afa511b419d9e4df3faf626e83adf"
fetch "Qwen4-35B-A3B-Enpitsu-JA-v2.1-Q4_K_M-00002-of-00002.gguf" \
  "4efe6316660dd33f098820555c7f94b5c4d8c895421185b228314be08c8fd651"
fetch "mmproj-BF16.gguf" \
  "0b6ddbf8bf4aa1ed9534457cd2cb694b16bea0914410e41c454dc6938018237e"

echo "Model files are in: $MODELS_DIR"
echo "Optional: the author also offers a separate Q8_0 PLE file (21.76 GB)."
