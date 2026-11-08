#!/bin/bash
# Download a Hugging Face model into the shared offline cache the VLM jobs read
# (MULTIAUX_HF_HOME), on the login node. Gated models (Gemma, Perception-LM) need
# a token: run `hf auth login` once yourself (it saves ~/.cache/huggingface/token);
# this script reads it from there, never from the cache directory.
#
#   bash scripts/multiaux/download_model.sh facebook/Perception-LM-8B
#
# Environment: MULTIAUX_HF_HOME (/storage/ice1/5/8/nsani3/hf_cache),
#   HF_TOKEN_PATH (~/.cache/huggingface/token), MULTIAUX_UV_CACHE_DIR, REVISION (main).
set -euo pipefail

MODEL_ID="${1:?usage: download_model.sh MODEL_ID}"
MULTIAUX_ROOT="${MULTIAUX_ROOT:-/storage/ice1/5/8/nsani3/multiaux}"
MULTIAUX_REPO="${MULTIAUX_REPO:-$MULTIAUX_ROOT/repo}"
export HF_HOME="${MULTIAUX_HF_HOME:-/storage/ice1/5/8/nsani3/hf_cache}"
export HF_TOKEN_PATH="${HF_TOKEN_PATH:-$HOME/.cache/huggingface/token}"
export HF_HUB_OFFLINE=0
export UV_CACHE_DIR="${MULTIAUX_UV_CACHE_DIR:-/storage/ice1/5/8/nsani3/xqc-baseline/cache/uv}"
REVISION="${REVISION:-main}"

if command -v module >/dev/null 2>&1; then
    module load uv 2>/dev/null || true
fi
command -v uv >/dev/null 2>&1 || { echo "uv not found (module load uv)" >&2; exit 1; }
[ -s "$HF_TOKEN_PATH" ] || echo "WARNING: no token at $HF_TOKEN_PATH; gated models will fail (run: hf auth login)" >&2

cd "$MULTIAUX_REPO"
env -u VIRTUAL_ENV uv run --isolated --project src/observer_env python - "$MODEL_ID" "$REVISION" <<'EOF'
import sys
from huggingface_hub import snapshot_download

model_id, revision = sys.argv[1], sys.argv[2]
path = snapshot_download(model_id, revision=revision,
                         allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt", "*.jinja"])
print("DOWNLOADED", model_id, "->", path)
import transformers
print("transformers", transformers.__version__)
EOF
