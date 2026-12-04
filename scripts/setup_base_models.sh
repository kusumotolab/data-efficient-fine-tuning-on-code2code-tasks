#!/usr/bin/env bash
# Download the three base models from the Hugging Face Hub into $D2C_BASE_MODEL_DIR
# (default: models/base/) and apply the DeepSeek tokenizer patch
# (models/tokenizer_patch/deepseek-coder-6.7b-instruct/README.md).
#
# usage: scripts/setup_base_models.sh [llama|deepseek|qwen ...]   (default: all three)
# Uses the `hf` CLI of the uv environment (huggingface_hub, dependency group `experiments`;
# set HF=/path/to/hf to use another one) and needs about 45 GB of disk space.
# CodeLlama is gated: accept its licence on the Hub and run `uv run hf auth login` first.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST="${D2C_BASE_MODEL_DIR:-models/base}"
if [[ -n "${HF:-}" ]]; then HF_CMD=("$HF"); else HF_CMD=(uv run --locked --group experiments hf); fi

declare -A NAME=( [llama]=codellama-7b-instruct-hf [deepseek]=deepseek-coder-6.7b-instruct [qwen]=qwen2.5-coder-7b-instruct )
declare -A HUB=(  [llama]=codellama/CodeLlama-7b-Instruct-hf [deepseek]=deepseek-ai/deepseek-coder-6.7b-instruct [qwen]=Qwen/Qwen2.5-Coder-7B-Instruct )

MODELS=("$@")
[[ ${#MODELS[@]} -eq 0 ]] && MODELS=(llama deepseek qwen)

for key in "${MODELS[@]}"; do
    [[ -n "${NAME[$key]:-}" ]] || { echo "unknown model '$key' (llama | deepseek | qwen)" >&2; exit 1; }
    target="$DEST/${NAME[$key]}"
    echo "=== ${HUB[$key]} -> $target"
    "${HF_CMD[@]}" download "${HUB[$key]}" --local-dir "$target"
    if [[ "$key" == deepseek ]]; then
        patch=models/tokenizer_patch/deepseek-coder-6.7b-instruct
        mkdir -p "$target/tokenizer_hf_original"
        cp -n "$target/tokenizer.json" "$target/tokenizer_config.json" "$target/tokenizer_hf_original/"
        cp "$patch/tokenizer.json" "$patch/tokenizer_config.json" "$target/"
        echo "    applied the tokenizer patch (originals kept in tokenizer_hf_original/)"
    fi
done
