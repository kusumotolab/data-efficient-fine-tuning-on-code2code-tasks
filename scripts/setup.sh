#!/usr/bin/env bash
# Initial setup of the replication package with uv.
#
# usage: scripts/setup.sh [--experiments] [--models "llama deepseek qwen"] [--skip-models]
#
#   (no option)    analysis environment only: Python 3.12 + the packages needed to reproduce
#                  outputs/ from the shipped results/ (CPU; no torch)
#   --experiments  also the GPU environment (torch 2.10.0+cu128, transformers, peft, ...),
#                  checks of the GPU and the external tools (PMD, .NET SDK), and the download
#                  of the base models into models/base/ (~45 GB)
#   --models LIST  base models to download (default: "llama deepseek qwen")
#   --skip-models  do not download the base models
#
# Every package version comes from uv.lock (identical to requirements.txt, the `pip freeze`
# of the machine that ran the experiments). `uv sync` makes .venv/ match the lock exactly, so
# running this script without --experiments removes the GPU packages again.
set -euo pipefail
cd "$(dirname "$0")/.."

EXPERIMENTS=0
SKIP_MODELS=0
MODELS="llama deepseek qwen"
while [[ $# -gt 0 ]]; do
    case "$1" in
        --experiments) EXPERIMENTS=1 ;;
        --skip-models) SKIP_MODELS=1 ;;
        --models) MODELS="${2:?--models needs a list}"; shift ;;
        -h|--help) awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; exit 0 ;;
        *) echo "unknown option '$1' (see --help)" >&2; exit 1 ;;
    esac
    shift
done

step() { echo; echo "=== $*"; }
ok()   { echo "  [ok]   $*"; }
warn() { echo "  [warn] $*"; WARNINGS=$((WARNINGS + 1)); }
WARNINGS=0

# ---------------------------------------------------------------------------------------
step "uv"
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it with" >&2
    echo "    curl -LsSf https://astral.sh/uv/install.sh | sh" >&2
    echo "(or see https://docs.astral.sh/uv/getting-started/installation/) and re-run this script." >&2
    exit 1
fi
ok "$(uv --version)"

# ---------------------------------------------------------------------------------------
step "Python environment (.venv/ from uv.lock)"
# uv uses a system CPython 3.12 if there is one and downloads a managed one otherwise.
if [[ $EXPERIMENTS -eq 1 ]]; then
    uv sync --locked --all-groups
else
    uv sync --locked
fi
uv run --locked python -c "import sys, codebleu, crystalbleu, sklearn, scipy, matplotlib, tree_sitter_java, tree_sitter_c_sharp; import common.config; print('  [ok]   Python', sys.version.split()[0], '- analysis packages import')"

if [[ $EXPERIMENTS -eq 0 ]]; then
    echo
    echo "Setup done (analysis). Next: scripts/reproduce.sh analysis"
    exit 0
fi

# ---------------------------------------------------------------------------------------
step "GPU"
uv run --locked --group experiments python - <<'EOF' || true
import torch, transformers, peft
print(f"  [ok]   torch {torch.__version__} (CUDA {torch.version.cuda}), transformers {transformers.__version__}, peft {peft.__version__}")
if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        p = torch.cuda.get_device_properties(i)
        print(f"  [ok]   GPU {i}: {p.name}, {p.total_memory / 2**30:.0f} GiB")
else:
    print("  [warn] torch sees no CUDA GPU: fine-tuning and generation will not run")
EOF

# ---------------------------------------------------------------------------------------
step "External tools for the Code Smell Score (evaluation.calculate_css)"
PMD="${PMD_PATH:-pmd}"
if command -v "$PMD" >/dev/null 2>&1; then
    ok "PMD: $("$PMD" --version 2>/dev/null | grep -m1 -oE 'PMD [0-9][^ ]*' || echo "$PMD") (Java; 7.25.0 was used)"
else
    warn "PMD not found ('$PMD'): needed for CSS on Java (bug fixing, refactoring). Install PMD 7 and set PMD_PATH"
fi
if command -v java >/dev/null 2>&1; then
    ok "java: $(java -version 2>&1 | head -1)"
else
    warn "java not found: PMD needs a Java runtime"
fi
DOTNET="${DOTNET_PATH:-dotnet}"
if command -v "$DOTNET" >/dev/null 2>&1 && "$DOTNET" --list-sdks 2>/dev/null | grep -q '^8\.'; then
    ok ".NET SDK: $("$DOTNET" --list-sdks | grep -m1 '^8\.')"
else
    warn ".NET SDK 8 not found ('$DOTNET'): needed for CSS on C# (code translation); set DOTNET_PATH"
fi

# ---------------------------------------------------------------------------------------
step "OpenAI API key (only to recompute the embeddings: run_data_selection.sh --from-scratch)"
if [[ ! -f .env ]]; then
    cp .env.example .env
    echo "  created .env from .env.example (fill in OPENAI_API_KEY if you need it)"
elif grep -qE '^OPENAI_API_KEY=.+' .env; then
    ok "OPENAI_API_KEY is set in .env"
else
    echo "  .env exists; OPENAI_API_KEY is empty (fine unless you recompute the embeddings)"
fi

# ---------------------------------------------------------------------------------------
step "Base models (${D2C_BASE_MODEL_DIR:-models/base}/)"
if [[ $SKIP_MODELS -eq 1 ]]; then
    echo "  skipped (--skip-models); later: scripts/setup_base_models.sh $MODELS"
else
    if [[ " $MODELS " == *" llama "* ]] && ! uv run --locked --group experiments hf auth whoami >/dev/null 2>&1; then
        warn "not logged in to the Hugging Face Hub: CodeLlama is gated. Accept its licence on the Hub and run 'uv run hf auth login'"
    fi
    # shellcheck disable=SC2086
    scripts/setup_base_models.sh $MODELS
fi

echo
if [[ $WARNINGS -gt 0 ]]; then
    echo "Setup done with $WARNINGS warning(s) (see [warn] above)."
else
    echo "Setup done."
fi
echo "Next: scripts/reproduce.sh smoke   (one short fine-tuning + generation run, ~15-30 min)"
