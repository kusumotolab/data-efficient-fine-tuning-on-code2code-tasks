#!/usr/bin/env bash
# Compute every metric from the generated code of one result directory.
#
# usage: scripts/run_metrics.sh RESULT_DIR [metric ...]
#   RESULT_DIR : CRF | CTrans | refactor | {eval}_ft-{ft} (e.g. CTrans_ft-CRF)
#   metric     : codebleu_sample syntax em crystalbleu codebertscore mi css (default: all)
#                codebertscore downloads neulab/codebert-java and uses the GPU if available;
#                css needs PMD 7 (Java; PMD_PATH) or the .NET 8 SDK (C#; DOTNET_PATH)
# Input : results/RESULT_DIR/codebleu_score/*.json (written by evaluation.calculate_codebleu)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh
use_python experiments; PY_GPU=("${PY[@]}")   # CodeBERTScore needs torch
use_python
DIR="${1:?usage: $0 RESULT_DIR [metric ...]}"
shift
METRICS=("$@")
[[ ${#METRICS[@]} -eq 0 ]] && METRICS=(codebleu_sample syntax em crystalbleu codebertscore mi css)

for m in "${METRICS[@]}"; do
    echo "=== $DIR / $m"
    case "$m" in
        codebleu_sample) PYTHONHASHSEED=0 "${PY[@]}" -m evaluation.calculate_codebleu_per_sample "$DIR" ;;
        syntax)          "${PY[@]}" -m evaluation.calculate_syntax_valid "$DIR" ;;
        em)              "${PY[@]}" -m evaluation.calculate_exact_match "$DIR" ;;
        crystalbleu)     "${PY[@]}" -m evaluation.calculate_crystalbleu "$DIR" ;;
        codebertscore)   "${PY_GPU[@]}" -m evaluation.calculate_codebertscore "$DIR" ;;
        mi)              "${PY[@]}" -m evaluation.calculate_mi "$DIR" ;;
        css)             "${PY[@]}" -m evaluation.calculate_css "$DIR" ;;
        *) echo "unknown metric '$m'" >&2; exit 1 ;;
    esac
done
