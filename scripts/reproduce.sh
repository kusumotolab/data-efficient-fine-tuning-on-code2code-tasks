#!/usr/bin/env bash
# One entry point for every reproduction step of the paper.
#
# usage: scripts/reproduce.sh STAGE [--yes]
#
#   analysis     every table and figure in outputs/ from the shipped results/        (CPU, ~10 min)
#                SKIP_KMEANS=1 skips the slowest check. [needs: scripts/setup.sh]
#   smoke        one short GPU run end to end: LoRA fine-tuning (Qwen, translation, random 10 %,
#                seed 42) -> generation on the first SMOKE_LIMIT test examples -> every metric.
#                Writes to work/smoke/ only; results/ and models/adapters/ are left untouched.
#                [needs: scripts/setup.sh --experiments, selection]                   (~15-30 min)
#   selection    generate data/selected/ of all three tasks from the shipped PCA projection.
#                The subsets are not shipped: run this before smoke and experiments. Not needed
#                for analysis. `dual` differs slightly from the subsets of the study (unseeded
#                K-means, see README). [needs: scripts/setup.sh]
#   experiments  the complete grid: fine-tuning, generation, cross-task generation and metrics
#                (scripts/run_all_experiments.sh). Overwrites results/; several hundred GPU-hours.
#                Restrict with MODELS / TASKS / STRATEGIES / SEEDS, print only with DRY_RUN=1.
#                [needs: scripts/setup.sh --experiments, selection]
#   all          experiments, then analysis
#
#   --yes        do not ask before overwriting files (selection, experiments, all)
#
# Smoke-test settings: SMOKE_MODEL (qwen), SMOKE_TASK (CTrans), SMOKE_LIMIT (20),
#                      SMOKE_DIR (work/smoke)
set -euo pipefail
cd "$(dirname "$0")/.."

STAGE="${1:-}"
YES=0
[[ "${2:-}" == "--yes" ]] && YES=1

usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "$0"; }

confirm() {   # $1 = what will be overwritten
    [[ $YES -eq 1 || -n "${DRY_RUN:-}" ]] && return 0
    echo "This overwrites $1."
    read -r -p "Continue? [y/N] " answer
    [[ "$answer" == y || "$answer" == Y ]] || { echo "aborted"; exit 1; }
}

need_venv() {
    [[ -n "${PYTHON:-}" || -d .venv ]] || { echo "no .venv/: run scripts/setup.sh${1:+ $1} first" >&2; exit 1; }
}

stage_analysis() {
    need_venv
    scripts/run_analysis.sh ${SKIP_KMEANS:+--skip-kmeans}
}

stage_smoke() {
    need_venv --experiments
    local model="${SMOKE_MODEL:-qwen}" task="${SMOKE_TASK:-CTrans}" limit="${SMOKE_LIMIT:-20}"
    local dir="${SMOKE_DIR:-work/smoke}"
    export D2C_RESULTS_DIR="$PWD/$dir/results" D2C_ADAPTER_DIR="$PWD/$dir/adapters"
    source scripts/_python.sh; use_python experiments
    run() { echo "+ $*"; [[ -n "${DRY_RUN:-}" ]] || "$@"; }

    echo "=== smoke test: $model / $task / random 10 % (seed 42) -> $dir/"
    run "${PY[@]}" -m fine_tuning.lora "$task" "$model" random --seed 42 --ratios 10 --no-record
    run "${PY[@]}" -m evaluation.calculate_codebleu "$task" "$model" random --seed 42 --ratios 10 \
        --limit "$limit" --check-whitespace
    local metrics=(codebleu_sample syntax em crystalbleu codebertscore mi)
    if [[ "$task" == CTrans ]]; then
        command -v "${DOTNET_PATH:-dotnet}" >/dev/null 2>&1 && metrics+=(css) || echo "(skipping css: no .NET SDK)"
    else
        command -v "${PMD_PATH:-pmd}" >/dev/null 2>&1 && metrics+=(css) || echo "(skipping css: no PMD)"
    fi
    run scripts/run_metrics.sh "$task" "${metrics[@]}"
    echo
    echo "smoke test done: generated code and scores in $dir/results/$task/"
    echo "(the shipped scores of the full run are in results/$task/)"
}

stage_selection() {
    need_venv
    confirm "the fine-tuning subsets in data/selected/, if there are any"
    local task
    for task in CRF CTrans refactor; do
        echo "=== data selection: $task"
        if [[ -n "${DRY_RUN:-}" ]]; then echo "+ scripts/run_data_selection.sh $task"
        else scripts/run_data_selection.sh "$task"; fi
    done
}

stage_experiments() {
    need_venv --experiments
    confirm "results/ (the shipped raw results) and models/adapters/"
    scripts/run_all_experiments.sh
}

case "$STAGE" in
    analysis)    stage_analysis ;;
    smoke)       stage_smoke ;;
    selection)   stage_selection ;;
    experiments) stage_experiments ;;
    all)         stage_experiments; stage_analysis ;;
    -h|--help|"") usage; [[ -n "$STAGE" ]] ;;
    *) echo "unknown stage '$STAGE'" >&2; usage >&2; exit 1 ;;
esac
