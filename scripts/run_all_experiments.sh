#!/usr/bin/env bash
# The complete experimental grid of the paper: fine-tuning, generation and all metrics.
#
#   3 models x 3 tasks x {random, consistency} x 6 rates x 5 seeds
# + 3 models x 3 tasks x {complexity, dual}    x 6 rates
# + full-data FT (random 100 %, seed 42) and zero-shot base model per model x task
# + cross-task generation of every random model on the two other tasks
#
# This is about 650 LoRA runs and 1,300 generation runs (several hundred GPU-hours on one
# 80 GB GPU). Use DRY_RUN=1 to print the commands only, or run a subset with
#   MODELS="qwen" TASKS="CTrans" STRATEGIES="random" SEEDS="42" scripts/run_all_experiments.sh
#
# Prerequisites: scripts/setup.sh --experiments (environment + base models), data/selected/ (shipped, or scripts/run_data_selection.sh)
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh; use_python experiments
MODELS=(${MODELS:-llama deepseek qwen})
TASKS=(${TASKS:-CRF CTrans refactor})
STRATEGIES=(${STRATEGIES:-random consistency complexity dual})
SEEDS=(${SEEDS:-0 7 42 123 314})

run() { echo "+ $*"; [[ -n "${DRY_RUN:-}" ]] || "$@"; }

# Instruction used when *training* on refactoring (see README, "Provenance"): the full-data
# CodeLlama / Qwen models and Qwen's complexity / dual models were trained with the fixed
# instruction, every other refactoring model with the per-sample instruction.
refactor_train_prompt() {   # $1 = model alias, $2 = strategy, $3 = rate (100 = full data)
    if [[ ( "$1" != deepseek && "$3" == 100 ) || ( "$1" == qwen && ( "$2" == complexity || "$2" == dual ) ) ]]; then
        echo fixed; else echo per-sample; fi
}

# Prompt used when generating refactoring outputs (see README, "Provenance").
# The in-task refactoring results, the zero-shot baseline and the CTrans-tuned CodeLlama/Qwen
# models used the fixed instruction; the CRF-tuned models and the CTrans-tuned DeepSeek model
# used the per-sample instruction.
refactor_prompt() {   # $1 = ft task, $2 = model alias
    if [[ "$1" == CRF ]] || [[ "$1" == CTrans && "$2" == deepseek ]]; then echo per-sample; else echo fixed; fi
}

for model in "${MODELS[@]}"; do
    for task in "${TASKS[@]}"; do
        # zero-shot base model
        run "${PY[@]}" -m evaluation.calculate_codebleu "$task" "$model" random --ratios base --check-whitespace

        for strategy in "${STRATEGIES[@]}"; do
            if [[ "$strategy" == random || "$strategy" == consistency ]]; then seeds=("${SEEDS[@]}"); else seeds=(""); fi
            for seed in "${seeds[@]}"; do
                seed_opt=(); [[ -n "$seed" ]] && seed_opt=(--seed "$seed")
                run "${PY[@]}" -m fine_tuning.lora "$task" "$model" "$strategy" "${seed_opt[@]}" \
                    --refactor-prompt "$(refactor_train_prompt "$model" "$strategy" 60)"
                run "${PY[@]}" -m evaluation.calculate_codebleu "$task" "$model" "$strategy" "${seed_opt[@]}" --check-whitespace
                # cross-task evaluation (random only)
                if [[ "$strategy" == random ]]; then
                    for ev in CRF CTrans refactor; do
                        [[ "$ev" == "$task" ]] && continue
                        run "${PY[@]}" -m evaluation.calculate_codebleu "$ev" "$model" random "${seed_opt[@]}" \
                            --ft-task "$task" --refactor-prompt "$(refactor_prompt "$task" "$model")" --check-whitespace
                    done
                fi
            done
        done

        # full-data FT model
        run "${PY[@]}" -m fine_tuning.lora "$task" "$model" random --seed 42 --ratios 100 \
            --refactor-prompt "$(refactor_train_prompt "$model" random 100)"
        run "${PY[@]}" -m evaluation.calculate_codebleu "$task" "$model" random --seed 42 --ratios full --check-whitespace
    done
done

# metrics of every result directory
for d in results/*/; do
    d=$(basename "$d")
    [[ -d "results/$d/codebleu_score" ]] && run scripts/run_metrics.sh "$d"
done
