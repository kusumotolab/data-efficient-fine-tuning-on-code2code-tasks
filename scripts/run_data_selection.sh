#!/usr/bin/env bash
# Select the fine-tuning subsets of one task with all four strategies.
#
# usage: scripts/run_data_selection.sh {CRF|CTrans|refactor} [--from-scratch]
#   default        : start from the shipped data/pca/{task}/pca_result.npz
#   --from-scratch : first recompute complexity, OpenAI embeddings (paid; needs OPENAI_API_KEY)
#                    and the PCA projection (overwrites data/pca/{task}/)
# Output: data/selected/{task}/{random,consistency}/seed{0,7,42,123,314}/selected{10..90}.jsonl
#         data/selected/{task}/{complexity,dual}/selected{10..90}.jsonl
#         (random also writes selected100.jsonl; the full-data model uses seed 42)
# Note: the dual strategy used an unseeded K-means; see README ("Reproducibility notes").
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh; use_python
TASK="${1:?usage: $0 {CRF|CTrans|refactor} [--from-scratch]}"
SEEDS=(0 7 42 123 314)

if [[ "${2:-}" == "--from-scratch" ]]; then
    "${PY[@]}" -m data_selection.calculate_complexity "$TASK"
    "${PY[@]}" -m data_selection.get_embedding "$TASK"
    "${PY[@]}" -m data_selection.pca "$TASK"
fi
for seed in "${SEEDS[@]}"; do
    "${PY[@]}" -m data_selection.random_selection "$TASK" --seed "$seed"
    "${PY[@]}" -m data_selection.consistency_based_selection "$TASK" --seed "$seed"
done
"${PY[@]}" -m data_selection.complexity_based_selection "$TASK"
"${PY[@]}" -m data_selection.dual_criteria_based_selection "$TASK"
