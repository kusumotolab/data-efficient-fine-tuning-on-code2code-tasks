#!/usr/bin/env bash
# Reproduce every table, statistic and figure in outputs/ from the shipped results/.
# CPU only; the K-means check takes the longest. Skip it with --skip-kmeans.
#
# usage: scripts/run_analysis.sh [--skip-kmeans]
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/_python.sh; use_python
export SOURCE_DATE_EPOCH=0   # reproducible PDF metadata (matplotlib)
run() { echo; echo "=== python -m $*"; "${PY[@]}" -m "$@"; }

# Selection methods and sampling rates (mean per-sample scores, Friedman tests)
run analysis.scores_and_friedman
run analysis.friedman_by_model
run analysis.plot_selection_methods

# RQ1: reduced data vs. full data on the FT task (non-inferiority on per-sample scores)
run analysis.noninferiority_vs_full

# RQ2: other tasks vs. the 0 % FT model (non-inferiority; margin 1 %, and 5 % as a check)
run analysis.noninferiority_crosstask
run analysis.noninferiority_crosstask --margin 0.05
run analysis.crosstask_inferiority

# RQ3: gain on the FT task, retention on the other tasks, Pareto-optimal sampling rates
run analysis.gain_retention

# Knowledge-Forgetting Balance (KFB)
run analysis.kfb_analysis --metric all
run analysis.kfb_nstar --metric all
run analysis.kfb_components
run analysis.kfb_metrics
run analysis.kfb_pareto
run analysis.plot_kfb --metric all
run analysis.plot_kfb_nstar --metric all
run analysis.plot_kfb_metrics
run analysis.plot_kfb_pareto --metric all

# Supporting statistics
run analysis.investigate_why
run analysis.investigate_syntax
run analysis.check_ref_syntax
if [[ "${1:-}" != "--skip-kmeans" ]]; then
    run analysis.check_kmeans_k
fi
echo; echo "done: outputs/"
