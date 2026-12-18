# Data-Efficient Fine-Tuning on Code2Code Tasks — Replication Package

This package contains the data, code, raw results and analysis scripts needed to reproduce
the study of how much training data LoRA fine-tuning of code LLMs needs on code-to-code
tasks, and whether *how* the subset is selected matters. The git repository holds the code
and the tokenizer patch (`models/tokenizer_patch/`); the data, raw results and outputs are
distributed as a separate archive (see [Data and results](#data-and-results)).

- **Tasks** — bug fixing (CodeXGLUE code refinement, *small*), Java→C# code translation
  (CodeXGLUE code-to-code-trans) and rename refactoring (RefBERT dataset)
- **Models** — CodeLlama-7B-Instruct, DeepSeek-Coder-6.7B-Instruct, Qwen2.5-Coder-7B-Instruct
- **Data selection** — `random`, `complexity`, `consistency`, `dual`, at sampling rates of
  10–60 % (plus the full training set as the reference)
- **Metrics** — CodeBLEU, CrystalBLEU, CodeBERTScore, syntactic validity, Exact Match,
  Maintainability Index (MI), Code Smell Score (CSS)
- **Analyses** — Friedman tests across methods and rates, non-inferiority to full-data
  fine-tuning on the FT task (RQ1), non-inferiority to the 0 % FT model on the other tasks
  (RQ2), gain and retention with their Pareto-optimal sampling rates (RQ3), and the
  Knowledge-Forgetting Balance (KFB)

There are two ways to use the package:

| Goal | What it needs | Time |
| --- | --- | --- |
| [Reproduce every table and figure from the shipped results](#1-reproduce-the-tables-and-figures) | [uv](https://docs.astral.sh/uv/), CPU | ~10 min |
| [Re-run the experiments](#2-re-run-the-experiments) (selection → fine-tuning → generation → metrics) | uv, GPU, base models | several hundred GPU-hours |

Both require the data archive described in [Data and results](#data-and-results).

### Data and results

`data/`, `results/` and `outputs/` are not tracked in the git repository
(`data/pca/*/pca_result.npz` alone is 110–554 MB per file, and `data/` is about 1.8 GB in
total). They are distributed as a separate archive:

- **Archive:** `<ARCHIVE_URL>` <!-- TODO: replace with the archive URL / DOI -->

Extract it into the package root (the directory that contains this README), so that
`data/`, `results/` and `outputs/` sit next to `scripts/`.
Throughout this README, *shipped* refers to the files of this archive.

### Quick start

The Python environment is managed with [uv](https://docs.astral.sh/uv/)
(`curl -LsSf https://astral.sh/uv/install.sh | sh`). From the package root, after extracting
the [data archive](#data-and-results):

```bash
# reproduce the tables and figures (CPU)
scripts/setup.sh                       # .venv/ with Python 3.12 and the analysis packages (uv.lock)
scripts/reproduce.sh analysis          # outputs/ from the shipped results/

# re-run the experiments (GPU)
printf 'models/base/\nmodels/adapters/\n' >> .gitignore   # keep base models and adapters out of git (see 2.1)
scripts/setup.sh --experiments         # + torch/transformers/peft, tool checks, base models (~45 GB)
scripts/reproduce.sh smoke             # one short fine-tuning + generation + metrics run -> work/smoke/
scripts/reproduce.sh experiments       # the complete grid -> results/ (asks before overwriting)
scripts/reproduce.sh analysis
```

---

## Contents

Entries marked `[archive]` come from the [data archive](#data-and-results); everything else is
in the git repository.

```
.
├── README.md
├── .env.example                template for .env (OPENAI_API_KEY), copied by scripts/setup.sh
├── pyproject.toml              dependencies (uv project; `experiments` group = GPU packages)
├── uv.lock                     locked environment (same versions as requirements.txt)
├── .python-version             Python 3.12
├── requirements.txt            `pip freeze` of the machine that ran the experiments (pip fallback)
├── common/                     shared configuration: paths, experimental grid, prompts, metric registry, I/O
├── data_selection/             complexity, embeddings, PCA, and the four selection strategies
├── fine_tuning/lora.py         LoRA fine-tuning
├── evaluation/                 generation + CodeBLEU, and every other metric
│   └── roslyn_css/             C# analyzer runner used by the Code Smell Score
├── analysis/                   statistical tests, KFB, figures (write to outputs/)
├── scripts/                    drivers: setup.sh, reproduce.sh, and the stage scripts they call
├── tools/                      packaging tools (how the shipped files were derived)
├── data/                       [archive]
│   ├── original/               the three datasets (train / test splits)
│   ├── pca/{task}/             2-D PCA projection of the training inputs (input of every strategy)
│   └── selected/{task}/        the exact subsets used for fine-tuning
├── models/tokenizer_patch/     fixed DeepSeek-Coder tokenizer (see below)
├── results/                    [archive] raw results of every run (generated code + all metric scores)
└── outputs/                    [archive] tables, statistics and figures, as produced by scripts/run_analysis.sh
```

### Datasets (`data/original/`)

| Task | Id | Source | Train | Test | Output language |
| --- | --- | --- | ---: | ---: | --- |
| Bug fixing | `CRF` | [CodeXGLUE code-refinement](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/code-refinement) (`small`) | 46,680 | 5,835 | Java |
| Code translation | `CTrans` | [CodeXGLUE code-to-code-trans](https://github.com/microsoft/CodeXGLUE/tree/main/Code-Code/code-to-code-trans) (Java→C#) | 10,295 | 1,000 | C# |
| Rename refactoring | `refactor` | [RefBERT](https://github.com/KDEGroup/RefBERT) (arXiv:2305.17708) | 14,318 | 1,801 | Java |

Every file holds one example per line. For refactoring, `{training,test}.{before,after,instruction}`
are the `input` / `output` / `instruction` fields of `javaref_*_rename_full.json`
(`tools/split_refactor_json.py` regenerates them). The datasets are redistributed under the
terms of their original licences.

### Selected subsets (`data/selected/`)

```
data/selected/{task}/random/seed{0,7,42,123,314}/selected{10..60}.jsonl   (+ seed42/selected100.jsonl = full data)
data/selected/{task}/consistency/seed{0,7,42,123,314}/selected{10..60}.jsonl
data/selected/{task}/complexity/selected{10..60}.jsonl
data/selected/{task}/dual/selected{10..60}.jsonl
```
One JSON object per line: `{"input", "output", "instruction"}` (`instruction` is empty for bug
fixing and translation).

| Strategy | Selection (r = sampling rate) | Seeded |
| --- | --- | --- |
| `random` | uniform random sample of r % of the training set | yes (5 seeds) |
| `complexity` | the r % with the highest cyclomatic complexity of the input | no |
| `consistency` | K-means (K = 4) on the 2-D PCA projection of `text-embedding-3-large` embeddings; r % drawn at random from every cluster | yes (5 seeds) |
| `dual` | same clusters; the r % with the highest complexity from every cluster | no |

### Results (`results/`)

```
results/{task}/                in-task evaluation           (CRF, CTrans, refactor)
results/{eval}_ft-{ft}/        cross-task evaluation        (model tuned on {ft}, tested on {eval})
    codebleu_score/            generated code of every test example + corpus CodeBLEU
    codebleu_sample_score/     per-sample CodeBLEU and its four components
    crystalbleu_score/  codebertscore/  syntax_valid_score/  exact_match_score/  mi_score/  code_smell_score/
results/{task}/time/           fine-tuning wall-clock times
```
File names: `{model}_base.json` (zero-shot, 0 % FT), `{model}_lora_{strategy}_{rate}[_seed{S}].json`,
and `{model}_lora_random_100_seed42.json` (full-data FT). Each metric file holds the corpus-level
score in a top-level block and one value per test example in `samples`. To keep the package
small, the generated code is stored only in `codebleu_score/`; the other metric files keep the
sample `id` and the scores (`tools/build_results_snapshot.py` documents this step).

The design covered by `results/`:

| | Models | Tasks | Strategies | Rates | Seeds |
| --- | --- | --- | --- | --- | --- |
| In-task | 3 | 3 | random, consistency | 10–60 % | 5 |
| | 3 | 3 | complexity, dual | 10–60 % | – |
| Full-data FT | 3 | 3 | random | 100 % | 42 |
| Zero-shot | 3 | 3 | – | 0 % | – |
| Cross-task | 3 | 6 task pairs | random | 10–60 % | 5 |

---

## Requirements

- [uv](https://docs.astral.sh/uv/) (tested with 0.11). uv provides Python 3.12 (the experiments
  used 3.12.3; a system 3.12 is used if present, otherwise uv downloads one).
- To re-run the experiments, in addition:
  - an NVIDIA GPU (the experiments used one RTX PRO 6000 Blackwell, 96 GB; LoRA fine-tuning
    of a 7B model in fp16 with gradient checkpointing needs about 20–30 GB) and a driver for
    CUDA 12.8 (the torch 2.10.0 wheels bring the CUDA libraries)
  - the base models (downloaded by `scripts/setup.sh --experiments`; CodeLlama requires
    accepting its licence on Hugging Face and `uv run hf auth login`)
  - Code Smell Score: PMD 7 for Java (7.25.0 was used; `PMD_PATH`), and the .NET 8 SDK for C#
    (`DOTNET_PATH`; NuGet access for StyleCop.Analyzers 1.2.0-beta.556 and Roslynator.Analyzers 4.12.9)
  - recomputing the embeddings only: an OpenAI API key (`OPENAI_API_KEY` in the environment or `.env`)

### Python environment

| Command | Installs into `.venv/` |
| --- | --- |
| `scripts/setup.sh` (= `uv sync --locked`) | analysis, data selection and the CPU metrics (numpy, scipy, scikit-learn, matplotlib, codebleu, crystalbleu, tree-sitter, openai, …) |
| `scripts/setup.sh --experiments` (= `uv sync --locked --all-groups`) | in addition the dependency group `experiments`: torch 2.10.0 (CUDA 12.8), transformers 5.3.0, peft 0.19.1, accelerate, datasets, code-bert-score |

`scripts/setup.sh --experiments` also reports the GPU, checks PMD / Java / .NET SDK 8, creates
`.env` from `.env.example`, and downloads the base models (`--skip-models` skips the download,
`--models "qwen"` restricts it). `uv sync` makes `.venv/` match the lock exactly, so running
`scripts/setup.sh` without `--experiments` afterwards removes the GPU packages again.

`uv.lock` pins every package to the version in `requirements.txt` (the `pip freeze` of the machine
that ran the experiments; `pyproject.toml` lists those versions as `constraint-dependencies`).
Only the unused `bitsandbytes` and the `dotenv` alias package are left out. Without uv,
`python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt` recreates the original
environment; pass that interpreter to the scripts with `PYTHON=.venv/bin/python`.

### Running commands

All commands are run **from the package root**. The scripts in `scripts/` call Python through
`uv run --locked [--group experiments] python` (`scripts/_python.sh`), so they work without
activating the environment; set `PYTHON=/path/to/python` to use another interpreter. Python entry
points are modules: `uv run python -m analysis.kfb_analysis` (or activate `.venv/` and use
`python -m …`). Modules that need torch run with `uv run --group experiments python -m …`.
Paths can be redirected with `D2C_BASE_MODEL_DIR`, `D2C_ADAPTER_DIR`, `D2C_RESULTS_DIR` and
`D2C_OUTPUT_DIR` (see `common/config.py`).

| Script | Purpose |
| --- | --- |
| `scripts/setup.sh [--experiments]` | initial setup (see above) |
| `scripts/reproduce.sh analysis` | all tables and figures (`scripts/run_analysis.sh`) |
| `scripts/reproduce.sh smoke` | short end-to-end GPU check, written to `work/smoke/` only |
| `scripts/reproduce.sh selection` | regenerate `data/selected/` for all tasks (`scripts/run_data_selection.sh`) |
| `scripts/reproduce.sh experiments` | complete grid (`scripts/run_all_experiments.sh`, including `scripts/run_metrics.sh`) |
| `scripts/reproduce.sh all` | `experiments`, then `analysis` |

`selection`, `experiments` and `all` overwrite shipped files and ask first (`--yes` skips the question).

---

## 1. Reproduce the tables and figures

Requires `results/` from the [data archive](#data-and-results).

```bash
scripts/setup.sh
scripts/reproduce.sh analysis                  # = scripts/run_analysis.sh
SKIP_KMEANS=1 scripts/reproduce.sh analysis    # skip the slowest check (kmeans_k_check.csv)
```

This regenerates every file in `outputs/` from `results/`.

| Output | Script (`analysis/`) | Content |
| --- | --- | --- |
| `sample_mean_scores.csv` | `scores_and_friedman` | mean per-sample score over the test set per task × model × method × rate (mean / SD over seeds), full-data and zero-shot models. The rows with rate 0 and 100 are the scores of the 0 % and 100 % FT models in the paper |
| `friedman_all.csv` | `scores_and_friedman` | Friedman tests + Kendall's W on these scores: H_M (4 methods, blocks = model × rate), H_R (6 rates, blocks = model × method), Holm over tasks; `mean_range` = range over the methods / rates, averaged over the blocks |
| `baseline_100.csv`, `relative_random.csv`, `reach95.csv`, `prose_stats.txt` | `scores_and_friedman` | full-data scores, random r % relative to full data, smallest rate reaching 95 %, method differences, how often each method / rate has the highest CodeBLEU |
| `friedman_by_model.csv` | `friedman_by_model` | Friedman tests per task × model |
| `rq1_selection_methods.pdf` | `plot_selection_methods` | CodeBLEU per method and rate |
| `noninferiority_5seed.csv` | `noninferiority_vs_full` | RQ1: non-inferiority of random r % FT to full-data FT on the FT task, per-sample scores (margin δ = 5 % of the full-data mean, Holm over the six rates). Columns `noninferior` / `p_ni_holm` give the lowest non-inferior rate; the TOST and Wilcoxon columns are for reference only |
| `noninferiority_rq2_5seed.csv`, `noninferiority_rq2_max_rate.csv` | `noninferiority_crosstask` | RQ2: non-inferiority of random r % FT to the 0 % FT model on each of the two other tasks, all six FT → evaluation directions, five metrics (δ = 1 % of the 0 % FT mean, Holm over the six rates); highest non-inferior rate per combination |
| `inferiority_rq2_5seed.csv`, `inferiority_rq2_summary.csv` | `noninferiority_crosstask` | RQ2: the opposite one-sided test (more than δ lower), to describe the combinations without non-inferiority at any rate |
| `margin5/*.csv` | `noninferiority_crosstask --margin 0.05` | RQ2 sensitivity check with δ = 5 % |
| `gain_retention.csv` | `gain_retention` | RQ3: gain G on the FT task and retention R on the two other tasks per FT task × model × metric × rate, and whether the rate is Pareto-optimal |
| `gain_retention_table.tex`, `pareto_count.csv` | `gain_retention` | RQ3: rows of the gain and retention table (10 % and 60 %), and number of combinations in which each rate is Pareto-optimal |
| `gain_retention_stats.txt` | `gain_retention` | RQ3: the numbers given in the text |
| `kfb_seed*.csv`, `kfb_score*.csv`, `kfb_best*.csv` | `kfb_analysis` (definitions in `kfb_score`) | acquisition G, retention R, KFB and time-discounted BFE per run, per metric |
| `kfb_nstar*.csv`, `kfb_nstar_curve*.csv` | `kfb_nstar` | data size n* maximising KFB_α for α = 0.05–0.95 |
| `kfb_components.csv`, `kfb_metrics.csv`, `kfb_pareto.csv` | `kfb_components`, `kfb_metrics`, `kfb_pareto` | G and R separately, agreement across metrics, Pareto-optimal data sizes |
| `kfb_scores*.pdf`, `kfb_retention*.pdf`, `kfb_nstar*.pdf`, `kfb_metrics.pdf`, `kfb_pareto*.pdf` | `plot_kfb*` | KFB figures (one per metric; no suffix = CodeBLEU) |
| `why_stats.txt`, `why_syntax.txt`, `why_dataset_syntax.txt` | `investigate_why`, `investigate_syntax`, `check_ref_syntax` | supporting statistics (input/reference overlap, output format, syntax validity of the dataset) |
| `kmeans_k_check.csv` | `check_kmeans_k` | elbow, silhouette, Calinski–Harabasz and Davies–Bouldin for K = 2–10 |

Every PDF has a PNG preview next to it.

**Aggregation.** Every analysis uses per-sample scores, and the score of a model is their mean
over the test set. The metric files in `results/` also hold a corpus-level score in their top-level
block, which no analysis uses. For CodeBLEU and CrystalBLEU, it pools the n-gram counts over the
test set and therefore differs from the mean of the per-sample scores. For CodeBERTScore, it leaves
out empty outputs, which score 0 in the mean of the per-sample scores.

**Retention.** R in `gain_retention` (RQ3) compares the mean scores of the 0 % and r % FT models.
R in the `kfb_*` outputs sums the drops of the individual test samples instead, so the two differ.

---

## 2. Re-run the experiments

Requires `data/` from the [data archive](#data-and-results).

### 2.1 Environment and base models

`models/` is tracked in git (for `models/tokenizer_patch/`), but the experiments write the base
models (~45 GB, `models/base/`) and the LoRA adapters (`models/adapters/`) into it. **Before
starting the experiments, exclude them from git:**

```bash
printf 'models/base/\nmodels/adapters/\n' >> .gitignore
```

```bash
uv run hf auth login                  # once, for the gated CodeLlama (after `scripts/setup.sh --experiments --skip-models`)
scripts/setup.sh --experiments        # GPU packages + checks + base models
                                      # -> models/base/{codellama-7b-instruct-hf, deepseek-coder-6.7b-instruct, qwen2.5-coder-7b-instruct}
scripts/reproduce.sh smoke            # optional: Qwen, translation, random 10 %, 20 test examples, every metric
```
The base models are downloaded by `scripts/setup_base_models.sh [llama|deepseek|qwen ...]`, which
applies the DeepSeek tokenizer patch (see [Reproducibility notes](#reproducibility-notes)).
The smoke test writes adapters and results to `work/smoke/` (via `D2C_ADAPTER_DIR` /
`D2C_RESULTS_DIR`); `SMOKE_MODEL`, `SMOKE_TASK` and `SMOKE_LIMIT` change its configuration.

### 2.2 Data selection (optional — the subsets are shipped)

```bash
scripts/reproduce.sh selection                       # all three tasks, from the shipped PCA projection
scripts/run_data_selection.sh CTrans                 # one task
scripts/run_data_selection.sh CTrans --from-scratch  # also recompute complexity, embeddings (paid API) and PCA
```

### 2.3 Fine-tuning, generation and metrics

One configuration:
```bash
PY="uv run --group experiments python"
$PY -m fine_tuning.lora CTrans qwen random --seed 42                    # rates 10..60 -> models/adapters/
$PY -m evaluation.calculate_codebleu CTrans qwen random --seed 42       # generation + CodeBLEU -> results/CTrans/
$PY -m evaluation.calculate_codebleu CRF qwen random --seed 42 --ft-task CTrans   # cross-task -> results/CRF_ft-CTrans/
$PY -m evaluation.calculate_codebleu CTrans qwen random --ratios base   # zero-shot base model
scripts/run_metrics.sh CTrans                                           # every other metric
```
The complete grid (≈650 fine-tuning runs, ≈1,300 generation runs):
```bash
DRY_RUN=1 scripts/reproduce.sh experiments   # print the commands
scripts/reproduce.sh experiments             # = scripts/run_all_experiments.sh, after a confirmation
MODELS=qwen TASKS=CTrans scripts/reproduce.sh experiments   # or restrict (also STRATEGIES, SEEDS)
```

Settings used for every run

| | |
| --- | --- |
| Prompt | `### Instruction:\n{instruction}\n\n### Input:\n{code}\n\n### Output:\n` (`common/config.py`) |
| LoRA | r = 16, α = 32, dropout 0.05, target `q_proj k_proj v_proj o_proj` |
| Training | 3 epochs, lr 1e-4 (cosine, 5 % warm-up), batch 1 × gradient accumulation 8, fp16, max 1,024 tokens, loss on target tokens only (+ EOS) |
| Generation | greedy, max 512 new tokens, prompt truncated to 1,024 tokens |
| CodeBLEU | `codebleu` 0.7.0, weights 0.25 × 4; per-sample CodeBLEU with `PYTHONHASHSEED=0` |
| CrystalBLEU | top-500 shared 1–4-grams of the test references |
| CodeBERTScore | `neulab/codebert-java` (also for C#), F1 |
| SyntaxValid | tree-sitter parse without ERROR / MISSING nodes (retry inside a dummy class) |
| MI / CSS | tree-sitter MI (normalised to 0–100); CSS from PMD 7 (Java) / Roslyn analyzers (C#), see `evaluation/calculate_css.py` |

---

## Reproducibility notes

- **DeepSeek tokenizer.** With transformers 5.x the Hugging Face tokenizer of
  DeepSeek-Coder drops all whitespace. All DeepSeek results were produced with the patched
  tokenizer in `models/tokenizer_patch/` (details in its README); `--check-whitespace` aborts a
  generation run if whitespace is lost.
- **Dual selection.** The K-means run behind the shipped `dual` subsets was not seeded.
  Re-running `dual_criteria_based_selection` yields subsets that overlap the shipped ones by
  90–99.8 %; use the shipped subsets to reproduce the results (`--kmeans-seed` makes new runs
  deterministic). `random`, `complexity` and `consistency` are regenerated byte for byte from
  `data/pca/`.
- **Embeddings.** The `text-embedding-3-large` embeddings (3,072-d) are not shipped; their 2-D
  PCA projection, which is all the selection strategies use, is (`data/pca/`).
- **GPU non-determinism.** Recomputing CodeBERTScore can change individual per-sample values
  slightly (up to 0.01 on long outputs in our check) while the corpus-level score stays the
  same to four decimals. Generation is greedy; re-generating with the same adapters reproduced
  the stored outputs in our checks, but different GPUs or library versions may differ.
- **Fine-tuning time.** Wall-clock times are recorded for some model × task combinations only;
  `analysis/ft_cost.py` substitutes the time ratios of DeepSeek on the same task where they
  are missing or implausible (used by BFE only).
- **Hyper-parameters** (LoRA, training, generation) were the same for every run.

## Not included

- LoRA adapters (~650 runs) and base model weights — regenerate with section 2 (base models
  are downloaded from Hugging Face).
- Raw embeddings (see above) and per-sample training logs (`training_logs/`, written by
  `fine_tuning.lora` unless `--no-record`).

## Verification of this package

Before release the package was checked as follows:
- The non-inferiority tests of RQ1 and RQ2 (`noninferiority_vs_full`,
  `noninferiority_crosstask`, with δ = 1 % and 5 %) reproduced the CSVs behind the paper's
  tables byte for byte.
- `scores_and_friedman` reproduced every cell of the paper's Friedman table and of the table of the
  0 % and 100 % FT models. It replaces an earlier version that used the corpus-level scores.
- Before that replacement, `scripts/run_analysis.sh` on the shipped `results/` reproduced every CSV and PNG of the
  original analysis byte for byte, and every PDF except its creation date (now fixed by
  `SOURCE_DATE_EPOCH`); text reports contain the same numbers, and `kmeans_k_check.csv`
  differs only in the last digit of some inertia values (floating-point summation order).
- Recomputing all metrics from `codebleu_score/` for files of every task (including a cross-task
  directory) reproduced the shipped metric files exactly (CodeBERTScore: see GPU non-determinism).
- Regenerating the first test examples with existing adapters (Qwen on translation and on
  refactoring with the fixed prompt, DeepSeek cross-task with the per-sample prompt) reproduced
  the stored predictions.
- The refactored fine-tuning code produces the same prompts and token/label sequences as the
  original implementation, and a short training run completes.
