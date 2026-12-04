"""Experimental design, file layout and prompts (single source of truth).

Paths can be overridden with environment variables:
  D2C_BASE_MODEL_DIR  directory that holds the base models, one sub-directory per model
                      (default: <package>/models/base; see scripts/setup_base_models.sh)
  D2C_ADAPTER_DIR     directory where LoRA adapters are written / read
                      (default: <package>/models/adapters)
  D2C_RESULTS_DIR     result tree (default: <package>/results)
  D2C_OUTPUT_DIR      tables and figures of the paper (default: <package>/outputs)
"""
from __future__ import annotations

import os
from pathlib import Path

# ---------------------------------------------------------------------------
# Layout
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
ORIGINAL_DIR = DATA_DIR / "original"          # CodeXGLUE / refactoring datasets as downloaded
INTERMEDIATE_DIR = DATA_DIR / "intermediate"  # complexity.npz, embedding.npz (not shipped)
PCA_DIR = DATA_DIR / "pca"                    # {task}/pca_result.npz (shipped)
SELECTED_DIR = DATA_DIR / "selected"          # {task}/{strategy}/[seed{S}/]selected{rate}.jsonl
RESULTS_DIR = Path(os.environ.get("D2C_RESULTS_DIR", ROOT / "results"))
OUTPUT_DIR = Path(os.environ.get("D2C_OUTPUT_DIR", ROOT / "outputs"))
BASE_MODEL_DIR = Path(os.environ.get("D2C_BASE_MODEL_DIR", ROOT / "models" / "base"))
ADAPTER_DIR = Path(os.environ.get("D2C_ADAPTER_DIR", ROOT / "models" / "adapters"))
TRAINING_LOG_DIR = ROOT / "training_logs"     # per-sample training records (optional)

# ---------------------------------------------------------------------------
# Tasks
# ---------------------------------------------------------------------------
TASKS = ["CRF", "CTrans", "refactor"]
TASK_NAME = {"CRF": "refinement", "CTrans": "translation", "refactor": "refactoring"}
TASK_LABEL = {"CRF": "Bug fixing", "CTrans": "Code translation", "refactor": "Refactoring"}

# Training split (input / output / optional per-sample instruction), one example per line
TRAIN_FILES = {
    "CRF": ("CRF/small/train.buggy-fixed.buggy", "CRF/small/train.buggy-fixed.fixed", None),
    "CTrans": ("CTrans/train.java-cs.txt.java", "CTrans/train.java-cs.txt.cs", None),
    "refactor": ("refactor/training.before", "refactor/training.after", "refactor/training.instruction"),
}
# Test split
TEST_FILES = {
    "CRF": ("CRF/small/test.buggy-fixed.buggy", "CRF/small/test.buggy-fixed.fixed", None),
    "CTrans": ("CTrans/test.java-cs.txt.java", "CTrans/test.java-cs.txt.cs", None),
    "refactor": ("refactor/test.before", "refactor/test.after", "refactor/test.instruction"),
}

# Language of the output code (CodeBLEU language id)
CODEBLEU_LANG = {"CRF": "java", "CTrans": "c_sharp", "refactor": "java"}

# ---------------------------------------------------------------------------
# Prompts (identical for training and inference)
# ---------------------------------------------------------------------------
TASK_INSTRUCTIONS = {
    "CTrans": "Translate the following Java Code into C#.",
    "CRF": "Fix the following Java Code.",
    "refactor": None,  # per-sample instruction (data/original/refactor/*.instruction)
}
# Fixed instruction used at inference time for the in-task refactoring results and the
# zero-shot refactoring baseline (see README, "Refactoring prompts").
REFACTOR_FIXED_INSTRUCTION = "Refactoring the following Java Code."


def build_prompt(task: str, code: str, instruction: str | None = None) -> str:
    """Alpaca-style prompt. ``instruction`` overrides the task instruction."""
    instruction = instruction if instruction is not None else TASK_INSTRUCTIONS[task]
    if instruction is None:
        raise ValueError(f"task '{task}' needs a per-sample instruction")
    return (
        "### Instruction:\n"
        f"{instruction}\n\n"
        f"### Input:\n{code}\n\n"
        "### Output:\n"
    )


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
MODELS = ["codellama-7b-instruct-hf", "deepseek-coder-6.7b-instruct", "qwen2.5-coder-7b-instruct"]
MODEL_ALIAS = {
    "llama": "codellama-7b-instruct-hf",
    "deepseek": "deepseek-coder-6.7b-instruct",
    "qwen": "qwen2.5-coder-7b-instruct",
}
MODEL_SHORT = {"codellama-7b-instruct-hf": "CodeLlama", "deepseek-coder-6.7b-instruct": "DeepSeek",
               "qwen2.5-coder-7b-instruct": "Qwen"}
MODEL_LABEL = {"codellama-7b-instruct-hf": "CodeLlama-7B",
               "deepseek-coder-6.7b-instruct": "DeepSeek-Coder-6.7B",
               "qwen2.5-coder-7b-instruct": "Qwen2.5-Coder-7B"}
HF_MODEL_ID = {
    "codellama-7b-instruct-hf": "codellama/CodeLlama-7b-Instruct-hf",
    "deepseek-coder-6.7b-instruct": "deepseek-ai/deepseek-coder-6.7b-instruct",
    "qwen2.5-coder-7b-instruct": "Qwen/Qwen2.5-Coder-7B-Instruct",
}
FT_METHOD = "lora"


def resolve_model(name: str) -> str:
    """Accept an alias (llama / deepseek / qwen) or a full model name."""
    name = MODEL_ALIAS.get(name, name)
    if name not in MODELS:
        raise ValueError(f"unknown model '{name}' (choose from {list(MODEL_ALIAS)} or {MODELS})")
    return name


def base_model_path(model: str) -> Path:
    return BASE_MODEL_DIR / model


# ---------------------------------------------------------------------------
# Data selection / fine-tuning grid
# ---------------------------------------------------------------------------
STRATEGIES = ["random", "consistency", "complexity", "dual"]
SEEDED_STRATEGIES = {"random", "consistency"}
SEEDS = [0, 7, 42, 123, 314]
RATES = [10, 20, 30, 40, 50, 60]                     # sampling rates used for fine-tuning (%)
SELECTION_RATES = [10, 20, 30, 40, 50, 60, 70, 80, 90]  # subsets written by the selection scripts
FULL_RATE, FULL_SEED = 100, 42                       # full-data FT reference model
N_CLUSTERS = 4                                       # K of K-means (consistency, dual)


def selected_path(task: str, strategy: str, rate: int, seed: int | None = None) -> Path:
    if strategy in SEEDED_STRATEGIES:
        return SELECTED_DIR / task / strategy / f"seed{seed}" / f"selected{rate}.jsonl"
    return SELECTED_DIR / task / strategy / f"selected{rate}.jsonl"


def adapter_path(model: str, task: str, strategy: str, rate: int, seed: int | None = None) -> Path:
    stem = f"{model}_{FT_METHOD}_{task}_{strategy}_{rate}"
    return ADAPTER_DIR / (f"{stem}_seed{seed}" if strategy in SEEDED_STRATEGIES else stem)


# ---------------------------------------------------------------------------
# Result files
# ---------------------------------------------------------------------------
def result_dir_name(eval_task: str, ft_task: str | None = None) -> str:
    """``CRF`` for in-task results, ``CRF_ft-CTrans`` for a CTrans-tuned model evaluated on CRF."""
    return eval_task if ft_task in (None, eval_task) else f"{eval_task}_ft-{ft_task}"


def eval_task_of(result_dir: str) -> str:
    return result_dir.split("_ft-")[0]


def base_name(model: str) -> str:
    return f"{model}_base.json"


def result_name(model: str, strategy: str, rate: int, seed: int | None = None) -> str:
    if seed is None:
        return f"{model}_{FT_METHOD}_{strategy}_{rate}.json"
    return f"{model}_{FT_METHOD}_{strategy}_{rate}_seed{seed}.json"


def full_name(model: str) -> str:
    return result_name(model, "random", FULL_RATE, FULL_SEED)
