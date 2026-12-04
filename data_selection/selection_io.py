"""Input / output shared by the four data selection strategies."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from common.config import PCA_DIR, SELECTED_DIR


@dataclass
class Pool:
    """The full training set of one task, as projected by data_selection.pca."""
    input_src: np.ndarray
    output_src: np.ndarray
    instruction: np.ndarray     # "" for tasks without a per-sample instruction
    complexity: np.ndarray
    pca_reduced: np.ndarray

    def __len__(self):
        return len(self.input_src)


def load_pool(task: str) -> Pool:
    data = np.load(PCA_DIR / task / "pca_result.npz", allow_pickle=True)
    n = len(data["input_src"])
    instruction = data["instruction_src"] if "instruction_src" in data.files else np.array([""] * n)
    pool = Pool(data["input_src"], data["output_src"], instruction, data["complexity"],
                data["pca_reduced"])
    assert n == len(pool.output_src) == len(pool.complexity) == len(pool.pca_reduced) == len(pool.instruction)
    print(f"[INFO] {task}: {n} training examples")
    return pool


def output_dir(task: str, strategy: str, seed: int | None, root: Path | None = None) -> Path:
    d = (root or SELECTED_DIR) / task / strategy
    return d / f"seed{seed}" if seed is not None else d


def write_subset(pool: Pool, indices, path: Path) -> None:
    """One JSON object per line: {"input", "output", "instruction"} (input of fine_tuning.lora)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for i in indices:
            record = {
                "input": str(pool.input_src[i]),
                "output": str(pool.output_src[i]),
                "instruction": str(pool.instruction[i]),
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"[INFO] saved {len(indices)} examples -> {path}")
