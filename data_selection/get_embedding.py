#!/usr/bin/env python3
"""Step 2 of data selection: embed every training input with OpenAI text-embedding-3-large.

Requires OPENAI_API_KEY (environment variable or a .env file in the package root).
The shipped data/pca/{task}/pca_result.npz already contains the result of steps 1-3,
so this (paid) step is only needed to rebuild the embeddings from scratch.

Input : data/intermediate/{task}/complexity.npz
Output: data/intermediate/{task}/embedding.npz with
          input_src, output_src, complexity, embedding[, instruction_src]

usage: python -m data_selection.get_embedding {CRF|CTrans|refactor}
"""
import argparse
import os
import time

import numpy as np
from dotenv import load_dotenv
from openai import OpenAI

from common.config import INTERMEDIATE_DIR, ROOT, TASKS

EMBEDDING_MODEL = "text-embedding-3-large"
MAX_ATTEMPTS = 8


def embed(client, text):
    """One embedding; transient API errors (rate limit, network) are retried with backoff."""
    for attempt in range(MAX_ATTEMPTS):
        try:
            return client.embeddings.create(model=EMBEDDING_MODEL, input=[text]).data[0].embedding
        except Exception as e:
            if attempt == MAX_ATTEMPTS - 1:
                raise
            wait = min(60, 2 ** attempt)
            print(f"[WARN] attempt {attempt + 1} failed ({type(e).__name__}: {e}); retry in {wait}s")
            time.sleep(wait)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    args = ap.parse_args()

    load_dotenv(ROOT / ".env")
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY is not set (environment or .env)")

    in_path = INTERMEDIATE_DIR / args.task / "complexity.npz"
    out_path = INTERMEDIATE_DIR / args.task / "embedding.npz"
    if not in_path.is_file():
        raise FileNotFoundError(f"{in_path} not found: run data_selection.calculate_complexity first")

    data = np.load(in_path, allow_pickle=True)
    inputs = list(data["input_source_codes"])
    client = OpenAI(api_key=api_key)

    embeddings = []
    for i, src in enumerate(inputs):
        embeddings.append(embed(client, src))
        if i % 100 == 0:
            print(f"[INFO] embedded {i}/{len(inputs)}")

    save = dict(
        input_src=np.array(inputs),
        output_src=np.array(list(data["output_source_codes"])),
        complexity=np.array(list(data["complexities"])),
        embedding=np.array(embeddings),
    )
    if "instruction_source_codes" in data.files:
        save["instruction_src"] = np.array(list(data["instruction_source_codes"]))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **save)
    print(f"[INFO] saved {out_path} (embedding shape {save['embedding'].shape})")


if __name__ == "__main__":
    main()
