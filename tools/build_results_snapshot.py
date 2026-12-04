#!/usr/bin/env python3
"""Build the ``results/`` snapshot shipped with this package from a full experiment tree.

This is a packaging tool: it documents exactly how the shipped ``results/`` directory was
derived from the original experiment repository. Reviewers do not need to run it.

What it does
  * keeps only the files of the experimental design reported in the paper
      - in-task result directories ``results/{CRF,CTrans,refactor}/``:
          {model}_base.json                                   (0 % FT, zero-shot)
          {model}_lora_{random,consistency}_{10..60}_seed{0,7,42,123,314}.json
          {model}_lora_{complexity,dual}_{10..60}.json
          {model}_lora_random_100_seed42.json                 (full-data FT)
      - cross-task result directories ``results/{eval}_ft-{ft}/``:
          {model}_lora_random_{10..60}_seed{0,7,42,123,314}.json
      - ``results/{task}/time/*.json`` (fine-tuning wall-clock times)
  * copies ``codebleu_score/`` (generated code + corpus CodeBLEU) and
    ``codebleu_sample_score/`` byte for byte;
  * writes the other metric directories without the per-sample text fields
    (``input``, ``reference``, ``prediction``, ``instruction``, ``generation_time_sec``),
    which are identical to the ones in ``codebleu_score/`` of the same file name.
    Every score, flag and top-level block is kept unchanged.

usage: python tools/build_results_snapshot.py SRC_RESULTS_DIR DST_RESULTS_DIR [--jobs 16]
"""
import argparse
import json
import re
import shutil
from multiprocessing import Pool
from pathlib import Path

MODELS = ["codellama-7b-instruct-hf", "deepseek-coder-6.7b-instruct", "qwen2.5-coder-7b-instruct"]
TASKS = ["CRF", "CTrans", "refactor"]
RATES = [10, 20, 30, 40, 50, 60]
SEEDS = [0, 7, 42, 123, 314]
VERBATIM_DIRS = {"codebleu_score", "codebleu_sample_score"}
COMPACT_DIRS = {"crystalbleu_score", "codebertscore", "syntax_valid_score", "exact_match_score",
                "mi_score", "code_smell_score"}
TEXT_KEYS = ("input", "reference", "prediction", "instruction", "generation_time_sec")


def in_task_names():
    names = set()
    for m in MODELS:
        names.add(f"{m}_base.json")
        names.add(f"{m}_lora_random_100_seed42.json")
        for r in RATES:
            for s in ("random", "consistency"):
                names.update(f"{m}_lora_{s}_{r}_seed{seed}.json" for seed in SEEDS)
            for s in ("complexity", "dual"):
                names.add(f"{m}_lora_{s}_{r}.json")
    return names


def cross_task_names():
    return {f"{m}_lora_random_{r}_seed{seed}.json" for m in MODELS for r in RATES for seed in SEEDS}


def compact(job):
    src, dst = job
    with src.open(encoding="utf-8") as f:
        payload = json.load(f)
    for s in payload.get("samples", []):
        for k in TEXT_KEYS:
            s.pop(k, None)
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    return dst


def copy(job):
    src, dst = job
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return dst


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--jobs", type=int, default=16)
    args = ap.parse_args()

    jobs_copy, jobs_compact = [], []
    pattern = re.compile(r"^(CRF|CTrans|refactor)(_ft-(CRF|CTrans|refactor))?$")
    for rdir in sorted(p for p in args.src.iterdir() if p.is_dir() and pattern.match(p.name)):
        keep = cross_task_names() if "_ft-" in rdir.name else in_task_names()
        if rdir.name in TASKS and (rdir / "time").is_dir():
            for p in sorted((rdir / "time").glob("*.json")):
                jobs_copy.append((p, args.dst / rdir.name / "time" / p.name))
        for mdir in sorted(VERBATIM_DIRS | COMPACT_DIRS):
            for name in sorted(keep):
                p = rdir / mdir / name
                if not p.exists():
                    continue
                job = (p, args.dst / rdir.name / mdir / name)
                (jobs_copy if mdir in VERBATIM_DIRS else jobs_compact).append(job)

    print(f"{len(jobs_copy)} file(s) to copy, {len(jobs_compact)} file(s) to compact", flush=True)
    with Pool(args.jobs) as pool:
        for i, _ in enumerate(pool.imap_unordered(copy, jobs_copy, chunksize=16), 1):
            if i % 1000 == 0:
                print(f"  copied {i}/{len(jobs_copy)}", flush=True)
        for i, _ in enumerate(pool.imap_unordered(compact, jobs_compact, chunksize=4), 1):
            if i % 1000 == 0:
                print(f"  compacted {i}/{len(jobs_compact)}", flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    main()
