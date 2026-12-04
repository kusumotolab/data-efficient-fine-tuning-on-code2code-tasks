#!/usr/bin/env python3
"""Derive the line-based refactoring files from the RefBERT rename-refactoring JSON.

data/original/refactor/javaref_{train,test}_rename_full.json is a list of
{"instruction", "input", "output"} objects. The pipeline reads one example per line:
  {training,test}.before       <- input
  {training,test}.after        <- output
  {training,test}.instruction  <- instruction
The shipped line files are exactly these fields; this tool documents (and can redo) the step.

usage: python tools/split_refactor_json.py [data/original/refactor]
"""
import json
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data/original/refactor")
for split, prefix in [("train", "training"), ("test", "test")]:
    records = json.loads((root / f"javaref_{split}_rename_full.json").read_text(encoding="utf-8"))
    for field, ext in [("input", "before"), ("output", "after"), ("instruction", "instruction")]:
        with (root / f"{prefix}.{ext}").open("w", encoding="utf-8") as f:
            f.writelines(r[field] + "\n" for r in records)
    print(f"{split}: {len(records)} examples")
