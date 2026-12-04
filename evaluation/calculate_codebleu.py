#!/usr/bin/env python3
"""Generate code for the test set of a task and compute corpus-level CodeBLEU.

Greedy decoding (do_sample=False, max 512 new tokens, prompt truncated to 1024 tokens) with
the base model plus a LoRA adapter, or with the base model alone (rate 0 = zero-shot).
The generated code of every test example is stored with the score; all other metrics
(evaluation/calculate_*.py) are computed from these files, so generation runs only once.

Output
  in-task     results/{task}/codebleu_score/{model}_lora_{strategy}_{rate}[_seed{S}].json
  zero-shot   results/{task}/codebleu_score/{model}_base.json
  cross-task  results/{task}_ft-{ft_task}/codebleu_score/...   (--ft-task: model tuned on ft_task)
  {"timestamp", "config", "codebleu": {codebleu, ngram_match_score, weighted_ngram_match_score,
   syntax_match_score, dataflow_match_score}, "generation_time", "samples": [{id, [instruction],
   input, reference, prediction, generation_time_sec}]}

Refactoring prompts (see README): --refactor-prompt fixed uses the instruction
"Refactoring the following Java Code." for every example (used for the in-task refactoring
results and the zero-shot refactoring baseline); --refactor-prompt per-sample uses the
per-sample instruction of data/original/refactor/test.instruction, the same template as in
training (it is then stored with each sample).

usage:
  python -m evaluation.calculate_codebleu {task} {model} {strategy} [--seed S] [--ratios 10 20 ...]
                                          [--ft-task T] [--refactor-prompt fixed|per-sample]
    --ratios accepts 0-100, "base" (= 0, zero-shot) and "full" (= 100)
"""
import argparse
import gc
import json
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
from codebleu import calc_codebleu
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

from common.config import (CODEBLEU_LANG, FT_METHOD, ORIGINAL_DIR, RATES, REFACTOR_FIXED_INSTRUCTION,
                           RESULTS_DIR, SEEDED_STRATEGIES, STRATEGIES, TASKS, TEST_FILES, adapter_path,
                           base_model_path, base_name, build_prompt, resolve_model, result_dir_name,
                           result_name)

MAX_INPUT_TOKENS = 1024
MAX_NEW_TOKENS = 512

# Sanity check against tokenizers that drop whitespace (see README, DeepSeek tokenizer):
# abort with exit code 3 when >= 30 % of the first >= 5 outputs contain no space at all.
WHITESPACE_EXIT_CODE = 3
WHITESPACE_MIN_SAMPLES = 5
WHITESPACE_ABORT_RATE = 0.3


def has_no_whitespace(prediction: str) -> bool:
    return len(prediction) >= 30 and re.search(r"[ \t]", prediction) is None


def abort_whitespace(message: str):
    print(f"\n[ABORT] whitespace is lost in tokenization: {message}", flush=True)
    sys.exit(WHITESPACE_EXIT_CODE)


def load_model(model_path: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, device_map="auto",
                                                 trust_remote_code=True)
    if adapter is not None:
        print(f"Loading LoRA adapter: {adapter}")
        model = PeftModel.from_pretrained(model, adapter)
    model.eval()
    return model, tokenizer


def load_test_data(task: str, refactor_prompt: str):
    """(inputs, references, instructions); instructions is None when the task instruction is used."""
    in_file, ref_file, instr_file = TEST_FILES[task]

    def read(rel):
        with open(ORIGINAL_DIR / rel, "r") as f:
            return [line.strip() for line in f if line.strip()]

    inputs, references = read(in_file), read(ref_file)
    instructions = None
    if task == "refactor":
        if refactor_prompt == "per-sample":
            instructions = read(instr_file)
            assert len(instructions) == len(inputs)
    assert len(inputs) == len(references), f"line count differs: {len(inputs)} vs {len(references)}"
    print(f"Loaded {len(inputs)} test examples")
    return inputs, references, instructions


def generate(task, model, tokenizer, inputs, instructions, fixed_instruction, check_whitespace):
    predictions, times = [], []
    n_no_ws, prompt_checked = 0, False
    device = next(model.parameters()).device
    is_cuda = device.type == "cuda"

    for i, code in enumerate(tqdm(inputs, desc="Generating")):
        instruction = instructions[i] if instructions is not None else fixed_instruction
        prompt = build_prompt(task, code, instruction)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=MAX_INPUT_TOKENS).to(device)

        if check_whitespace and not prompt_checked and enc["input_ids"].shape[1] < MAX_INPUT_TOKENS:
            decoded = tokenizer.decode(enc["input_ids"][0], skip_special_tokens=True)
            if decoded != prompt:
                abort_whitespace(f"the prompt does not survive a round trip: {decoded[:200]!r}")
            prompt_checked = True

        if is_cuda:
            torch.cuda.synchronize(device)
        start = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=MAX_NEW_TOKENS, do_sample=False,
                                 pad_token_id=tokenizer.eos_token_id, use_cache=False)
        if is_cuda:
            torch.cuda.synchronize(device)
        times.append(time.perf_counter() - start)

        pred = tokenizer.decode(out[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).strip()
        predictions.append(pred)

        if check_whitespace:
            n_no_ws += has_no_whitespace(pred)
            n = len(predictions)
            if n >= WHITESPACE_MIN_SAMPLES and n_no_ws / n >= WHITESPACE_ABORT_RATE:
                abort_whitespace(f"{n_no_ws} of {n} outputs have no space, e.g. {pred[:200]!r}")
        del enc, out
    return predictions, times


def save_results(path: Path, config, score, inputs, references, predictions, times, instructions):
    total = sum(times)
    result = {
        "timestamp": datetime.now().isoformat(),
        "config": {**config, "num_samples": len(inputs)},
        "codebleu": {k: round(score[k], 4) for k in ("codebleu", "ngram_match_score",
                                                      "weighted_ngram_match_score",
                                                      "syntax_match_score", "dataflow_match_score")},
        "generation_time": {"total_sec": round(total, 2),
                            "mean_sec_per_sample": round(total / len(times), 3) if times else 0.0},
        "samples": [
            {"id": i,
             **({"instruction": instructions[i]} if instructions is not None else {}),
             "input": src, "reference": ref, "prediction": pred, "generation_time_sec": round(t, 3)}
            for i, (src, ref, pred, t) in enumerate(zip(inputs, references, predictions, times))
        ],
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print(f"Results saved to: {path}")


def parse_ratio(value: str) -> int:
    aliases = {"base": 0, "full": 100}
    try:
        r = aliases[value] if value in aliases else int(value)
    except ValueError:
        raise argparse.ArgumentTypeError(f"invalid ratio '{value}' (0-100, 'base' or 'full')")
    if not 0 <= r <= 100:
        raise argparse.ArgumentTypeError(f"ratio out of range: {r}")
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS, help="evaluation task (test set, prompt, CodeBLEU language)")
    ap.add_argument("model", help="llama | deepseek | qwen (or the full model name)")
    ap.add_argument("strategy", choices=STRATEGIES)
    ap.add_argument("--seed", type=int, default=None, help="subset seed (random / consistency)")
    ap.add_argument("--ratios", type=parse_ratio, nargs="+", default=RATES,
                    help="rates in %%; 'base' (0) = zero-shot base model, 'full' (100) = full-data FT")
    ap.add_argument("--ft-task", choices=TASKS, default=None,
                    help="task the adapter was tuned on (default: the evaluation task)")
    ap.add_argument("--refactor-prompt", choices=["fixed", "per-sample"], default="fixed",
                    help="refactoring only: fixed instruction or per-sample instruction (default: fixed)")
    ap.add_argument("--limit", type=int, default=None, help="only the first N test examples (smoke test)")
    ap.add_argument("--check-whitespace", action="store_true",
                    help=f"abort with exit code {WHITESPACE_EXIT_CODE} if the outputs lose their whitespace")
    args = ap.parse_args()

    model_name = resolve_model(args.model)
    seeded = args.strategy in SEEDED_STRATEGIES
    if any(r != 0 for r in args.ratios) and seeded and args.seed is None:
        ap.error(f"--seed is required for strategy '{args.strategy}'")
    ft_task = args.ft_task or args.task
    model_path = str(base_model_path(model_name))
    fixed_instruction = REFACTOR_FIXED_INSTRUCTION if args.task == "refactor" else None
    inputs, references, instructions = load_test_data(args.task, args.refactor_prompt)
    if args.limit is not None:
        inputs, references = inputs[:args.limit], references[:args.limit]
        instructions = instructions[:args.limit] if instructions is not None else None

    for ratio in args.ratios:
        if ratio == 0:
            adapter, out_dir, name = None, args.task, base_name(model_name)
        else:
            adapter = str(adapter_path(model_name, ft_task, args.strategy, ratio, args.seed if seeded else None))
            out_dir = result_dir_name(args.task, ft_task)
            name = result_name(model_name, args.strategy, ratio, args.seed if seeded else None)
        print(f"\n{'=' * 40}\nEval task: {args.task} | FT task: {ft_task} | rate: {ratio}% | "
              f"adapter: {adapter or 'none (zero-shot)'}\n{'=' * 40}")

        model, tokenizer = load_model(model_path, adapter)
        predictions, times = generate(args.task, model, tokenizer, inputs, instructions, fixed_instruction,
                                      args.check_whitespace)
        del model
        torch.cuda.empty_cache()

        score = calc_codebleu([[r] for r in references], predictions, lang=CODEBLEU_LANG[args.task])
        print(f"CodeBLEU: {score['codebleu']:.4f}  (generation {sum(times):.1f}s)")

        config = {
            "eval_task": args.task,
            "ft_task": ft_task if ratio != 0 else None,
            "cross_task": ft_task != args.task and ratio != 0,
            "base_model_name": model_name,
            "ft_method_name": FT_METHOD,
            "selection_strategy": args.strategy,
            "seed": args.seed,
            "base_model_path": model_path,
            "ft_model_path": adapter,
        }
        save_results(RESULTS_DIR / out_dir / "codebleu_score" / name, config, score, inputs, references,
                     predictions, times, instructions)
        del tokenizer, predictions
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
