#!/usr/bin/env python3
"""LoRA fine-tuning of a code LLM on a selected subset.

For every requested sampling rate r, the base model is fine-tuned on
data/selected/{task}/{strategy}/[seed{S}/]selected{r}.jsonl and the adapter is written to
models/adapters/{model}_lora_{task}_{strategy}_{r}[_seed{S}] (see common.config.adapter_path).

Hyper-parameters (identical for every model, task, strategy and rate)
  LoRA      r=16, alpha=32, dropout=0.05, target q/k/v/o projections, no bias
  training  3 epochs, lr 1e-4 (cosine, 5 % warm-up), batch 1 x grad. accumulation 8,
            fp16, max length 1024 tokens, gradient checkpointing, AdamW (fused)
  loss      cross-entropy on the target tokens only (the prompt is masked with -100);
            an EOS token is appended to every target

Besides the adapter, each run stores
  * {adapter}/source/                 the script, the run configuration and `pip freeze`
  * results/{task}/time/{model}_{strategy}.json   wall-clock training time (appended)
  * training_logs/{task}/{model}_{strategy}_{r}[_seed{S}].json  (unless --no-record)
        per-sample training loss and teacher-forced argmax prediction of every epoch;
        recorded from the logits of the training forward pass (no extra generation),
        so it does not change the training itself.

usage:
  python -m fine_tuning.lora {task} {model} {strategy} [--seed S] [--ratios 10 20 ...]
    task     : CRF | CTrans | refactor
    model    : llama | deepseek | qwen  (or the full model name)
    strategy : random | consistency | complexity | dual
    --seed   : only for random / consistency
    --ratios : default 10 20 30 40 50 60; the full-data model is `random --seed 42 --ratios 100`
    --refactor-prompt : refactoring only; per-sample (default) uses the instruction of each example,
               fixed uses "Refactoring the following Java Code." (see README, "Provenance")
"""
import argparse
import contextlib
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import torch
import torch.nn.functional as F
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer,
                          TrainingArguments)

from common.config import (RATES, REFACTOR_FIXED_INSTRUCTION, RESULTS_DIR, SEEDED_STRATEGIES, STRATEGIES, TASKS,
                           TRAINING_LOG_DIR, adapter_path, base_model_path, build_prompt, resolve_model,
                           selected_path)

SCRIPT_PATH = os.path.abspath(__file__)

LORA_HPARAMS = dict(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM",
)
TRAIN_HPARAMS = dict(
    per_device_train_batch_size=1,
    gradient_accumulation_steps=8,
    num_train_epochs=3,
    learning_rate=1e-4,
    lr_scheduler_type="cosine",
    warmup_ratio=0.05,
    fp16=True,
    max_length=1024,
    gradient_checkpointing=True,
    optim="adamw_torch_fused",
)


# ======================================================================
# GPU memory helpers
# ======================================================================
def free_gpu_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def log_gpu_memory(tag: str = ""):
    if not torch.cuda.is_available():
        return
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024 ** 3
        reserved = torch.cuda.memory_reserved(i) / 1024 ** 3
        print(f"[GPU Memory] {tag} | device={i} | allocated={allocated:.2f}GB | reserved={reserved:.2f}GB")


@contextlib.contextmanager
def gpu_memory_guard(tag: str = ""):
    """Free GPU memory when the block exits (also on error)."""
    log_gpu_memory(f"{tag} [before]")
    try:
        yield
    finally:
        free_gpu_memory()
        log_gpu_memory(f"{tag} [after]")


# ======================================================================
# Snapshot of the run (script, configuration, environment)
# ======================================================================
def _git_info() -> dict:
    info = {"commit": None, "branch": None, "dirty": None}
    try:
        run = lambda cmd: subprocess.check_output(cmd, cwd=os.path.dirname(SCRIPT_PATH),
                                                  stderr=subprocess.DEVNULL, text=True).strip()
        info["commit"] = run(["git", "rev-parse", "HEAD"])
        info["branch"] = run(["git", "rev-parse", "--abbrev-ref", "HEAD"])
        info["dirty"] = bool(run(["git", "status", "--porcelain"]))
    except Exception:
        pass
    return info


def save_source_snapshot(save_directory: str, run_config: dict):
    """Write {save_directory}/source/{lora.py, run_config.json, requirements_freeze.txt}."""
    src_dir = os.path.join(save_directory, "source")
    os.makedirs(src_dir, exist_ok=True)
    shutil.copy2(SCRIPT_PATH, os.path.join(src_dir, os.path.basename(SCRIPT_PATH)))

    config = dict(run_config)
    config.update({
        "saved_at": datetime.now().isoformat(timespec="seconds"),
        "script_path": SCRIPT_PATH,
        "command_line": " ".join([sys.executable] + sys.argv),
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "gpu_names": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
        if torch.cuda.is_available() else [],
        "git": _git_info(),
    })
    with open(os.path.join(src_dir, "run_config.json"), "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, ensure_ascii=False)
    try:
        freeze = subprocess.check_output([sys.executable, "-m", "pip", "freeze"],
                                         stderr=subprocess.DEVNULL, text=True)
        with open(os.path.join(src_dir, "requirements_freeze.txt"), "w", encoding="utf-8") as f:
            f.write(freeze)
    except Exception:
        pass
    print(f"[INFO] Saved source snapshot -> {src_dir}")


# ======================================================================
# Data
# ======================================================================
def format_example(task, example, refactor_prompt="per-sample"):
    """Prompt / target pair. Refactoring uses the per-sample instruction of the example
    (or the fixed instruction with refactor_prompt="fixed")."""
    instruction = None
    if task == "refactor":
        instruction = example["instruction"] if refactor_prompt == "per-sample" else REFACTOR_FIXED_INSTRUCTION
    return {"prompt": build_prompt(task, example["input"], instruction), "target": example["output"]}


def make_tokenize_fn(tokenizer, max_length: int):
    """Tokenize prompt + target + EOS; the prompt tokens are masked out of the loss."""
    def tokenize(batch):
        out = {"input_ids": [], "attention_mask": [], "labels": [], "example_id": []}
        for ex_id, prompt, target in zip(batch["example_id"], batch["prompt"], batch["target"]):
            full = tokenizer(prompt + target + tokenizer.eos_token, truncation=True, max_length=max_length)
            prompt_ids = tokenizer(prompt, truncation=True, max_length=max_length,
                                   add_special_tokens=False)["input_ids"]
            labels = full["input_ids"].copy()
            labels[:len(prompt_ids)] = [-100] * len(prompt_ids)
            out["input_ids"].append(full["input_ids"])
            out["attention_mask"].append(full["attention_mask"])
            out["labels"].append(labels)
            out["example_id"].append(ex_id)
        return out
    return tokenize


class CollatorWithIds:
    """DataCollatorForSeq2Seq that passes the example id through."""

    def __init__(self, base_collator):
        self.base_collator = base_collator

    def __call__(self, features):
        ids = [f.pop("example_id") for f in features] if "example_id" in features[0] else None
        batch = self.base_collator(features)
        if ids is not None:
            batch["example_id"] = torch.tensor(ids, dtype=torch.long)
        return batch


# ======================================================================
# Trainer that records per-sample loss / teacher-forced prediction
# ======================================================================
class RecordingTrainer(Trainer):
    """Records, for every training example and epoch, the per-sample CE loss over the target
    tokens and the teacher-forced argmax prediction, taken from the logits of the forward
    pass that is used for training (no additional generation)."""

    def __init__(self, *args, tokenizer_for_decode=None, record_enabled=True, record_chunk=128, **kwargs):
        super().__init__(*args, **kwargs)
        self.tok = tokenizer_for_decode
        self.record_enabled = record_enabled
        self.record_chunk = record_chunk
        self.records = {}          # {epoch: {example_id: {...}}}
        self.record_time_sec = 0.0

    @torch.no_grad()
    def _per_sample_loss_and_pred(self, logits, labels):
        shift_logits = logits[:, :-1, :].detach()
        shift_labels = labels[:, 1:]
        B, T, V = shift_logits.shape
        total = torch.zeros(B, device=shift_logits.device, dtype=torch.float32)
        count = torch.zeros(B, device=shift_logits.device, dtype=torch.float32)
        preds = torch.empty(B, T, dtype=torch.long, device=shift_logits.device)
        for s in range(0, T, self.record_chunk):       # chunked over time to save memory
            e = min(s + self.record_chunk, T)
            lg = shift_logits[:, s:e, :].float()        # CE in fp32 for stability
            lb = shift_labels[:, s:e]
            preds[:, s:e] = lg.argmax(dim=-1)
            tok_loss = F.cross_entropy(lg.reshape(-1, V), lb.reshape(-1), reduction="none",
                                       ignore_index=-100).view(B, e - s)
            m = (lb != -100)
            total += (tok_loss * m).sum(dim=1).float()
            count += m.sum(dim=1).float()
            del lg, tok_loss
        return (total / count.clamp(min=1)).tolist(), preds, (shift_labels != -100), count.tolist()

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        example_ids = inputs.pop("example_id", None)
        loss, outputs = super().compute_loss(model, inputs, return_outputs=True, **kwargs)
        if self.record_enabled and example_ids is not None:
            t0 = time.time()
            try:
                logits = outputs.logits if hasattr(outputs, "logits") else outputs["logits"]
                losses, preds, mask, n_tokens = self._per_sample_loss_and_pred(logits, inputs["labels"])
                bucket = self.records.setdefault(int(self.state.epoch or 0), {})
                for b, ex_id in enumerate(example_ids.tolist()):
                    bucket[ex_id] = {
                        "loss": float(losses[b]),
                        "prediction": self.tok.decode(preds[b][mask[b]].tolist(), skip_special_tokens=True),
                        "num_target_tokens": int(n_tokens[b]),
                        "global_step": int(self.state.global_step),
                    }
                del preds, mask
            except Exception as err:   # recording must never stop training
                print(f"[WARN] record failed at step {self.state.global_step}: {err}")
            self.record_time_sec += time.time() - t0
        return (loss, outputs) if return_outputs else loss

    def dump_records(self, record_path: str, meta_by_id: dict, run_meta: dict = None):
        if not self.records:
            print("[WARN] no records to dump")
            return
        os.makedirs(os.path.dirname(record_path) or ".", exist_ok=True)
        output = {
            **(run_meta or {}),
            "record_overhead_sec": self.record_time_sec,
            "note": ("prediction is teacher-forced argmax during training (not autoregressive "
                     "generation); loss is the per-sample mean CE over unmasked target tokens."),
            "epochs": [],
        }
        for epoch_idx in sorted(self.records):
            bucket = self.records[epoch_idx]
            rows = [{"id": ex_id, "input": meta_by_id.get(ex_id, {}).get("input"),
                     "reference": meta_by_id.get(ex_id, {}).get("reference"), **bucket[ex_id]}
                    for ex_id in sorted(bucket)]
            losses = [r["loss"] for r in rows]
            output["epochs"].append({"epoch": epoch_idx + 1, "num_samples": len(rows),
                                     "mean_loss": sum(losses) / max(len(losses), 1), "records": rows})
        with open(record_path, "w", encoding="utf-8") as f:
            json.dump(output, f, indent=2, ensure_ascii=False)
        print(f"[INFO] Saved training records -> {record_path}")


# ======================================================================
# One fine-tuning run
# ======================================================================
def train(model_path: str, data_path: str, save_directory: str, task: str, record_path: str,
          run_meta: dict, record_predictions: bool = True, refactor_prompt: str = "per-sample") -> float:
    """Fine-tune once and return the training time in seconds."""
    os.makedirs(save_directory, exist_ok=True)
    snapshot_config = {**run_meta, "model_path": model_path, "data_path": data_path,
                       "save_directory": save_directory, "task": task, "lora_config": LORA_HPARAMS,
                       "training_args": TRAIN_HPARAMS, "record_predictions": record_predictions,
                       "record_path": os.path.abspath(record_path)}
    save_source_snapshot(save_directory, snapshot_config)   # before training, in case it fails

    # 1. data
    dataset = load_dataset("json", data_files=data_path)
    dataset = dataset.map(lambda example: format_example(task, example, refactor_prompt))
    train_split = dataset["train"]
    train_split = train_split.add_column("example_id", list(range(len(train_split))))
    dataset["train"] = train_split
    meta_by_id = {i: {"input": a, "reference": b}
                  for i, a, b in zip(train_split["example_id"], train_split["input"], train_split["output"])}

    # 2. tokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    tokenizer.pad_token = tokenizer.eos_token
    tokenized = dataset.map(make_tokenize_fn(tokenizer, TRAIN_HPARAMS["max_length"]), batched=True,
                            remove_columns=dataset["train"].column_names)
    del dataset, train_split
    gc.collect()

    # 3. model + LoRA
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float16, device_map="auto")
    model.config.use_cache = False          # required with gradient checkpointing
    model = get_peft_model(model, LoraConfig(**LORA_HPARAMS))
    model.print_trainable_parameters()
    log_gpu_memory("after LoRA wrap")

    collator = CollatorWithIds(DataCollatorForSeq2Seq(tokenizer, model=model, padding=True,
                                                      pad_to_multiple_of=8, label_pad_token_id=-100))
    args = TrainingArguments(
        output_dir=save_directory + "_checkpoints",
        per_device_train_batch_size=TRAIN_HPARAMS["per_device_train_batch_size"],
        gradient_accumulation_steps=TRAIN_HPARAMS["gradient_accumulation_steps"],
        num_train_epochs=TRAIN_HPARAMS["num_train_epochs"],
        learning_rate=TRAIN_HPARAMS["learning_rate"],
        lr_scheduler_type=TRAIN_HPARAMS["lr_scheduler_type"],
        warmup_ratio=TRAIN_HPARAMS["warmup_ratio"],
        fp16=TRAIN_HPARAMS["fp16"],
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=3,
        gradient_checkpointing=TRAIN_HPARAMS["gradient_checkpointing"],
        report_to="none",
        dataloader_drop_last=True,
        remove_unused_columns=False,       # keep example_id
        optim=TRAIN_HPARAMS["optim"],
    )
    save_source_snapshot(args.output_dir, snapshot_config)

    trainer = RecordingTrainer(model=model, args=args, train_dataset=tokenized["train"],
                               data_collator=collator, tokenizer_for_decode=tokenizer,
                               record_enabled=record_predictions)

    # 4. train
    start = time.time()
    with gpu_memory_guard("training"):
        trainer.train()
    elapsed = time.time() - start
    print(f"[INFO] Training finished in {elapsed:.1f}s ({elapsed / 60:.2f}min)")

    # 5. save adapter, records, final snapshot
    model.save_pretrained(save_directory)
    tokenizer.save_pretrained(save_directory)
    if record_predictions:
        trainer.dump_records(record_path, meta_by_id, run_meta={**run_meta, "task": task, "data_path": data_path,
                                                                "save_directory": save_directory,
                                                                "training_time_sec": elapsed})
    save_source_snapshot(save_directory, {**snapshot_config, "status": "completed",
                                          "training_time_sec": elapsed, "training_time_min": elapsed / 60,
                                          "record_overhead_sec": trainer.record_time_sec})

    del model, trainer, tokenized, collator, tokenizer, meta_by_id
    free_gpu_memory()
    return elapsed


# ======================================================================
# CLI
# ======================================================================
def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("task", choices=TASKS)
    ap.add_argument("model", help="llama | deepseek | qwen (or the full model name)")
    ap.add_argument("strategy", choices=STRATEGIES)
    ap.add_argument("--seed", type=int, default=42, help="subset seed (random / consistency only)")
    ap.add_argument("--ratios", type=int, nargs="+", default=RATES, help="sampling rates in %% (default: 10..60)")
    ap.add_argument("--refactor-prompt", choices=["per-sample", "fixed"], default="per-sample",
                    help="refactoring only: training instruction (default: per-sample)")
    ap.add_argument("--no-record", action="store_true", help="do not record per-sample training loss/predictions")
    args = ap.parse_args()

    model = resolve_model(args.model)
    seeded = args.strategy in SEEDED_STRATEGIES
    seed = args.seed if seeded else None
    model_path = str(base_model_path(model))

    results = []
    for ratio in args.ratios:
        data_path = str(selected_path(args.task, args.strategy, ratio, seed))
        save_directory = str(adapter_path(model, args.task, args.strategy, ratio, seed))
        record_name = f"{model}_{args.strategy}_{ratio}" + (f"_seed{seed}" if seeded else "") + ".json"
        record_path = str(TRAINING_LOG_DIR / args.task / record_name)
        print(f"\n{'=' * 60}\n[INFO] task={args.task} model={model} strategy={args.strategy} "
              f"ratio={ratio}% seed={seed}\n{'=' * 60}")
        run_meta = {"model_name": model, "selection_strategy": args.strategy, "data_ratio_percent": ratio,
                    "seed": args.seed, "refactor_prompt": args.refactor_prompt if args.task == "refactor" else None}
        with gpu_memory_guard(f"ratio={ratio}%"):
            elapsed = train(model_path, data_path, save_directory, args.task, record_path, run_meta,
                            record_predictions=not args.no_record, refactor_prompt=args.refactor_prompt)
        result = {"model": model, "task": args.task, "selection_strategy": args.strategy,
                  "data_ratio_percent": ratio, "data_path": data_path,
                  "training_time_sec": elapsed, "training_time_min": elapsed / 60}
        if seeded:
            result["seed"] = seed
        results.append(result)

    # training times are appended to results/{task}/time/{model}_{strategy}.json
    time_path = Path(RESULTS_DIR) / args.task / "time" / f"{model}_{args.strategy}.json"
    time_path.parent.mkdir(parents=True, exist_ok=True)
    existing = json.loads(time_path.read_text(encoding="utf-8")) if time_path.exists() else []
    time_path.write_text(json.dumps(existing + results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[INFO] Saved training times -> {time_path}")


if __name__ == "__main__":
    main()
