"""Evaluation metrics: where each one is stored in ``results/`` and how to read it.

Every metric script in ``evaluation/`` reads ``results/{dir}/codebleu_score/{name}.json``
(the generated code) and writes ``results/{dir}/{Metric.dir}/{name}.json`` with
  * a corpus-level block ``payload[Metric.block][Metric.field]`` and
  * one per-sample value ``sample[Metric.sample_key]`` in ``payload["samples"]``.
Per-sample CodeBLEU lives in its own directory (``codebleu_sample_score``).
All metrics are "higher is better"; ``scale`` maps a per-sample value onto [0, 1].
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Metric:
    name: str          # identifier used in the analysis CSVs
    label: str         # label used in the figures
    dir: str           # corpus-level result directory
    block: str         # top-level key of the corpus-level block
    field: str         # field of the corpus-level block
    sample_dir: str    # directory that holds the per-sample value
    sample_key: str    # key of the per-sample value
    scale: float = 1.0


METRICS = {m.name: m for m in [
    Metric("codebleu", "CodeBLEU", "codebleu_score", "codebleu", "codebleu",
           "codebleu_sample_score", "codebleu"),
    Metric("crystalbleu", "CrystalBLEU", "crystalbleu_score", "crystalbleu", "crystalbleu",
           "crystalbleu_score", "crystalbleu"),
    Metric("codebertscore", "CodeBERTScore", "codebertscore", "codebertscore", "f1",
           "codebertscore", "codebertscore_f1"),
    Metric("syntax", "SyntaxValid", "syntax_valid_score", "syntax_valid", "syntax_valid_rate",
           "syntax_valid_score", "syntax_valid"),
    Metric("em", "Exact Match", "exact_match_score", "exact_match", "exact_match",
           "exact_match_score", "exact_match"),
    Metric("mi", "MI", "mi_score", "mi", "mi", "mi_score", "mi", 100.0),
    Metric("css", "CSS", "code_smell_score", "code_smell_score", "css", "code_smell_score", "css", 10.0),
]}

# CodeBLEU components stored per sample in codebleu_sample_score/
CODEBLEU_COMPONENTS = ("codebleu", "ngram_match_score", "weighted_ngram_match_score",
                       "syntax_match_score", "dataflow_match_score")
