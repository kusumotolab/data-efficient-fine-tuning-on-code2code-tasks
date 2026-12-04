"""Reading and writing result JSON files, plus small statistics helpers shared by the analyses."""
from __future__ import annotations

import json
from pathlib import Path

from common.config import RESULTS_DIR
from common.metrics import METRICS

# ---------------------------------------------------------------------------
# Generated code
# ---------------------------------------------------------------------------
SAMPLE_KEYS = ("samples", "results", "predictions", "outputs", "data", "details")
FENCE_LANGS = ("java", "csharp", "c#", "cs", "python", "")
CODEBLEU_SAMPLE_KEYS = ("codebleu", "ngram_match_score", "weighted_ngram_match_score",
                        "syntax_match_score", "dataflow_match_score")
TEXT_KEYS = ("input", "reference", "prediction", "instruction", "generation_time_sec")


def extract_code(text: str, strip_fences: bool = True) -> str:
    """Drop a surrounding ```lang ... ``` markdown fence, if present."""
    if not isinstance(text, str):
        return ""
    if not strip_fences or "```" not in text:
        return text
    parts = text.split("```")
    if len(parts) < 3:
        return text
    body = parts[1]
    head, _, rest = body.partition("\n")
    if head.strip().lower() in FENCE_LANGS:
        body = rest
    return body


def load_samples(obj):
    """Return (list of samples, key under which it is stored)."""
    if isinstance(obj, list):
        return obj, None
    if isinstance(obj, dict):
        for key in SAMPLE_KEYS:
            if isinstance(obj.get(key), list):
                return obj[key], key
    raise ValueError("cannot locate a list of samples in the JSON file")


def write_metric_file(output_path: Path, payload, samples, key, block_name: str, block: dict,
                      keep_text: bool = False) -> None:
    """Write a metric result that mirrors the CodeBLEU file it was computed from.

    The ``codebleu`` block is replaced by ``block_name`` (placed just before the samples);
    ``timestamp`` / ``config`` / other top-level keys are kept. Unless ``keep_text`` is set the
    per-sample text fields (input / reference / prediction ...) are dropped: they are identical
    to the ones in ``codebleu_score/`` of the same file name.
    """
    if not keep_text:
        for s in samples:
            if isinstance(s, dict):
                for k in TEXT_KEYS:
                    s.pop(k, None)
    if isinstance(payload, dict):
        payload.pop("codebleu", None)
        payload.pop(block_name, None)
        if key is not None:
            payload[key] = samples
        out = {}
        for k, v in payload.items():
            if k == key:
                out[block_name] = block
            out[k] = v
        if key is None:
            out[block_name] = block
    else:
        out = {block_name: block, "samples": samples}
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2)


def codebleu_files(result_dir: str) -> list[Path]:
    """Generated-code files of one result directory (``results/{result_dir}/codebleu_score``)."""
    return sorted((RESULTS_DIR / result_dir / "codebleu_score").glob("*.json"))


# ---------------------------------------------------------------------------
# Reading scores
# ---------------------------------------------------------------------------
def load_corpus(path: Path) -> dict:
    """All top-level blocks of a result file without parsing ``samples`` (fast for large files)."""
    with path.open(encoding="utf-8") as f:
        head = f.read(262144)
    idx = head.find('\n  "samples":')
    if idx == -1:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    return json.loads(head[:idx].rstrip().rstrip(",") + "\n}")


def corpus_value(result_dir: str, metric: str, name: str) -> float | None:
    """Corpus-level score of ``metric`` in ``results/{result_dir}/.../{name}`` (None if missing)."""
    m = METRICS[metric]
    p = RESULTS_DIR / result_dir / m.dir / name
    if not p.exists():
        return None
    return float(load_corpus(p)[m.block][m.field])


def per_sample(path: Path, key: str) -> dict:
    """{sample id: value} of one per-sample key (samples without the key are skipped)."""
    with path.open(encoding="utf-8") as f:
        return {s["id"]: float(s[key]) for s in json.load(f)["samples"] if key in s}


def prompt_version(path: Path) -> str:
    """Refactoring results: 'new' if the per-sample instruction was used as the prompt
    (the instruction is then stored with each sample), 'old' for the fixed instruction."""
    with path.open(encoding="utf-8") as f:
        head = f.read(400000)
    i = head.find('"samples"')
    return "new" if '"instruction"' in head[i:i + 4000] else "old"


# ---------------------------------------------------------------------------
# Statistics
# ---------------------------------------------------------------------------
def holm(pvals):
    """Holm-Bonferroni adjusted p-values (same order as the input)."""
    m = len(pvals)
    order = sorted(range(m), key=lambda i: pvals[i])
    adj, running = [0.0] * m, 0.0
    for k, i in enumerate(order):
        running = max(running, min(1.0, (m - k) * pvals[i]))
        adj[i] = running
    return adj
