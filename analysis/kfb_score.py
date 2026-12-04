"""
KFB (Knowledge-Forgetting Balance) score for fine-tuning evaluated with CodeBLEU.

    G   : acquisition gain on the target task (normalized gain; inverse of Chaudhry et al. 2018 intransigence)
    F_j : sample-level forgetting on retention task j (Chaudhry-style clipped drop, computed per sample
          so that gains on some samples cannot cancel losses on others; cf. Kalajdzievski 2024)
    R_j : retention = 1 - F_j (REM of Diaz-Rodriguez et al. 2018)
    P_j : positive transfer, reported separately (BWT+ of Diaz-Rodriguez et al. 2018)
    KFB : weighted harmonic mean of G and R (Xian et al. 2019)
    BFE : optional time discount KFB / (1 + T/tau)

Inputs are per-sample (sentence-level) scores in [0, 1] where higher is better: CodeBLEU by default, but
nothing below is CodeBLEU-specific except component_retention / sentence_codebleu / base_consistency.
In this package they are read from results/{task}/codebleu_sample_score/*.json
(made by evaluation/calculate_codebleu_per_sample.py) or, for the other metrics (CodeBERTScore, CrystalBLEU,
EM, syntax validity, MI / 100, CSS / 10), from each metric's results directory; see
analysis/kfb_analysis.py --metric. `python -m analysis.kfb_score` runs a demo on synthetic numbers.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

COMPONENTS = (
    "codebleu",
    "ngram_match_score",
    "weighted_ngram_match_score",
    "syntax_match_score",
    "dataflow_match_score",
)


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------
def acquisition_gain(target_base: Sequence[float], target_ft: Sequence[float], target_ref: float) -> float:
    """G = clip((S_ft - S_base) / (S_ref - S_base), 0, 1)."""
    s_base = float(np.mean(target_base))
    s_ft = float(np.mean(target_ft))
    denom = float(target_ref) - s_base
    if denom <= 0:
        raise ValueError(f"target_ref ({target_ref:.4f}) must exceed the base score ({s_base:.4f}).")
    return float(np.clip((s_ft - s_base) / denom, 0.0, 1.0))


def sample_forgetting(base: Sequence[float], ft: Sequence[float], tol: float = 0.0) -> float:
    """F = sum_i max(0, s_i(0) - s_i(n)) / sum_i s_i(0); drops <= tol are ignored as noise."""
    base = np.asarray(base, dtype=float)
    ft = np.asarray(ft, dtype=float)
    if base.shape != ft.shape:
        raise ValueError("base and ft must be paired per sample (same length and order).")
    drop = base - ft
    lost = np.where(drop > tol, drop, 0.0).sum()
    total = base.sum()
    return float(np.clip(lost / total, 0.0, 1.0)) if total > 0 else 0.0


def positive_transfer(base: Sequence[float], ft: Sequence[float], tol: float = 0.0) -> float:
    """P = sum_i max(0, s_i(n) - s_i(0)) / sum_i (1 - s_i(0))."""
    base = np.asarray(base, dtype=float)
    ft = np.asarray(ft, dtype=float)
    if base.shape != ft.shape:
        raise ValueError("base and ft must be paired per sample (same length and order).")
    gain = ft - base
    won = np.where(gain > tol, gain, 0.0).sum()
    room = (1.0 - base).sum()
    return float(np.clip(won / room, 0.0, 1.0)) if room > 0 else 0.0


def mean_bwt(base: Sequence[float], ft: Sequence[float]) -> float:
    """Naive mean difference (Lopez-Paz & Ranzato style); can hide forgetting via cancellation."""
    return float(np.mean(ft) - np.mean(base))


def weighted_harmonic(g: float, r: float, alpha: float = 0.5) -> float:
    """H_alpha = 1 / (alpha/G + (1-alpha)/R); 0 if either side is 0."""
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1).")
    if g <= 0 or r <= 0:
        return 0.0
    return 1.0 / (alpha / g + (1.0 - alpha) / r)


# ---------------------------------------------------------------------------
# Main score
# ---------------------------------------------------------------------------
@dataclass
class KFBResult:
    kfb: float
    gain: float
    retention: float
    retention_per_task: Dict[str, float]
    positive_transfer_per_task: Dict[str, float]
    mean_bwt_per_task: Dict[str, float]
    bfe: Optional[float] = None
    ci95: Optional[Tuple[float, float]] = None
    extra: Dict[str, object] = field(default_factory=dict)

    def summary(self) -> str:
        lines = [
            f"KFB = {self.kfb:.4f}" + (f"  (95% CI {self.ci95[0]:.4f}-{self.ci95[1]:.4f})" if self.ci95 else ""),
            f"  G (acquisition) = {self.gain:.4f}",
            f"  R (retention)   = {self.retention:.4f}",
        ]
        if self.bfe is not None:
            lines.append(f"  BFE (time-discounted) = {self.bfe:.4f}")
        for t in self.retention_per_task:
            lines.append(
                f"  [{t}] R={self.retention_per_task[t]:.4f}  P={self.positive_transfer_per_task[t]:.4f}"
                f"  meanBWT={self.mean_bwt_per_task[t]:+.4f}"
            )
        return "\n".join(lines)


def _core(target_base, target_ft, target_ref, ret_base, ret_ft, alpha, aggregate, tol):
    g = acquisition_gain(target_base, target_ft, target_ref)
    r_tasks = {t: 1.0 - sample_forgetting(ret_base[t], ret_ft[t], tol) for t in ret_base}
    vals = list(r_tasks.values())
    r = float(np.min(vals)) if aggregate == "min" else float(np.mean(vals))
    return weighted_harmonic(g, r, alpha), g, r, r_tasks


def kfb_score(
    target_base: Sequence[float],
    target_ft: Sequence[float],
    target_ref: float,
    retention_base: Mapping[str, Sequence[float]],
    retention_ft: Mapping[str, Sequence[float]],
    alpha: float = 0.5,
    aggregate: str = "mean",
    tol: float = 0.0,
    ft_hours: Optional[float] = None,
    tau_hours: Optional[float] = None,
    n_bootstrap: int = 0,
    seed: int = 0,
) -> KFBResult:
    """
    target_base / target_ft : per-sample CodeBLEU on the target test set (base model / FT model)
    target_ref              : reference upper bound on the target test set (e.g. mean CodeBLEU of a
                              full-data FT model); NOT 1.0 unless you really mean it
    retention_base / _ft    : {task_name: per-sample CodeBLEU} for tasks that should not be forgotten
    alpha                   : weight on acquisition (0.5 = equal)
    aggregate               : "mean" or "min" (worst-case) over retention tasks
    tol                     : per-sample drops <= tol are treated as noise
    ft_hours, tau_hours     : if both given, also return BFE = KFB / (1 + T/tau)
    n_bootstrap             : >0 to compute a 95% percentile CI by resampling test samples
    """
    if aggregate not in ("mean", "min"):
        raise ValueError('aggregate must be "mean" or "min".')
    if set(retention_base) != set(retention_ft):
        raise ValueError("retention_base and retention_ft must have the same task names.")
    if not retention_base:
        raise ValueError("at least one retention task is required.")

    tb, tf = np.asarray(target_base, float), np.asarray(target_ft, float)
    rb = {t: np.asarray(v, float) for t, v in retention_base.items()}
    rf = {t: np.asarray(v, float) for t, v in retention_ft.items()}

    kfb, g, r, r_tasks = _core(tb, tf, target_ref, rb, rf, alpha, aggregate, tol)

    ci = None
    if n_bootstrap > 0:
        rng = np.random.default_rng(seed)
        boots = []
        for _ in range(n_bootstrap):
            # target base/ft are resampled with the same indices (paired), as are each retention task's
            it = rng.integers(0, len(tb), len(tb))
            rb_s, rf_s = {}, {}
            for t in rb:
                idx = rng.integers(0, len(rb[t]), len(rb[t]))
                rb_s[t], rf_s[t] = rb[t][idx], rf[t][idx]
            try:
                boots.append(_core(tb[it], tf[it], target_ref, rb_s, rf_s, alpha, aggregate, tol)[0])
            except ValueError:
                continue
        if boots:
            ci = (float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5)))

    bfe = None
    if ft_hours is not None and tau_hours is not None:
        bfe = kfb / (1.0 + ft_hours / tau_hours)

    return KFBResult(
        kfb=kfb,
        gain=g,
        retention=r,
        retention_per_task=r_tasks,
        positive_transfer_per_task={t: positive_transfer(rb[t], rf[t], tol) for t in rb},
        mean_bwt_per_task={t: mean_bwt(rb[t], rf[t]) for t in rb},
        bfe=bfe,
        ci95=ci,
    )


def component_retention(
    base_components: Mapping[str, Sequence[float]],
    ft_components: Mapping[str, Sequence[float]],
    tol: float = 0.0,
) -> Dict[str, float]:
    """Retention per CodeBLEU component (n-gram / weighted n-gram / AST / dataflow) for diagnosis."""
    return {
        c: 1.0 - sample_forgetting(base_components[c], ft_components[c], tol)
        for c in COMPONENTS
        if c in base_components and c in ft_components
    }


# ---------------------------------------------------------------------------
# CodeBLEU helpers (requires: pip install "codebleu[all]")
# ---------------------------------------------------------------------------
def sentence_codebleu(
    references: Sequence[str],
    predictions: Sequence[str],
    lang: str,
    weights: Tuple[float, float, float, float] = (0.25, 0.25, 0.25, 0.25),
) -> Dict[str, np.ndarray]:
    """Per-sample CodeBLEU and its four components.

    Same fix as evaluation/calculate_codebleu_per_sample.py: the library combines the dataflow term as
    (dataflow_match_score or 1), which on a single sample turns a real 0 (the reference has data flow but
    none matched) into 1. Here the term is 1 only when the reference has no data flow.
    Run with PYTHONHASHSEED=0 for reproducible dataflow scores.
    """
    from codebleu import calc_codebleu

    from evaluation.calculate_codebleu_per_sample import ref_dataflow_count

    out = {k: [] for k in COMPONENTS}
    for ref, pred in zip(references, predictions):
        res = calc_codebleu([[ref]], [pred], lang=lang, weights=weights)
        df_term = res["dataflow_match_score"] if ref_dataflow_count(ref, lang) > 0 else 1.0
        res["codebleu"] = (weights[0] * res["ngram_match_score"] + weights[1] * res["weighted_ngram_match_score"]
                           + weights[2] * res["syntax_match_score"] + weights[3] * df_term)
        for k in COMPONENTS:
            out[k].append(res[k])
    return {k: np.asarray(v, float) for k, v in out.items()}


def base_consistency(base_outputs: Sequence[str], ft_outputs: Sequence[str], lang: str) -> float:
    """
    Kalajdzievski (2024)-style check: CodeBLEU of the FT model's output against the BASE model's
    output (not the ground truth). Low values = the FT model behaves differently from the base model
    even where ground-truth scores look unchanged.
    """
    return float(np.mean(sentence_codebleu(base_outputs, ft_outputs, lang)["codebleu"]))


# ---------------------------------------------------------------------------
# Demo with synthetic numbers
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    # 1) Why per-sample forgetting: mean is unchanged, but half the knowledge moved.
    base, ft = [0.6, 0.2], [0.3, 0.5]
    print("Cancellation example")
    print(f"  mean BWT           = {mean_bwt(base, ft):+.3f}")
    print(f"  sample forgetting  = {sample_forgetting(base, ft):.3f}\n")

    # 2) Sweep over data sizes
    rng = np.random.default_rng(42)
    n_t, n_r = 200, 150
    tgt_base = np.clip(rng.normal(0.30, 0.10, n_t), 0, 1)
    ret_base = {
        "java_gen": np.clip(rng.normal(0.45, 0.12, n_r), 0, 1),
        "py_summary2code": np.clip(rng.normal(0.40, 0.12, n_r), 0, 1),
    }
    target_ref = 0.60  # e.g. full-data FT model's mean CodeBLEU on the target test set

    print(f"{'n':>7} {'G':>6} {'R':>6} {'KFB':>6} {'BFE':>6}   95% CI")
    for n, gain, forget, hours in [(1_000, 0.08, 0.02, 0.3), (10_000, 0.20, 0.06, 3), (100_000, 0.26, 0.18, 30)]:
        tgt_ft = np.clip(tgt_base + rng.normal(gain, 0.05, n_t), 0, 1)
        ret_ft = {t: np.clip(v + rng.normal(-forget, 0.05, n_r), 0, 1) for t, v in ret_base.items()}
        res = kfb_score(tgt_base, tgt_ft, target_ref, ret_base, ret_ft,
                        ft_hours=hours, tau_hours=10, n_bootstrap=500)
        print(f"{n:>7} {res.gain:6.3f} {res.retention:6.3f} {res.kfb:6.3f} {res.bfe:6.3f}"
              f"   {res.ci95[0]:.3f}-{res.ci95[1]:.3f}")
