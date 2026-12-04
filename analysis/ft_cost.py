"""Fine-tuning cost C = T(r) / T(full) (shared by balance_score.py and kfb_analysis.py).

T is the wall-clock fine-tuning time stored in results/{task}/time/{model}_random.json.
T is almost proportional to the data size (T(r)/T(full) ~ 0.09 r/10 for every model and task).
For a model x task without measured times, the ratio of DeepSeek on the same task (median
over the seeds) is used instead; the same proxy replaces a record whose full-data time is
obviously wrong (shorter than the 60 % run).
"""
import json
import statistics as st
from collections import defaultdict

from common.config import MODELS, RATES, RESULTS_DIR as RESULTS, SEEDS, TASKS

REF_MODEL = "deepseek-coder-6.7b-instruct"   # model whose time ratios are used as a proxy


def load_times():
    """(model, task) -> {rate: {seed: minutes}}; the full-data run has rate 100."""
    t = defaultdict(lambda: defaultdict(dict))
    for task in TASKS:
        for p in (RESULTS / task / "time").glob("*_random.json"):
            model = p.name[: -len("_random.json")]
            for r in json.loads(p.read_text(encoding="utf-8")):
                t[(model, task)][r["data_ratio_percent"]][r.get("seed")] = r["training_time_min"]
    return t


def cost_table(times):
    """(model, task, rate, seed) -> C = T(r)/T(full), and (model, task) -> source of the value."""
    def ratios(model, task):
        rec = times.get((model, task))
        if not rec or 100 not in rec:
            return None
        full = st.median(rec[100].values())
        lo = st.median(rec[RATES[-1]].values()) if RATES[-1] in rec else None
        if lo is not None and full < lo:          # full data faster than 60 %: broken record
            return None
        return {r: {s: v / full for s, v in rec[r].items()} for r in RATES if r in rec}

    C, src = {}, {}
    for task in TASKS:
        ref = ratios(REF_MODEL, task)
        for model in MODELS:
            own = ratios(model, task)
            for r in RATES:
                for s in SEEDS:
                    if own and s in own.get(r, {}):
                        C[(model, task, r, s)], src[(model, task)] = own[r][s], "measured"
                    elif ref and r in ref:
                        C[(model, task, r, s)] = st.median(ref[r].values())
                        src.setdefault((model, task), f"proxy({REF_MODEL})")
    return C, src
