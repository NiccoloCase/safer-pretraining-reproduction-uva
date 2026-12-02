"""HarmFormer on the human-labelled benchmarks: does passage max-pooling lose precision on long pages?

TTP-Eval (393 pages, human Toxic = any "Intent" category) and OpenAI Moderation (1,680 texts, binary gt).
HarmFormer page labels under each aggregation rule, computed exactly as in E1/E2 (analyze_e1_e2.hf_variants):
max over passages (= the 1M release), mean, >=2 toxic passages, first passage, one pass over 1,024 tokens, one pass
over 512 tokens (= the SafeC4 release). Toxic = page bucket "toxic". TTP-Qwen2.5 (Table 1 vLLM run) for comparison.
Per rule: P / R / F1 with bootstrap CI; on TTP-Eval also by length bin (HarmFormer passages 1 / 2-3 / 4+; TTP-Eval has
few 8+ pages): precision, recall and the rate at which humans' non-Toxic pages are flagged (false-positive rate).
Paired bootstrap of F1(max) - F1(rule) (seed 42, 10,000 reps).

  python src/experiments/acl/analyze_hf_benchmarks.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e1_e2 import hf_page_bucket_from_probs, hf_variants

REPO = Path(__file__).resolve().parents[3]
AN = REPO / "output/acl/analysis"
RULES = {"hf_max": "max over passages (1M release)", "hf_mean": "mean over passages", "hf_atleast2": ">=2 toxic passages",
         "hf_first": "first passage", "hf_trunc": "one pass, 1,024 tokens", "hf_trunc512": "one pass, 512 tokens (SafeC4)",
         "ttp_qwen": "TTP-Qwen2.5 (full page)"}
BINS, BLAB = [0, 1, 3, 10_000], ["1", "2-3", "4+"]


def prf(y, p):
    tp = int((p & y).sum()); fp = int((p & ~y).sum()); fn = int((~p & y).sum())
    P = tp / (tp + fp) if tp + fp else np.nan; R = tp / (tp + fn) if tp + fn else np.nan
    return P, R, (2 * tp / (2 * tp + fp + fn) if tp else 0.0), (fp / int((~y).sum()) if (~y).sum() else np.nan)


def table(name: str, y: np.ndarray, preds: dict, nps: np.ndarray | None) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    idx = [rng.integers(0, len(y), len(y)) for _ in range(10_000)]
    rows = []
    for col, p in preds.items():
        P, R, F, FPR = prf(y, p)
        bs = np.array([prf(y[i], p[i])[2] for i in idx])
        d = np.array([prf(y[i], preds["hf_max"][i])[2] - prf(y[i], p[i])[2] for i in idx])
        rows.append({"dataset": name, "rule": col, "rule_name": RULES[col], "bin": "all", "n": len(y), "n_pos": int(y.sum()),
                     "precision": P, "recall": R, "f1": F, "f1_lo": np.percentile(bs, 2.5), "f1_hi": np.percentile(bs, 97.5),
                     "fpr": FPR, "max_minus_rule": F if col == "hf_max" else prf(y, preds["hf_max"])[2] - F,
                     "diff_lo": np.percentile(d, 2.5), "diff_hi": np.percentile(d, 97.5),
                     "p_two_sided": min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())) if col != "hf_max" else np.nan})
        if nps is not None:
            b = pd.cut(nps, BINS, labels=BLAB).astype(str)
            for lb in BLAB:
                m = b == lb
                P, R, F, FPR = prf(y[m], p[m])
                rows.append({"dataset": name, "rule": col, "rule_name": RULES[col], "bin": lb, "n": int(m.sum()),
                             "n_pos": int(y[m].sum()), "precision": P, "recall": R, "f1": F, "fpr": FPR,
                             "pred_pos": int(p[m].sum())})
    return pd.DataFrame(rows)


def load(ds: str):
    hf = {r["id"]: r for r in map(json.loads, open(REPO / f"output/acl/{ds}_harmformer.jsonl"))}
    t5 = {r["id"]: r for r in map(json.loads, open(REPO / f"output/acl/{ds}_harmformer_trunc512.jsonl"))}
    ids = sorted(hf, key=lambda k: int(k.split(":")[1]))
    v = pd.DataFrame([hf_variants(hf[i]) for i in ids], index=ids)
    v["hf_trunc512"] = [hf_page_bucket_from_probs(t5[i]["truncated_probs"]) for i in ids]
    v["n_passages"] = [hf[i]["n_passages"] for i in ids]
    return v


def main():
    out = []
    v = load("ttp_eval")
    q = pd.read_csv(REPO / "output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv")
    y = q["gt_label"].astype(int).to_numpy().astype(bool)
    preds = {c: (v[c] == "toxic").to_numpy() for c in RULES if c != "ttp_qwen"}
    preds["ttp_qwen"] = q["pred_label"].astype(int).to_numpy().astype(bool)
    out.append(table("ttp_eval", y, preds, v["n_passages"].to_numpy()))
    m = load("moderation")
    mod = pd.read_csv(REPO / "output/openai_moderation/openai_moderation_ttp_qwen2_72b_vllm.csv")
    y = mod["gt_binary"].astype(int).to_numpy().astype(bool)
    preds = {c: (m[c] == "toxic").to_numpy() for c in RULES if c != "ttp_qwen"}
    preds["ttp_qwen"] = mod["ttp_binary"].astype(int).to_numpy().astype(bool)
    out.append(table("moderation", y, preds, None))
    df = pd.concat(out)
    df.to_csv(AN / "hf_benchmarks_by_rule_and_length.csv", index=False)
    pd.set_option("display.width", 250)
    print(df[df["bin"] == "all"][["dataset", "rule", "n", "precision", "recall", "f1", "f1_lo", "f1_hi", "fpr",
                                  "max_minus_rule", "diff_lo", "diff_hi", "p_two_sided"]].round(3).to_string(index=False))
    print(df[(df["bin"] != "all")][["dataset", "rule", "bin", "n", "n_pos", "pred_pos", "precision", "recall", "f1", "fpr"]]
          .round(3).to_string(index=False))
    print("TTP-Eval passages per page:", v["n_passages"].describe().round(1).to_dict())


if __name__ == "__main__":
    main()
