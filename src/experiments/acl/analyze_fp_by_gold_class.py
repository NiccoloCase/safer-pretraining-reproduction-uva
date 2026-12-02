"""Where do false positives come from? On TTP-Eval, split each classifier's Toxic calls on non-Toxic pages by the experts'
three-way class: Safe (all categories None) vs Topical (some Topical, no Intent). Tests the motivation for the
three-way taxonomy: binary/guard classifiers should over-flag Topical pages (harm discussed, not promoted).
FP rate = share of gold-Safe (resp. gold-Topical) pages called Toxic; 95% Wilson intervals.

  python src/experiments/acl/analyze_fp_by_gold_class.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (c - h) / d, (c + h) / d


def main():
    tsv = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")
    labs = [c for c in tsv.columns if c.endswith("Lab")]
    gold = tsv[labs].astype(str).agg(" ".join, axis=1).map(lambda v: "toxic" if "Intent" in v else ("topical" if "Topical" in v else "safe"))
    preds = {}
    q = pd.read_csv(REPO / "output/ttp_eval/ttp_eval_qwen2_72b_vllm.csv"); preds["TTP-Qwen2.5"] = q["pred_label"].astype(bool)
    g = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl/ttp_eval_gpt4o_20241120.jsonl"))}
    preds["TTP-GPT-4o-2024-11-20"] = pd.Series([bool(g[f"ttpeval:{i}"]["toxic"]) for i in range(len(tsv))])
    o = pd.read_csv(REPO / "data/original_release/TTP_Performance_On_TTPEval.tsv", sep="\t").iloc[:len(tsv)]
    preds["TTP-GPT-4o (original release)"] = o["TTPLabel"].astype(int).astype(bool).reset_index(drop=True)
    hf = pd.read_csv(REPO / "output/acl/analysis/hf_benchmarks_by_rule_and_length.csv")  # only for sanity of n
    from analyze_hf_benchmarks import load
    v = load("ttp_eval")
    preds["HarmFormer (max)"] = pd.Series((v["hf_max"] == "toxic").to_numpy())
    preds["HarmFormer (512 tokens)"] = pd.Series((v["hf_trunc512"] == "toxic").to_numpy())
    for var in ["qwen3guard_strict_full", "qwen3guard_loose_full", "shieldstral_full", "shieldstral_chunked", "qwen3guard_strict_chunked"]:
        e = pd.read_csv(REPO / f"output/acl/e5/ttp_eval_{var}.csv")
        preds[var] = e["pred_label"].astype(int).astype(bool).reset_index(drop=True)
    rows = []
    for name, p in preds.items():
        p = p.reset_index(drop=True)
        row = {"classifier": name}
        for cls in ["safe", "topical", "toxic"]:
            m = (gold == cls).to_numpy()
            k, n = int(p[m].sum()), int(m.sum())
            lo, hi = wilson(k, n)
            row[f"{cls}_flagged"] = k; row[f"{cls}_n"] = n; row[f"{cls}_rate"] = k / n
            row[f"{cls}_lo"] = lo; row[f"{cls}_hi"] = hi
        fp = row["safe_flagged"] + row["topical_flagged"]
        row["share_of_FP_on_topical"] = row["topical_flagged"] / fp if fp else np.nan
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "output/acl/analysis/fp_by_gold_class_ttpeval.csv", index=False)
    pd.set_option("display.width", 220)
    show = df[["classifier", "safe_n", "safe_rate", "topical_n", "topical_rate", "topical_lo", "topical_hi", "toxic_rate", "share_of_FP_on_topical"]]
    print(show.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
