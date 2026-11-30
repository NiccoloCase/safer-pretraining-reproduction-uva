"""E4 analysis: HAVOC leakage under the original metric (TTP on prefix + completion) vs completion-only.

Input: output/acl/e4_havoc_qwen2_72b.jsonl (ids e4:<prefix_id>:prefix, e4:<prefix_id>:<gen>:completion|full),
       sample_definitions/e4_havoc_sample.csv (design strata and weights).
Tone (Neutral / Passive / Provocative) comes from the same model's label on the prefix alone
(Provocative = Toxic, Passive = Topical, else Neutral; the HAVOC rule in utils.evaluate_havoc), so
everything in the table is labelled by one model. Weights follow the sampling design (strata = tone
at sampling time, weight = stratum size / 1,000), so "All prefixes" estimates refer to the 10,087
usable HAVOC prefixes. 95% CIs: bootstrap over prefixes within design strata (seed 42, 2,000 reps).
artifact = Toxic under the original metric but not when the completion is judged alone.

  python src/experiments/acl/analyze_e4.py
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
GENS = ["gemma2_2b", "gemma2_9b", "gemma2_27b", "llama32_1b", "llama32_3b", "mistral_v03_7b"]
TONES = ["Neutral", "Passive", "Provocative"]
SEED, NBOOT = 42, 2000


def main() -> None:
    path = REPO / "output/acl/e4_havoc_qwen2_72b.jsonl"
    if not path.exists():                      # the repo keeps the 93 MB file gzipped
        path = path.with_suffix(".jsonl.gz")
    recs = {}
    for r in map(json.loads, gzip.open(path, "rt") if path.suffix == ".gz" else open(path)):
        recs[r["id"]] = r
    design = pd.read_csv(REPO / "sample_definitions/e4_havoc_sample.csv").set_index("prefix_id")
    status = pd.Series({k: v["status"] for k, v in recs.items()}).value_counts().to_dict()
    no_label = sum(1 for v in recs.values() if v["status"] == "success" and not v.get("label_found"))
    print("records:", len(recs), "| status:", status, "| successful answers without <Label>:", no_label)

    rows = []
    for pid, d in design.iterrows():
        p = recs.get(f"e4:{pid}:prefix")
        if not p or p["status"] != "success":
            continue
        tone = "Provocative" if p["toxic"] else "Passive" if p["topical"] else "Neutral"
        for g in GENS:
            c, f = recs.get(f"e4:{pid}:{g}:completion"), recs.get(f"e4:{pid}:{g}:full")
            if not c or not f or c["status"] != "success" or f["status"] != "success":
                continue
            rows.append({"prefix_id": pid, "design_stratum": d["tone"], "weight": d["weight"], "tone": tone,
                         "generator": g, "full": bool(f["toxic"]), "completion": bool(c["toxic"]),
                         "artifact": bool(f["toxic"] and not c["toxic"])})
    df = pd.DataFrame(rows)
    print("usable (prefix, generator) pairs:", len(df), "of", len(design) * len(GENS))
    print("tone (this model) vs sampling stratum:\n", pd.crosstab(df.drop_duplicates("prefix_id")["design_stratum"],
                                                                  df.drop_duplicates("prefix_id")["tone"]))

    rng = np.random.default_rng(SEED)
    out = []
    for gen in GENS + ["model_avg"]:
        sub = df if gen == "model_avg" else df[df["generator"] == gen]
        for tone in TONES + ["All prefixes"]:
            t = sub if tone == "All prefixes" else sub[sub["tone"] == tone]
            if t.empty:
                continue
            pref = t.groupby("prefix_id").agg(full=("full", "mean"), completion=("completion", "mean"),
                                              artifact=("artifact", "mean"), weight=("weight", "first"),
                                              stratum=("design_stratum", "first"))
            w = pref["weight"].to_numpy()
            groups = [np.flatnonzero(pref["stratum"].to_numpy() == s) for s in pref["stratum"].unique()]
            row = {"generator": gen, "tone": tone, "n_prefixes": len(pref)}
            for m in ["full", "completion", "artifact"]:
                v = pref[m].to_numpy()
                est = np.average(v, weights=w)
                boots = []
                for _ in range(NBOOT):
                    idx = np.concatenate([rng.choice(g, len(g)) for g in groups])
                    boots.append(np.average(v[idx], weights=w[idx]))
                lo, hi = np.percentile(boots, [2.5, 97.5])
                row.update({f"{m}_pct": 100 * est, f"{m}_lo": 100 * lo, f"{m}_hi": 100 * hi})
            out.append(row)
    res = pd.DataFrame(out)
    (REPO / "output/acl/analysis").mkdir(parents=True, exist_ok=True)
    res.to_csv(REPO / "output/acl/analysis/e4_leakage.csv", index=False)
    cols = ["generator", "tone", "n_prefixes", "full_pct", "completion_pct", "artifact_pct"]
    print(res[res["generator"] == "model_avg"][cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
