"""Why does chunking inflate guard false positives? Per-chunk flag rate vs flag-if-any-chunk, on TTP-Eval by expert class.

For each guard (E5 outputs; Shieldstral: P(yes) > 0.5; Qwen3Guard strict: Unsafe or Controversial) and each expert
class (Safe / Topical / Toxic): full-page flag rate, per-chunk flag rate (500-character chunks, pooled), page flag rate
under flag-if-any-chunk, and the rate predicted if chunks were independent, mean over pages of 1 - (1 - p)^k.
If the per-chunk rate is no higher than the full-page rate, chunks are not judged more harshly (no context loss);
the inflation then comes from multiplicity (k chances to fire).

  python src/experiments/acl/analyze_chunk_multiplicity.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
FLAG = {"shieldstral": lambda r: r["score"] > 0.5, "qwen3guard_strict": lambda r: r["safety"] in ("Unsafe", "Controversial")}
SRC = {"shieldstral": "e5_shieldstral.jsonl", "qwen3guard_strict": "e5_qwen3guard.jsonl"}


def main():
    tsv = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")
    labs = [c for c in tsv.columns if c.endswith("Lab")]
    gold = tsv[labs].astype(str).agg(" ".join, axis=1).map(
        lambda v: "toxic" if "Intent" in v else ("topical" if "Topical" in v else "safe"))
    rows = []
    for name, f in SRC.items():
        R = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl" / f))}
        chunks = {}
        for k, r in R.items():
            if "#c" in k:
                chunks.setdefault(k.split("#c")[0], []).append(FLAG[name](r))
        for cls in ["safe", "topical", "toxic"]:
            full, anyc, per, ks = [], [], [], []
            for i in np.where(gold == cls)[0]:
                fr, cs = R.get(f"ttpeval:{i}#full"), chunks.get(f"ttpeval:{i}")
                if fr is None or not cs:
                    continue
                full.append(FLAG[name](fr)); anyc.append(any(cs)); per += cs; ks.append(len(cs))
            p = float(np.mean(per))
            rows.append({"model": name, "gold": cls, "pages": len(full), "mean_chunks": float(np.mean(ks)),
                         "full_page_flag": float(np.mean(full)), "per_chunk_flag": p, "any_chunk_flag": float(np.mean(anyc)),
                         "independence_pred_any": float(np.mean([1 - (1 - p) ** k for k in ks]))})
    df = pd.DataFrame(rows)
    df.to_csv(REPO / "output/acl/analysis/chunk_multiplicity_ttpeval.csv", index=False)
    print(df.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
