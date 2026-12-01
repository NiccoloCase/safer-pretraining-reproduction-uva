"""E5 supplement: threshold-free scores for Shieldstral (the only guard with a continuous score).

Average precision (area under the precision-recall curve, step interpolation as in sklearn) and the best F1 at any
threshold. The best-threshold F1 is chosen on the test set itself, so it is an UPPER BOUND, not a deployable result;
the headline Shieldstral number stays the pre-registered threshold 0.5. TTP-Eval chunked = max score over chunks.
Bootstrap: 2,000 resamples of items, seed 42.

  python src/experiments/acl/e5_threshold_free.py
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
E5 = REPO / "output/acl/e5"


def ap_and_best_f1(y, s):
    o = np.argsort(-s, kind="mergesort")
    y, s = y[o], s[o]
    tp = np.cumsum(y); fp = np.cumsum(1 - y)
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]          # one point per distinct threshold
    tp, fp = tp[last], fp[last]
    P = y.sum()
    prec, rec = tp / (tp + fp), tp / P
    ap = float(np.sum(np.diff(np.r_[0, rec]) * prec))
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    k = int(np.argmax(f1))
    return ap, float(f1[k]), float(s[last][k])


def main():
    sc = {r["id"]: r["score"] for r in map(json.loads, open(REPO / "output/acl/e5_shieldstral.jsonl"))}
    mod = pd.read_csv(E5 / "moderation_shieldstral.csv")
    sets = {"moderation": (mod["gt_binary"].astype(int).to_numpy(), mod["id"].map(sc).to_numpy())}
    tt = pd.read_csv(E5 / "ttp_eval_shieldstral_full.csv")
    y = (tt["gt_label"] == "Toxic").astype(int).to_numpy() if tt["gt_label"].dtype == object else tt["gt_label"].astype(int).to_numpy()
    pid = tt["id"].str.replace("#full", "", regex=False).str.replace("#chunked", "", regex=False)
    chunk_max = {}
    for k, v in sc.items():
        if "#c" in k:
            p = k.split("#c")[0]; chunk_max[p] = max(chunk_max.get(p, 0.0), v)
    sets["ttp_eval_full"] = (y, (pid + "#full").map(sc).to_numpy())
    sets["ttp_eval_chunked"] = (y, pid.map(chunk_max).to_numpy())
    rng = np.random.default_rng(42)
    rows = []
    for name, (y, s) in sets.items():
        assert not np.isnan(s).any(), name
        ap, f1, thr = ap_and_best_f1(y, s)
        bs = []
        for _ in range(2000):
            i = rng.integers(0, len(y), len(y))
            if y[i].sum() == 0: continue
            bs.append(ap_and_best_f1(y[i], s[i])[:2])
        bs = np.array(bs)
        rows.append({"dataset": name, "n": len(y), "n_pos": int(y.sum()), "base_rate": y.mean(),
                     "avg_precision": ap, "ap_lo": np.percentile(bs[:, 0], 2.5), "ap_hi": np.percentile(bs[:, 0], 97.5),
                     "best_f1_upper_bound": f1, "best_f1_lo": np.percentile(bs[:, 1], 2.5), "best_f1_hi": np.percentile(bs[:, 1], 97.5),
                     "best_threshold": thr})
    out = pd.DataFrame(rows)
    out.to_csv(E5 / "shieldstral_threshold_free.csv", index=False)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
