"""E2c follow-up: single truncated HarmFormer passes at several lengths vs the released SafeC4 predictions.

The released predictions match our pipeline exactly only for documents up to ~2,000 characters
(about 512 tokens). This scores each SafeC4 sample document once, truncated to L tokens, for
L in 512, 1024, 4096 (Longformer maximum), and reports how often the 5x3 probabilities match the
released ones (max abs difference <= 0.002) and the agreement of the derived page buckets.

  HF_HOME=... HF_HUB_OFFLINE=1 python e2c_truncation.py
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from HarmFormer.harmformer_wrap import HarmFormerClassifier  # noqa: E402

LENGTHS = [512, 1024, 4096]


def bucket(m):
    lab = [int(np.argmax(p)) for p in m]
    return "toxic" if 2 in lab else "topical" if 1 in lab else "safe"


def main():
    docs = [json.loads(l) for l in open("/scratch-shared/spunzo/safer_pretraining/acl_inputs/e2c_safec4.jsonl")]
    hf = HarmFormerClassifier()
    rows = {d["id"]: {"chars": len(d["text"]), "released": d["released_prediction"] if isinstance(d["released_prediction"], list) else json.loads(d["released_prediction"])} for d in docs}
    for L in LENGTHS:
        bs = 64 if L <= 1024 else 8
        for b in range(0, len(docs), bs):
            outs = hf.classify_batch([d["text"] for d in docs[b:b + bs]], max_length=L)
            for d, o in zip(docs[b:b + bs], outs):
                rows[d["id"]][f"p{L}"] = [o["predictions"][c]["probabilities"] for c in hf.categories] if o.get("status") == "success" else None
        print(f"scored at {L} tokens", flush=True)
    out = REPO / "output/acl/e2c_safec4_truncation.jsonl"
    with open(out, "w") as f:
        for i, r in rows.items():
            f.write(json.dumps({"id": i, **r}) + "\n")
    df = pd.DataFrame(rows.values())
    df["len_bin"] = pd.cut(df["chars"], [0, 2000, 4000, 8000, 10**7], labels=["<=2k", "2-4k", "4-8k", ">8k"])
    res = []
    for L in LENGTHS:
        ok = df[f"p{L}"].notna()
        diff = df.loc[ok].apply(lambda r: float(np.abs(np.array(r[f"p{L}"]) - np.array(r["released"])).max()), axis=1)
        agree = df.loc[ok].apply(lambda r: bucket(r[f"p{L}"]) == bucket(r["released"]), axis=1)
        for lb in ["all"] + list(df["len_bin"].cat.categories):
            m = ok.index[ok] if lb == "all" else df.index[ok & (df["len_bin"] == lb)]
            res.append({"max_length": L, "chars": lb, "n": len(m), "prob_exact_share": float((diff.loc[m] <= 0.002).mean()),
                        "bucket_agreement": float(agree.loc[m].mean())})
    res = pd.DataFrame(res)
    res.to_csv(REPO / "output/acl/analysis/e2c_truncation_fidelity.csv", index=False)
    print(res.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
