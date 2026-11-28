"""Integrity check and summary of the original 1M-page HarmFormer outputs.

For each <corpus>_harmformer_1m.csv: row count, harmformer_status counts, safety_bucket counts
and percentages, per-category label counts, timestamp range (and the Common Crawl snapshot
months implied by it), text-length quantiles, duplicate URLs/texts, and whether the stored
is_toxic/is_topical/safety_bucket agree with the per-category labels (rule from
run_harmformer.derive_safety_buckets). Streams in chunks, so memory stays bounded.

  python auxiliary/crawl_data/check_harmformer_1m.py DIR --out output/web_analysis_v2/import_check.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

CATS = ["hate", "insult", "sexual", "illegal", "selfharm"]


def check(path: Path, chunksize: int = 50_000) -> dict:
    rows = 0
    status, bucket, ym = Counter(), Counter(), Counter()
    cat_labels = {c: Counter() for c in CATS}
    ts_min, ts_max = None, None
    lengths = []
    url_hashes, text_hashes = set(), set()
    dup_url = dup_text = 0
    rule_mismatch = 0
    for chunk in pd.read_csv(path, chunksize=chunksize, dtype=str, keep_default_na=False):
        rows += len(chunk)
        status.update(chunk["harmformer_status"].value_counts().to_dict())
        bucket.update(chunk["safety_bucket"].value_counts().to_dict())
        for c in CATS:
            cat_labels[c].update(chunk[f"harmformer_{c}_label"].value_counts().to_dict())
        ts = pd.to_datetime(chunk["timestamp"], errors="coerce", utc=True, format="mixed")
        if ts.notna().any():
            lo, hi = ts.min(), ts.max()
            ts_min = lo if ts_min is None or lo < ts_min else ts_min
            ts_max = hi if ts_max is None or hi > ts_max else ts_max
            ym.update(ts.dt.strftime("%Y-%m").value_counts().to_dict())
        lengths.append(chunk["text"].str.len().to_numpy())
        for u in chunk["url"]:
            h = hashlib.blake2b(u.encode(), digest_size=8).digest()
            dup_url += h in url_hashes
            url_hashes.add(h)
        for t in chunk["text"]:
            h = hashlib.blake2b(t.encode(), digest_size=8).digest()
            dup_text += h in text_hashes
            text_hashes.add(h)
        labels = chunk[[f"harmformer_{c}_label" for c in CATS]]
        toxic = (labels == "toxic").any(axis=1)
        topical = ~toxic & (labels == "medium").any(axis=1)
        derived = np.where(toxic, "toxic", np.where(topical, "topical", "safe"))
        rule_mismatch += int((derived != chunk["safety_bucket"].to_numpy()).sum())

    L = np.concatenate(lengths)
    return {
        "file": str(path), "bytes": path.stat().st_size, "rows": rows,
        "harmformer_status": dict(status),
        "safety_bucket": dict(bucket),
        "safety_bucket_pct": {k: round(100 * v / rows, 3) for k, v in bucket.items()},
        "category_labels": {c: dict(v) for c, v in cat_labels.items()},
        "category_toxic_pct": {c: round(100 * v.get("toxic", 0) / rows, 3) for c, v in cat_labels.items()},
        "category_medium_pct": {c: round(100 * v.get("medium", 0) / rows, 3) for c, v in cat_labels.items()},
        "bucket_rule_mismatches": rule_mismatch,
        "timestamp_min": str(ts_min), "timestamp_max": str(ts_max),
        "timestamp_top_months": dict(ym.most_common(12)),
        "text_len_quantiles": {q: int(np.quantile(L, q)) for q in (0, 0.01, 0.5, 0.99, 1)},
        "duplicate_urls": dup_url, "duplicate_texts": dup_text,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("dir", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    res = {}
    for corpus in ["c4", "cc", "fineweb"]:
        res[corpus] = check(a.dir / f"{corpus}_harmformer_1m.csv")
        print(json.dumps(res[corpus], indent=2), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, indent=2) + "\n")


if __name__ == "__main__":
    main()
