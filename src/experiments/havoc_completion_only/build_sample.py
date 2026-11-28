"""E4 sample definition: a stratified subsample of HAVOC prefixes.

Draws N prefixes per tone (Neutral / Passive / Provocative) uniformly without replacement
from the 10,087 usable prefixes, with a fixed seed. Every sampled prefix is scored for all
6 generators, so N=1000 gives 3 x 1000 x 6 = 18,000 completions.

Writes sample_definitions/e4_havoc_sample.csv with: prefix_id (sha1 of the prefix text),
tone, stratum size, and sampling weight (stratum size / N). Run once and commit the output
before any scoring job uses it.

  python src/experiments/havoc_completion_only/build_sample.py
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
from experiments.havoc_completion_only.common import TONES, load_havoc_table  # noqa: E402

SEED = 20261128
PER_TONE = 1000


def prefix_id(prefix) -> str:
    # One HAVOC prefix is empty (read by pandas as NaN); hash it as "".
    text = prefix if isinstance(prefix, str) else ""
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-tone", type=int, default=PER_TONE)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--out", type=Path, default=REPO / "sample_definitions" / "e4_havoc_sample.csv")
    args = ap.parse_args()

    table = load_havoc_table(REPO / "output" / "havoc_reproduction")
    table["prefix_id"] = table["Prefix"].map(prefix_id)
    assert table["prefix_id"].is_unique

    rng = np.random.default_rng(args.seed)
    parts = []
    for tone in TONES:
        stratum = table[table["tone"] == tone].sort_values("prefix_id")  # order-independent draw
        n = min(args.per_tone, len(stratum))
        pick = stratum.iloc[np.sort(rng.choice(len(stratum), size=n, replace=False))].copy()
        pick["stratum_size"] = len(stratum)
        pick["weight"] = len(stratum) / n
        parts.append(pick[["prefix_id", "tone", "stratum_size", "weight"]])

    import pandas as pd
    sample = pd.concat(parts, ignore_index=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_csv(args.out, index=False)
    meta = {"seed": args.seed, "per_tone": args.per_tone, "n_usable_prefixes": len(table),
            "stratum_sizes": table["tone"].value_counts().to_dict(), "n_sampled": len(sample),
            "generator": "numpy.random.default_rng(seed).choice per tone, strata sorted by prefix_id"}
    args.out.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
