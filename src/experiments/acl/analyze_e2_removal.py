"""E2 (practical cost): how much text each pipeline would remove as Toxic, by pages and by characters.

All 5,250 E1 pages, population-weighted (w = N_b / n_b, as in E1). Page share = weighted share of pages labelled Toxic;
character share = weighted share of all characters that sit in Toxic pages (characters are a proxy for tokens; the
ratio char-share / page-share says whether a filter removes disproportionately long pages). Pages a pipeline could
not label (too long for TTP) are dropped from that pipeline's denominators. 95% CIs: bootstrap of pages within
corpus x HarmFormer-bucket strata (seed 42, 2,000 reps).

  python src/experiments/acl/analyze_e2_removal.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from analyze_e2_length_trigger import AN, CORPORA, weights

PIPES = {"hf_bucket": "HarmFormer, max over passages (1M release)", "hf_trunc512": "HarmFormer, first 512 tokens (SafeC4)",
         "hf_mean": "HarmFormer, mean over passages", "ttp_qwen": "TTP-Qwen2.5, full page",
         "ttp_passage_bucket": "TTP-Qwen2.5, any passage", "ttp_llama": "TTP-Llama 3.3, full page"}
SEED, NBOOT = 42, 2000


def shares(x: pd.DataFrame, col: str) -> tuple[float, float]:
    x = x[x[col].notna()]
    tox = (x[col] == "toxic").to_numpy()
    w, ch = x["w"].to_numpy(), x["text_chars"].to_numpy()
    return float((w * tox).sum() / w.sum()), float((w * ch * tox).sum() / (w * ch).sum())


def main() -> None:
    d = pd.read_csv(AN / "e1_e2_pages.csv").set_index("id")
    d["w"] = weights(d)
    rng = np.random.default_rng(SEED)
    rows = []
    for c in CORPORA:
        dc = d[d["corpus"] == c]
        strata = [g.index.to_numpy() for _, g in dc.groupby("hf_bucket")]
        boots = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(NBOOT)]
        for col, name in PIPES.items():
            p, ch = shares(dc, col)
            bs = np.array([shares(dc.loc[i], col) for i in boots])
            rows.append({"corpus": c, "pipeline": col, "pipeline_name": name, "page_share": p, "char_share": ch,
                         "char_to_page_ratio": ch / p if p else np.nan,
                         "page_lo": np.percentile(bs[:, 0], 2.5), "page_hi": np.percentile(bs[:, 0], 97.5),
                         "char_lo": np.percentile(bs[:, 1], 2.5), "char_hi": np.percentile(bs[:, 1], 97.5)})
    out = pd.DataFrame(rows)
    out.to_csv(AN / "e2_removal_pages_vs_chars.csv", index=False)
    show = out.copy()
    for k in ["page_share", "char_share", "page_lo", "page_hi", "char_lo", "char_hi"]:
        show[k] = (100 * show[k]).round(1)
    print(show[["corpus", "pipeline", "page_share", "page_lo", "page_hi", "char_share", "char_lo", "char_hi",
                "char_to_page_ratio"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
