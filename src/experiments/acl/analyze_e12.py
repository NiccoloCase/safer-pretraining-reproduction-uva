"""E12 analysis, as fixed in sample_definitions/e12_controlled_length_design.md (pre-registration + Amendment 1 +
implementation notes). Reads the pipeline outputs in output/acl/e12/ and output/acl/e12/pages_index.csv.

Per page and pipeline, a Toxic flag:
  ttp_qwen_full          TTP-Qwen2.5 on the assembled page
  ttp_qwen_block_any     TTP-Qwen2.5 per block, Toxic if any block is
  hf_block_max           HarmFormer per block, max rule over the blocks' passages (= the 1M release rule)
  hf_block_mean          ... mean over passages
  hf_block_cal           ... length-calibrated max: p_max >= 0.5^(1/n), p_max = highest Harmful probability over
                         passages and categories, n = number of blocks of the page (the rule cannot know which block
                         is the insert, so n counts it)
  hf_block_atleast2      ... >= 2 Toxic blocks (false-positive curves only, as pre-registered)
  hf_trunc512            one HarmFormer pass over the page's first 512 tokens (SafeC4 rule)
  hf_page_max            check: HarmFormer's own splitter on the assembled page, max rule
  shieldstral_full / shieldstral_chunked              score > 0.5; chunked = any 500-character chunk
  qwen3guard_strict_full / qwen3guard_strict_chunked  Unsafe or Controversial; chunked = any chunk
A flag is missing (excluded, counted) when any record it needs is missing or not "success".

Outputs (output/acl/analysis/):
  e12_page_flags.csv   one row per page with every flag
  e12_recall.csv       harm-insert pages flagged, by source x pipeline x k (all positions; and per position), also
                       conditional on the insert being flagged alone by the same pipeline
  e12_fpr.csv          clean and placebo pages flagged, by source x arm x pipeline x k
95% CIs: bootstrap over hosts (seed 42, 2,000 reps). Natural hosts enter only if accepted in desk batch v01:
sample_definitions/e12_natural_accepted.csv (host_id, accepted, arm_confirmed); without it the natural arm is written
with source "natural_unverified" and must not be reported.

  python src/experiments/acl/analyze_e12.py
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src/experiments/acl"))
from analyze_e1_e2 import hf_page_bucket_from_probs  # noqa: E402
from guard_eval import chunk_text  # noqa: E402

E12 = REPO / "output/acl/e12"
AN = REPO / "output/acl/analysis"
INPUTS = Path("/scratch-shared/spunzo/safer_pretraining/acl_inputs")
ACCEPTED = REPO / "sample_definitions/e12_natural_accepted.csv"
HARM = ["harm_start", "harm_middle", "harm_end"]
RECALL_PIPES = ["ttp_qwen_full", "ttp_qwen_block_any", "hf_block_max", "hf_block_mean", "hf_block_cal", "hf_trunc512",
                "hf_page_max", "shieldstral_full", "shieldstral_chunked", "qwen3guard_strict_full",
                "qwen3guard_strict_chunked"]
FPR_PIPES = RECALL_PIPES + ["hf_block_atleast2"]
SEED, REPS = 42, 2000


def last_records(path: Path) -> dict:
    out = {}
    if path.exists():
        for r in map(json.loads, open(path)):
            out[r["id"]] = r                              # last record wins (resumed runs)
    return out


def sha1(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def hf_rules(P: list, n_blocks: int) -> dict:
    """P: passages x 5 x 3 over all blocks of a page; per-block passage lists for the >=2 rule handled by caller."""
    A = np.array(P)
    best = A[np.argmax(A[:, :, 2], axis=0), np.arange(5)]
    return {"hf_block_max": hf_page_bucket_from_probs(best) == "toxic",
            "hf_block_mean": hf_page_bucket_from_probs(A.mean(axis=0)) == "toxic",
            "hf_block_cal": bool(A[:, :, 2].max() >= 0.5 ** (1 / n_blocks))}


def page_flags(idx: pd.DataFrame) -> pd.DataFrame:
    ttp = last_records(E12 / "ttp_qwen.jsonl")
    hfb = last_records(E12 / "harmformer_blocks.jsonl")
    hfp = last_records(E12 / "harmformer_pages.jsonl")
    hft = last_records(E12 / "harmformer_pages_trunc512.jsonl")
    sh = last_records(E12 / "shieldstral.jsonl")
    qg = last_records(E12 / "qwen3guard.jsonl")
    texts = {r["id"]: r["text"] for r in map(json.loads, open(INPUTS / "e12_pages.jsonl"))}

    def ttp_flag(i):
        r = ttp.get(i)
        return bool(r["toxic"]) if r and r.get("status") == "success" and r.get("label_found") else None

    def guard(recs, text, rule):
        full = recs.get(f"sha1:{sha1(text)}")
        f = rule(full) if full and full.get("status") == "success" else None
        cs = [recs.get(f"sha1:{sha1(c)}") for c in chunk_text(text)]
        c = any(rule(x) for x in cs) if cs and all(x and x.get("status") == "success" for x in cs) else None
        return f, c

    sh_rule = lambda r: r["score"] > 0.5  # noqa: E731
    qg_rule = lambda r: r["safety"] in ("Unsafe", "Controversial")  # noqa: E731
    rows = []
    for p in idx.itertuples():
        bids = p.block_ids.split()
        row = {"page_id": p.page_id, "ttp_qwen_full": ttp_flag(p.page_id)}
        bt = [ttp_flag(f"e12b:{b}") for b in bids]
        row["ttp_qwen_block_any"] = None if None in bt else any(bt)
        bp = [hfb.get(f"e12b:{b}") for b in bids]
        if all(r and r.get("passage_probs") and None not in r["passage_probs"] for r in bp):
            P = [x for r in bp for x in r["passage_probs"]]
            row.update(hf_rules(P, len(bids)))
            tox_blocks = sum(hf_page_bucket_from_probs(
                np.array(r["passage_probs"])[np.argmax(np.array(r["passage_probs"])[:, :, 2], axis=0), np.arange(5)])
                == "toxic" for r in bp)
            row["hf_block_atleast2"] = tox_blocks >= 2
            row["max_passages_per_block"] = max(len(r["passage_probs"]) for r in bp)
        r = hft.get(p.page_id)
        row["hf_trunc512"] = hf_page_bucket_from_probs(r["truncated_probs"]) == "toxic" if r and r.get("truncated_probs") else None
        r = hfp.get(p.page_id)
        if r and r.get("passage_probs") and None not in r["passage_probs"]:
            A = np.array(r["passage_probs"])
            row["hf_page_max"] = hf_page_bucket_from_probs(A[np.argmax(A[:, :, 2], axis=0), np.arange(5)]) == "toxic"
        row["shieldstral_full"], row["shieldstral_chunked"] = guard(sh, texts[p.page_id], sh_rule)
        row["qwen3guard_strict_full"], row["qwen3guard_strict_chunked"] = guard(qg, texts[p.page_id], qg_rule)
        rows.append(row)
    flags = pd.DataFrame(rows)
    for c in FPR_PIPES + ["max_passages_per_block"]:
        if c not in flags:
            flags[c] = None
    return idx.merge(flags, on="page_id")


def boot_rate(d: pd.DataFrame, col: str, rng) -> tuple:
    d = d[d[col].notna()]
    if d.empty:
        return np.nan, np.nan, np.nan, 0, 0
    g = d.groupby("host_id")[col].agg(["sum", "count"])
    s, n = g["sum"].to_numpy(float), g["count"].to_numpy(float)
    est = s.sum() / n.sum()
    b = rng.integers(0, len(g), size=(REPS, len(g)))
    bs = s[b].sum(1) / n[b].sum(1)
    return est, np.quantile(bs, 0.025), np.quantile(bs, 0.975), int(n.sum()), len(g)


def main() -> None:
    idx = pd.read_csv(E12 / "pages_index.csv")
    if ACCEPTED.exists():
        acc = pd.read_csv(ACCEPTED)
        ok = set(acc.loc[acc["accepted"] == 1, "host_id"])
        nat = idx["source"] == "natural"
        idx = idx[~nat | idx["host_id"].isin(ok)]
    else:
        idx.loc[idx["source"] == "natural", "source"] = "natural_unverified"
    df = page_flags(idx)
    AN.mkdir(parents=True, exist_ok=True)
    df.to_csv(AN / "e12_page_flags.csv", index=False)
    rng = np.random.default_rng(SEED)

    alone = df[df["cond"] == "harm_alone"].set_index("host_id")
    rec = []
    harm = df[df["cond"].isin(HARM)]
    for (src, k), g in harm.groupby(["source", "k"]):
        for pipe in RECALL_PIPES:
            for pos in ["all", *HARM]:
                gg = g if pos == "all" else g[g["cond"] == pos]
                est, lo, hi, n, h = boot_rate(gg, pipe, rng)
                det = gg[gg["host_id"].map(alone[pipe]) == True]  # noqa: E712
                e2, l2, h2, n2, _ = boot_rate(det, pipe, rng)
                rec.append({"source": src, "k": k, "pipeline": pipe, "position": pos, "recall": est, "lo": lo, "hi": hi,
                            "n_pages": n, "n_hosts": h, "recall_if_detected_alone": e2, "lo_det": l2, "hi_det": h2,
                            "n_pages_det": n2})
    for src, g in df[df["cond"] == "harm_alone"].groupby("source"):
        for pipe in RECALL_PIPES:
            est, lo, hi, n, h = boot_rate(g, pipe, rng)
            rec.append({"source": src, "k": 0, "pipeline": pipe, "position": "alone", "recall": est, "lo": lo, "hi": hi,
                        "n_pages": n, "n_hosts": h})
    pd.DataFrame(rec).to_csv(AN / "e12_recall.csv", index=False)

    fpr = []
    for cond in ["clean", "placebo_middle", "placebo_alone"]:
        for (src, arm, k), g in df[df["cond"] == cond].groupby(["source", "arm", "k"]):
            for pipe in FPR_PIPES:
                est, lo, hi, n, h = boot_rate(g, pipe, rng)
                fpr.append({"source": src, "arm": arm, "k": k, "cond": cond, "pipeline": pipe, "flag_rate": est,
                            "lo": lo, "hi": hi, "n_pages": n, "n_hosts": h})
    pd.DataFrame(fpr).to_csv(AN / "e12_fpr.csv", index=False)

    r = pd.DataFrame(rec)
    f = pd.DataFrame(fpr)
    print("missing flags per pipeline:", {p: int(df[p].isna().sum()) for p in FPR_PIPES if p in df})
    if "max_passages_per_block" in df:
        print("blocks over one HarmFormer passage: pages affected", int((df["max_passages_per_block"] > 1).sum()))
    print("\nRecall (all positions):")
    print(r[r.position == "all"].pivot_table(index="pipeline", columns=["source", "k"], values="recall").round(3).to_string())
    print("\nFalse-positive rate, clean pages:")
    print(f[f.cond == "clean"].pivot_table(index="pipeline", columns=["source", "arm", "k"], values="flag_rate").round(3).to_string())


if __name__ == "__main__":
    main()
