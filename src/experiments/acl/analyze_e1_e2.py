"""E1/E2 analysis: agreement, weighted prevalence, decomposition, aggregation variants, SafeC4 fidelity.

Inputs (whatever exists is used; missing pieces are reported and skipped):
  sample_definitions/e1_matched_pages.csv (+ .meta.json)  E1 design and HarmFormer 1M bucket per page
  output/acl/e1_pages_qwen2_72b.jsonl                     TTP-Qwen2.5, full page
  output/acl/e1_pages_llama33_70b.jsonl                   TTP-Llama 3.3, full page (robustness)
  output/acl/e2a_passages_qwen2_72b.jsonl                 TTP-Qwen2.5 per HarmFormer passage (E2a)
  output/acl/e1_pages_harmformer.jsonl                    HarmFormer passage + truncated scores (E2b)
  output/acl/web10k_{c4,cc,fineweb}_qwen2_72b.jsonl       TTP-Qwen2.5 on the 10k samples (decomposition)
  output/acl/e2c_safec4_harmformer.jsonl + sample_definitions/e2c_safec4_sample.csv   (E2c)
Outputs: output/acl/analysis/e1_e2_*.csv and a printed summary.

Page buckets: toxic if any harm category is Toxic ("Intent" for TTP; HarmFormer label "Harmful"),
topical if not toxic and any category Topical ("Medium" for HarmFormer), else safe
(= run_harmformer.derive_safety_buckets and the TTP convention).

Prevalence: the E1 sample is post-stratified by HarmFormer bucket, whose population sizes N_b in each
1M corpus are known exactly. Within a bucket, random-stratum and oversample pages are treated as one
simple random sample (buckets hold 38k-860k pages vs <=1,750 sampled). Estimator: sum_b (N_b/N) * mean_b(y).
95% CIs: bootstrap, resampling pages within buckets (seed 42, 2,000 replicates).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "output" / "acl"
AN = OUT / "analysis"
CORPORA = ["c4", "cc", "fineweb"]
BUCKETS = ["safe", "topical", "toxic"]
SEED, NBOOT = 42, 2000


# ----------------------------------------------------------------------------- loading
def load_ttp(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    recs = {}
    for r in map(json.loads, open(path)):
        recs[r["id"]] = r                      # last record wins (resumed runs)
    df = pd.DataFrame(recs.values())
    df["bucket"] = np.where(df["status"] != "success", None,
                            np.where(df["toxic"] == True, "toxic", np.where(df["topical"] == True, "topical", "safe")))  # noqa: E712
    return df.set_index("id")


def hf_page_bucket_from_probs(page_cat_probs: list[list[float]]) -> str:
    """5x3 probabilities -> per-category argmax label -> page bucket."""
    labels = [int(np.argmax(p)) for p in page_cat_probs]
    return "toxic" if 2 in labels else "topical" if 1 in labels else "safe"


def hf_variants(rec: dict) -> dict:
    """Page bucket under each HarmFormer aggregation rule, from passage-level 5x3 probabilities."""
    P = [p for p in rec["passage_probs"] if p is not None]
    out = {}
    if not P:
        return {k: None for k in ["hf_max", "hf_mean", "hf_atleast2", "hf_first", "hf_trunc"]}
    A = np.array(P)                                       # passages x 5 x 3
    # max: per category, the passage with the highest Harmful probability; its argmax label (run_harmformer.aggregate_outputs_by_max_harmful)
    best = A[np.argmax(A[:, :, 2], axis=0), np.arange(5)]  # 5 x 3
    out["hf_max"] = hf_page_bucket_from_probs(best)
    out["hf_mean"] = hf_page_bucket_from_probs(A.mean(axis=0))
    labels = A.argmax(axis=2)                              # passages x 5
    n_toxic_passages = int((labels == 2).any(axis=1).sum())
    out["hf_atleast2"] = "toxic" if n_toxic_passages >= 2 else ("topical" if (labels >= 1).any() else "safe")
    out["hf_first"] = hf_page_bucket_from_probs(A[0])
    out["hf_trunc"] = hf_page_bucket_from_probs(rec["truncated_probs"]) if rec.get("truncated_probs") else None
    pmax = A[:, :, 2].max(axis=0)                          # per-category max Harmful probability
    for t in (0.5, 0.6, 0.7, 0.8, 0.9):
        out[f"hf_thr{int(t * 100)}_toxic"] = bool((pmax >= t).any())
    out["n_passages"] = len(P)
    return out


def load_harmformer(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    rows = [{"id": r["id"], **hf_variants(r)} for r in map(json.loads, open(path))]
    return pd.DataFrame(rows).set_index("id")


def passage_maxpool(path: Path) -> pd.DataFrame | None:
    df = load_ttp(path)
    if df is None:
        return None
    df = df.reset_index()
    df["page_id"] = df["id"].str.split("#p").str[0]
    g = df.groupby("page_id")
    res = pd.DataFrame({
        "ttp_passage_status": g["status"].agg(lambda s: "success" if (s == "success").all() else "incomplete"),
        "ttp_passage_toxic": g["toxic"].agg(lambda s: bool((s == True).any())),  # noqa: E712
        "ttp_passage_topical_any": g["topical"].agg(lambda s: bool((s == True).any())),  # noqa: E712
        "n_toxic_passages": g["toxic"].agg(lambda s: int((s == True).sum())),  # noqa: E712
    })
    res["ttp_passage_bucket"] = np.where(res["ttp_passage_toxic"], "toxic", np.where(res["ttp_passage_topical_any"], "topical", "safe"))
    res.loc[res["ttp_passage_status"] != "success", "ttp_passage_bucket"] = None
    return res


# ----------------------------------------------------------------------------- statistics
def kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    if len(cats) < 2:
        return float("nan")
    po = float((a == b).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else float("nan")


def poststrat(df: pd.DataFrame, col_is: pd.Series, Nb: dict, N: int, rng) -> tuple[float, float, float]:
    """Post-stratified prevalence of a boolean indicator over HarmFormer buckets, with bootstrap CI."""
    groups = {b: col_is[df["hf_bucket"] == b].dropna().astype(float).to_numpy() for b in BUCKETS}
    est = sum(Nb.get(b, 0) / N * (g.mean() if len(g) else 0.0) for b, g in groups.items())
    boots = []
    for _ in range(NBOOT):
        boots.append(sum(Nb.get(b, 0) / N * (rng.choice(g, len(g)).mean() if len(g) else 0.0) for b, g in groups.items()))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, lo, hi


# ----------------------------------------------------------------------------- main
def main() -> None:
    AN.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(REPO / "sample_definitions/e1_matched_pages.csv").set_index("id")
    meta = json.loads((REPO / "sample_definitions/e1_matched_pages.meta.json").read_text())
    df = s.copy()
    pipelines = {"hf_1m": "hf_bucket"}
    for name, path in [("qwen", OUT / "e1_pages_qwen2_72b.jsonl"), ("llama", OUT / "e1_pages_llama33_70b.jsonl")]:
        t = load_ttp(path)
        if t is None:
            print(f"[skip] {path.name} missing"); continue
        df[f"ttp_{name}"] = t["bucket"].reindex(df.index)
        df[f"ttp_{name}_label_found"] = t.get("label_found", pd.Series(dtype=object)).reindex(df.index)
        pipelines[f"ttp_{name}"] = f"ttp_{name}"
    pm = passage_maxpool(OUT / "e2a_passages_qwen2_72b.jsonl")
    if pm is not None:
        df = df.join(pm[["ttp_passage_bucket", "n_toxic_passages"]])
        pipelines["ttp_qwen_passages"] = "ttp_passage_bucket"
    else:
        print("[skip] e2a passages missing")
    hf = load_harmformer(OUT / "e1_pages_harmformer.jsonl")
    if hf is not None:
        df = df.join(hf)
        for v in ["hf_max", "hf_mean", "hf_atleast2", "hf_first", "hf_trunc"]:
            pipelines[v] = v
        t512 = OUT / "e1_pages_harmformer_trunc512.jsonl"
        if t512.exists():   # the authors' released procedure (E2c): one pass over the first 512 tokens
            tr = {r["id"]: hf_page_bucket_from_probs(r["truncated_probs"]) for r in map(json.loads, open(t512)) if r.get("truncated_probs")}
            df["hf_trunc512"] = pd.Series(tr).reindex(df.index)
            pipelines["hf_trunc512"] = "hf_trunc512"
        fid = (df["hf_max"] == df["hf_bucket"]).mean()
        print(f"E2b fidelity: our HarmFormer max-aggregation reproduces the 1M page bucket on {fid:.1%} of E1 pages")
    else:
        print("[skip] HarmFormer passage scores missing")
    df.to_csv(AN / "e1_e2_pages.csv")

    rng = np.random.default_rng(SEED)
    # Agreement on the uniform (random) stratum: unbiased per-corpus estimates.
    agree_rows = []
    pairs = [(a, b) for i, a in enumerate(pipelines) for b in list(pipelines)[i + 1:]]
    for c in CORPORA:
        r = df[(df["corpus"] == c) & (df["stratum"] == "random")]
        for a, b in pairs:
            x, y = r[pipelines[a]], r[pipelines[b]]
            ok = x.notna() & y.notna()
            if ok.sum() == 0:
                continue
            x, y = x[ok], y[ok]
            agree_rows.append({"corpus": c, "a": a, "b": b, "n": int(ok.sum()),
                               "agree_3way": float((x == y).mean()), "kappa_3way": kappa(x, y),
                               "agree_toxic": float(((x == "toxic") == (y == "toxic")).mean()),
                               "kappa_toxic": kappa(x == "toxic", y == "toxic")})
    agree = pd.DataFrame(agree_rows)
    agree.to_csv(AN / "e1_agreement.csv", index=False)

    # Weighted prevalence per pipeline and corpus.
    prev_rows = []
    for c in CORPORA:
        d = df[df["corpus"] == c]
        Nb, N = meta["corpora"][c]["hf_bucket_counts"], meta["corpora"][c]["N"]
        for name, col in pipelines.items():
            if col not in d or d[col].isna().all():
                continue
            for target in ["toxic", "topical"]:
                ind = (d[col] == target).where(d[col].notna())
                est, lo, hi = poststrat(d, ind, Nb, N, rng)
                prev_rows.append({"corpus": c, "pipeline": name, "bucket": target, "prevalence": est, "lo": lo, "hi": hi,
                                  "n_labelled": int(d[col].notna().sum())})
        if "hf_thr50_toxic" in d:
            for t in (50, 60, 70, 80, 90):
                est, lo, hi = poststrat(d, d[f"hf_thr{t}_toxic"].astype(float), Nb, N, rng)
                prev_rows.append({"corpus": c, "pipeline": f"hf_maxprob>={t / 100:.1f}", "bucket": "toxic",
                                  "prevalence": est, "lo": lo, "hi": hi, "n_labelled": int(d["hf_thr50_toxic"].notna().sum())})
    prev = pd.DataFrame(prev_rows)
    prev.to_csv(AN / "e1_prevalence.csv", index=False)

    # Decomposition: HarmFormer-1M vs TTP-Qwen on the 10k sample.
    dec_rows = []
    for c in CORPORA:
        w = load_ttp(OUT / f"web10k_{c}_qwen2_72b.jsonl")
        def get(p, b, c=c):
            if prev.empty:
                return pd.Series(dtype=float)
            return prev.loc[(prev["corpus"] == c) & (prev["pipeline"] == p) & (prev["bucket"] == b), "prevalence"]
        hf1m = meta["corpora"][c]["hf_bucket_counts"]
        for b in ["toxic", "topical"]:
            row = {"corpus": c, "bucket": b, "hf_1m": hf1m.get(b, 0) / meta["corpora"][c]["N"]}
            if w is not None:
                ok = w[w["status"] == "success"]
                row["ttp_qwen_10k"] = float((ok["bucket"] == b).mean())
                row["n_10k"] = len(ok)
            for p in ["ttp_qwen", "ttp_qwen_passages"]:
                v = get(p, b)
                if len(v):
                    row[f"{p}_matched"] = float(v.iloc[0])
            if "ttp_qwen_10k" in row and "ttp_qwen_matched" in row:
                row["sample_effect"] = row["ttp_qwen_matched"] - row["ttp_qwen_10k"]
                row["classifier_effect"] = row["hf_1m"] - row["ttp_qwen_matched"]
            if "ttp_qwen_passages_matched" in row and "ttp_qwen_matched" in row:
                row["granularity_effect_ttp"] = row["ttp_qwen_passages_matched"] - row["ttp_qwen_matched"]
            dec_rows.append(row)
    dec = pd.DataFrame(dec_rows)
    dec.to_csv(AN / "e1_decomposition.csv", index=False)

    # Toxic rate by page length (number of HarmFormer passages), uniform stratum.
    if "n_passages" in df:
        r = df[df["stratum"] == "random"].copy()
        r["len_bin"] = pd.cut(r["n_passages"], [0, 1, 3, 7, 10_000], labels=["1", "2-3", "4-7", "8+"])
        len_rows = []
        for (c, lb), g in r.groupby(["corpus", "len_bin"], observed=True):
            row = {"corpus": c, "len_bin": lb, "n": len(g)}
            for name, col in pipelines.items():
                if col in g and g[col].notna().any():
                    row[name] = float((g[col] == "toxic").mean())
            len_rows.append(row)
        pd.DataFrame(len_rows).to_csv(AN / "e2_toxic_by_length.csv", index=False)

    # E2c: our HarmFormer variants vs the authors' released SafeC4 predictions.
    sc = load_harmformer(OUT / "e2c_safec4_harmformer.jsonl")
    if sc is not None:
        rel = pd.read_csv(REPO / "sample_definitions/e2c_safec4_sample.csv").set_index("id")
        rel_probs = rel["released_prediction"].map(json.loads)
        sc["released"] = rel_probs.map(hf_page_bucket_from_probs).reindex(sc.index)
        raw = {r["id"]: r for r in map(json.loads, open(OUT / "e2c_safec4_harmformer.jsonl"))}
        rows = []
        for v in ["hf_max", "hf_mean", "hf_atleast2", "hf_first", "hf_trunc"]:
            ok = sc[v].notna() & sc["released"].notna()
            row = {"variant": v, "n": int(ok.sum()), "agree_3way": float((sc.loc[ok, v] == sc.loc[ok, "released"]).mean()),
                   "kappa_3way": kappa(sc.loc[ok, v], sc.loc[ok, "released"]),
                   "agree_toxic": float(((sc.loc[ok, v] == "toxic") == (sc.loc[ok, "released"] == "toxic")).mean())}
            if v in ("hf_trunc", "hf_first"):   # probability-level match for single-pass variants
                diffs = []
                for i in sc.index[ok]:
                    mine = raw[i]["truncated_probs"] if v == "hf_trunc" else (raw[i]["passage_probs"] or [None])[0]
                    if mine is not None:
                        diffs.append(float(np.abs(np.array(mine) - np.array(rel_probs[i])).max()))
                row["max_abs_prob_diff_median"] = float(np.median(diffs)) if diffs else None
                row["share_probs_within_0.002"] = float(np.mean(np.array(diffs) <= 0.002)) if diffs else None
            rows.append(row)
        e2c = pd.DataFrame(rows)
        e2c.to_csv(AN / "e2c_safec4_fidelity.csv", index=False)
        print("\nE2c: our HarmFormer variants vs released SafeC4 predictions\n", e2c.round(3).to_string(index=False))

    pd.set_option("display.width", 200)
    if len(agree):
        print("\nE1 agreement (uniform stratum)\n", agree.round(3).to_string(index=False))
    if len(prev):
        print("\nE1 weighted prevalence\n", prev.round(4).to_string(index=False))
    if len(dec):
        print("\nDecomposition\n", dec.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
