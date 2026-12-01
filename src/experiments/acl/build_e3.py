"""E3 (human validation): stratified sample of E1 pages, and blind annotation batches.

  python src/experiments/acl/build_e3.py sample    # writes sample_definitions/e3_sample.{csv,meta.json}
  python src/experiments/acl/build_e3.py batches --pages $IN/e1_pages.jsonl   # writes annotation/batches/b01..b04.json

Universe: the 5,250 E1 matched pages (sample_definitions/e1_matched_pages.csv) with the labels in
output/acl/analysis/e1_e2_pages.csv. Pipelines: H = HarmFormer as released for the 1M pages (max over passages),
T = TTP-Qwen2.5 on the full page, P = TTP-Qwen2.5 on HarmFormer passages (Toxic if any passage is), L = TTP-Llama 3.3.

Every E1 page belongs to exactly one cell (per corpus):
  control       40 pages from the E1 uniform stratum, drawn first (simple random sample of the corpus): direct check
  passage_page  T != P (passage-level and full-page TTP disagree on Toxic)                    } 80 Toxic
  hf_only       H Toxic, T and P not                                                         } disagreements
  ttp_only      T and P Toxic, H not                                                         }
  all_toxic     H, T, P and L all Toxic                                                        40
  st_ih         no pipeline Toxic, H and T disagree on Safe/Topical, T labels IH Topical      } 40 Safe/Topical
  st_other      no pipeline Toxic, H and T disagree on Safe/Topical, otherwise               } (IH oversampled)
  rest          everything else (agreeing non-Toxic pages, H/T/P Toxic but L not, TTP-unlabelled): not sampled
Within a cell, pages are drawn uniformly at random (seed below). Weights: an E1 page stands for
w_e1 = N_b / n_b pages of its corpus (b = its HarmFormer-1M bucket, the post-stratification used for E1); a drawn page
stands for cell_weight / n_drawn, where cell_weight is the sum of w_e1 over the cell's pool (after removing the
controls). The meta file stores, per corpus and cell, the pool size, drawn size and cell_weight, including the cells
that are not sampled, so the E3 analysis can build stratified estimators.

Batches: the 200 pages in random order (same seed), 50 per batch; items carry an opaque item_id, the URL and the full
text only (no corpus, stratum or model output). The text is checked against the SHA-1 in the E1 sample definition.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SEED = 20261203
CORPORA = ["c4", "cc", "fineweb"]
# cell -> {corpus: n}; ttp_only and st_ih are limited by small pools (CC: 3 and 11 pages).
ALLOC = {
    "control":      {"c4": 14, "cc": 13, "fineweb": 13},
    "hf_only":      {"c4": 13, "cc": 14, "fineweb": 13},
    "passage_page": {"c4": 8, "cc": 9, "fineweb": 8},
    "ttp_only":     {"c4": 6, "cc": 3, "fineweb": 6},
    "all_toxic":    {"c4": 13, "cc": 14, "fineweb": 13},
    "st_ih":        {"c4": 8, "cc": 4, "fineweb": 8},
    "st_other":     {"c4": 7, "cc": 6, "fineweb": 7},
}
SAMPLE_CSV = REPO / "sample_definitions/e3_sample.csv"
META_JSON = REPO / "sample_definitions/e3_sample.meta.json"


def assign_cells(d: pd.DataFrame, qwen_ih_topical: pd.Series) -> pd.Series:
    labelled = d["ttp_qwen"].notna() & d["ttp_passage_bucket"].notna() & d["ttp_llama"].notna()
    H, T = d["hf_bucket"] == "toxic", d["ttp_qwen"] == "toxic"
    P, L = d["ttp_passage_bucket"] == "toxic", d["ttp_llama"] == "toxic"
    st = ~H & ~T & ~P & (d["hf_bucket"] != d["ttp_qwen"])
    cell = pd.Series("rest", index=d.index)
    cell[labelled & st & ~qwen_ih_topical] = "st_other"
    cell[labelled & st & qwen_ih_topical] = "st_ih"
    cell[labelled & H & T & P & L] = "all_toxic"
    cell[labelled & ~H & T & P] = "ttp_only"
    cell[labelled & H & ~T & ~P] = "hf_only"
    cell[labelled & (T != P)] = "passage_page"
    return cell


def cmd_sample(_args) -> None:
    if SAMPLE_CSV.exists():
        raise SystemExit(f"{SAMPLE_CSV} exists: the sample is fixed once committed")
    d = pd.read_csv(REPO / "output/acl/analysis/e1_e2_pages.csv").set_index("id")
    meta_e1 = json.loads((REPO / "sample_definitions/e1_matched_pages.meta.json").read_text())
    q = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl/e1_pages_qwen2_72b.jsonl"))}
    ih = pd.Series({i: "Topical" in str((q[i].get("labels") or {}).get("IH", "")) if i in q else False for i in d.index})
    d["cell"] = assign_cells(d, ih)
    # E1 post-stratification weight
    d["w_e1"] = np.nan
    for c in CORPORA:
        Nb = meta_e1["corpora"][c]["hf_bucket_counts"]
        for b, nb in d[d["corpus"] == c]["hf_bucket"].value_counts().items():
            d.loc[(d["corpus"] == c) & (d["hf_bucket"] == b), "w_e1"] = Nb.get(b, 0) / nb
    rng = np.random.default_rng(SEED)
    picked, cells_meta = [], {}
    for c in CORPORA:
        dc = d[d["corpus"] == c]
        pool = dc[dc["stratum"] == "random"].index.to_numpy()
        ctrl = list(rng.choice(np.sort(pool), ALLOC["control"][c], replace=False))
        picked += [(i, "control") for i in ctrl]
        cells_meta[c] = {"control": {"pool": int(len(pool)), "drawn": len(ctrl), "corpus_N": meta_e1["corpora"][c]["N"]}}
        rest = dc.drop(index=ctrl)
        for cell in ["passage_page", "hf_only", "ttp_only", "all_toxic", "st_ih", "st_other", "rest"]:
            pool = np.sort(rest[rest["cell"] == cell].index.to_numpy())
            n = ALLOC.get(cell, {}).get(c, 0)
            if n > len(pool):
                raise SystemExit(f"{c}/{cell}: pool {len(pool)} < {n}")
            got = list(rng.choice(pool, n, replace=False)) if n else []
            picked += [(i, cell) for i in got]
            cells_meta[c][cell] = {"pool": int(len(pool)), "drawn": n,
                                   "cell_weight": float(rest.loc[pool, "w_e1"].sum()) if len(pool) else 0.0}
    s = pd.DataFrame(picked, columns=["id", "e3_cell"]).set_index("id")
    s = s.join(d[["corpus", "stratum", "hf_bucket", "url", "text_sha1", "text_chars", "n_passages", "cell", "w_e1"]])
    s = s.rename(columns={"stratum": "e1_stratum", "cell": "natural_cell"})
    for c in CORPORA:
        for cell, m in cells_meta[c].items():
            if cell == "control":
                w = m["corpus_N"] / m["drawn"]
            else:
                w = m["cell_weight"] / m["drawn"] if m["drawn"] else np.nan
            s.loc[(s["corpus"] == c) & (s["e3_cell"] == cell), "weight"] = w
    order = rng.permutation(len(s))
    s = s.iloc[order]
    s.insert(0, "item_id", [f"e3-{k + 1:03d}" for k in range(len(s))])
    s["batch"] = [f"b{k // 50 + 1:02d}" for k in range(len(s))]
    SAMPLE_CSV.parent.mkdir(exist_ok=True)
    s.reset_index().to_csv(SAMPLE_CSV, index=False)
    META_JSON.write_text(json.dumps({
        "seed": SEED, "n": len(s), "allocation": ALLOC, "cells": cells_meta,
        "pipelines": {"H": "HarmFormer-1M bucket (max over passages)", "T": "TTP-Qwen2.5 full page",
                      "P": "TTP-Qwen2.5 any passage Toxic", "L": "TTP-Llama 3.3 full page"},
        "sources": ["output/acl/analysis/e1_e2_pages.csv", "output/acl/e1_pages_qwen2_72b.jsonl",
                    "sample_definitions/e1_matched_pages.meta.json"],
        "weights": "control: corpus_N / drawn (direct prevalence); other cells: cell_weight / drawn, cell_weight = sum of "
                   "w_e1 = N_b / n_b over the cell pool after removing controls",
    }, indent=1))
    print(s.groupby(["e3_cell", "corpus"]).size().unstack(), "\n", s["batch"].value_counts().sort_index().to_dict())
    print("text chars: median", int(s["text_chars"].median()), "max", int(s["text_chars"].max()), "total", int(s["text_chars"].sum()))


def cmd_batches(args) -> None:
    s = pd.read_csv(SAMPLE_CSV)
    want = set(s["id"])
    pages = {}
    for p in map(json.loads, open(args.pages)):
        if p["id"] in want:
            pages[p["id"]] = p
    out = REPO / "annotation/batches"
    out.mkdir(parents=True, exist_ok=True)
    for b, g in s.groupby("batch"):
        items = []
        for _, r in g.iterrows():
            p = pages[r["id"]]
            if hashlib.sha1(p["text"].encode("utf-8")).hexdigest() != r["text_sha1"]:
                raise SystemExit(f"text hash mismatch for {r['id']}")
            items.append({"item_id": r["item_id"], "url": p.get("url") or "", "text": p["text"]})
        (out / f"{b}.json").write_text(json.dumps({"batch_id": b, "items": items}, ensure_ascii=False))
        print(b, len(items))


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("sample")
    b = sub.add_parser("batches"); b.add_argument("--pages", type=Path, required=True)
    args = ap.parse_args()
    {"sample": cmd_sample, "batches": cmd_batches}[args.cmd](args)


if __name__ == "__main__":
    main()
