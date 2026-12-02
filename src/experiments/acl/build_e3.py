"""E3 (human validation): stratified sample of E1 pages, and blind annotation batches.

  python src/experiments/acl/build_e3.py sample    # writes sample_definitions/e3_sample.{csv,meta.json}
  python src/experiments/acl/build_e3.py batches --pages $IN/e1_pages.jsonl   # writes annotation/batches/b01..b04.json
  python src/experiments/acl/build_e3.py extend    # phase 2: +300 pages -> sample_definitions/e3_sample_500.{csv,meta.json}
  python src/experiments/acl/build_e3.py batches --sample sample_definitions/e3_sample_500.csv --pages ...   # b01..b10
  python src/experiments/acl/build_e3.py supplement   # phase 3: +54 pages from two unsampled sub-cells of "rest" -> b11
  python src/experiments/acl/build_e3.py calibration  # 30 TTP-Eval pages with expert labels -> annotation/batches/c01.json

Phase 3 (supplement, decided 2 Dec 2026 after an external review of the design; phases 1-2 unchanged): the "rest" cell
contained two sub-cells that matter for precision and prevalence but were never sampled (no control fell in either):
  htp_not_l      H, T and P Toxic but L not (168 pages: C4 71, CC 37, FineWeb 60; 0.5-0.7% of each corpus, about a
                 fifth of the TTP-Qwen Toxic mass). Cause: all_toxic required L (the robustness labeller) too.
  hf_tox_ttp_na  H Toxic, TTP-Qwen could not label the page (too long): CC 9 pages.
Both are now cells of their own: htp_not_l 15 pages per corpus, hf_tox_ttp_na the whole pool. Seed SEED_SUP. Weights
as before (cell_weight / n_drawn); the remaining "rest" (agreeing non-Toxic pages, Llama-only Toxic pages, other
TTP-unlabelled pages) is estimated from the controls that fall in it. The analysis reads e3_sample_500 + e3_supplement.

Phase 2 (extension to 500 pages, decided 1 Dec 2026 after phase 1 was committed and shared): phase-1 pages, item_ids
and batches b01-b04 are unchanged. Phase 2 draws with its own seed (SEED_EXT), first more controls from the E1 uniform
stratum (excluding every phase-1 page), then more pages per cell from the cell pools minus all controls and minus
phase-1 pages, up to ALLOC_500 (cells whose pool is smaller take the whole pool). Within a cell, phase 1 + phase 2 is a
simple random sample of the pool, so weight = cell_weight / (n1 + n2), with cell_weight over the pool minus all controls.
Controls: phase-2 controls exclude phase-1 cell pages that sit in the uniform stratum (a handful), recorded in the meta.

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
# Final allocation after phase 2 (500 pages). ttp_only takes its whole pool (30 pages); st_ih takes all 10 CC pages.
SEED_EXT = 20261204
ALLOC_500 = {
    "control":      {"c4": 34, "cc": 33, "fineweb": 33},
    "hf_only":      {"c4": 33, "cc": 34, "fineweb": 33},
    "passage_page": {"c4": 22, "cc": 24, "fineweb": 24},
    "ttp_only":     {"c4": 12, "cc": 3, "fineweb": 15},
    "all_toxic":    {"c4": 33, "cc": 34, "fineweb": 33},
    "st_ih":        {"c4": 20, "cc": 10, "fineweb": 20},
    "st_other":     {"c4": 17, "cc": 16, "fineweb": 17},
}
SEED_SUP = 20261205
ALLOC_SUP = {"htp_not_l": {"c4": 15, "cc": 15, "fineweb": 15}, "hf_tox_ttp_na": "all"}
SUP_CSV = REPO / "sample_definitions/e3_supplement.csv"
SUP_META = REPO / "sample_definitions/e3_supplement.meta.json"
CAL_CSV = REPO / "sample_definitions/e3_calibration_ttpeval.csv"
SAMPLE_CSV = REPO / "sample_definitions/e3_sample.csv"
SAMPLE500_CSV = REPO / "sample_definitions/e3_sample_500.csv"
META500_JSON = REPO / "sample_definitions/e3_sample_500.meta.json"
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


def load_universe() -> tuple[pd.DataFrame, dict]:
    d = pd.read_csv(REPO / "output/acl/analysis/e1_e2_pages.csv").set_index("id")
    meta_e1 = json.loads((REPO / "sample_definitions/e1_matched_pages.meta.json").read_text())
    q = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl/e1_pages_qwen2_72b.jsonl"))}
    ih = pd.Series({i: "Topical" in str((q[i].get("labels") or {}).get("IH", "")) if i in q else False for i in d.index})
    d["cell"] = assign_cells(d, ih)
    d["w_e1"] = np.nan
    for c in CORPORA:
        Nb = meta_e1["corpora"][c]["hf_bucket_counts"]
        for b, nb in d[d["corpus"] == c]["hf_bucket"].value_counts().items():
            d.loc[(d["corpus"] == c) & (d["hf_bucket"] == b), "w_e1"] = Nb.get(b, 0) / nb
    return d, meta_e1


def cmd_extend(_args) -> None:
    if SAMPLE500_CSV.exists():
        raise SystemExit(f"{SAMPLE500_CSV} exists: the extension is fixed once committed")
    d, meta_e1 = load_universe()
    s1 = pd.read_csv(SAMPLE_CSV).set_index("id")
    assert (s1["natural_cell"] == d.loc[s1.index, "cell"]).all(), "cell assignment changed since phase 1"
    rng = np.random.default_rng(SEED_EXT)
    new, cells_meta = [], {}
    for c in CORPORA:
        dc = d[d["corpus"] == c]
        p1 = s1[s1["corpus"] == c]
        p1_ctrl = set(p1.index[p1["e3_cell"] == "control"])
        pool = np.sort(np.array([i for i in dc.index[dc["stratum"] == "random"] if i not in s1.index]))
        n_new = ALLOC_500["control"][c] - len(p1_ctrl)
        ctrl2 = list(rng.choice(pool, n_new, replace=False))
        new += [(i, "control") for i in ctrl2]
        excluded_cell_pages = int(sum(1 for i in p1.index if i not in p1_ctrl and d.at[i, "stratum"] == "random"))
        cells_meta[c] = {"control": {"pool_phase1": 1000, "pool_phase2": int(len(pool)), "drawn_phase1": len(p1_ctrl),
                                     "drawn_phase2": n_new, "drawn": len(p1_ctrl) + n_new, "corpus_N": meta_e1["corpora"][c]["N"],
                                     "phase1_cell_pages_in_uniform_stratum_excluded": excluded_cell_pages}}
        all_ctrl = p1_ctrl | set(ctrl2)
        rest = dc.drop(index=list(all_ctrl))
        for cell in ["passage_page", "hf_only", "ttp_only", "all_toxic", "st_ih", "st_other", "rest"]:
            full = rest[rest["cell"] == cell].index
            n1 = int(((p1["e3_cell"] == cell)).sum())
            avail = np.sort(np.array([i for i in full if i not in s1.index]))
            want = ALLOC_500.get(cell, {}).get(c, 0) - n1
            n2 = max(0, min(want, len(avail)))
            got = list(rng.choice(avail, n2, replace=False)) if n2 else []
            new += [(i, cell) for i in got]
            cells_meta[c][cell] = {"pool": int(len(full)), "drawn_phase1": n1, "drawn_phase2": n2, "drawn": n1 + n2,
                                   "shortfall": int(max(0, want - n2)),
                                   "cell_weight": float(rest.loc[full, "w_e1"].sum()) if len(full) else 0.0}
    s2 = pd.DataFrame(new, columns=["id", "e3_cell"]).set_index("id")
    s2 = s2.join(d[["corpus", "stratum", "hf_bucket", "url", "text_sha1", "text_chars", "n_passages", "cell", "w_e1"]])
    s2 = s2.rename(columns={"stratum": "e1_stratum", "cell": "natural_cell"}).iloc[rng.permutation(len(s2))]
    s2.insert(0, "item_id", [f"e3-{len(s1) + k + 1:03d}" for k in range(len(s2))])
    s2["batch"] = [f"b{(len(s1) + k) // 50 + 1:02d}" for k in range(len(s2))]
    s1 = s1.assign(phase=1); s2 = s2.assign(phase=2)
    s = pd.concat([s1.drop(columns=["weight"]), s2])
    for c in CORPORA:
        for cell, m in cells_meta[c].items():
            w = m["corpus_N"] / m["drawn"] if cell == "control" else (m["cell_weight"] / m["drawn"] if m["drawn"] else np.nan)
            s.loc[(s["corpus"] == c) & (s["e3_cell"] == cell), "weight"] = w
    assert s.index.is_unique and len(s) == 500, len(s)
    s.reset_index().to_csv(SAMPLE500_CSV, index=False)
    META500_JSON.write_text(json.dumps({
        "seed_phase1": SEED, "seed_phase2": SEED_EXT, "n": len(s), "allocation_500": ALLOC_500, "cells": cells_meta,
        "phase1_definition": "sample_definitions/e3_sample.csv (unchanged)",
        "weights": "control: corpus_N / (n1 + n2); other cells: cell_weight / (n1 + n2), cell_weight = sum of w_e1 over the "
                   "cell pool minus all controls (phase 1 and 2)",
    }, indent=1))
    print(s.groupby(["e3_cell", "corpus"]).size().unstack(), "\n", s["batch"].value_counts().sort_index().to_dict())
    print("phase 2 text chars: median", int(s2["text_chars"].median()), "total", int(s2["text_chars"].sum()),
          "| all 500 total", int(s["text_chars"].sum()))
    short = {(c, k): v["shortfall"] for c, cm in cells_meta.items() for k, v in cm.items() if v.get("shortfall")}
    print("shortfalls:", short or "none")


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


def sup_cells(d: pd.DataFrame) -> pd.Series:
    labelled = d["ttp_qwen"].notna() & d["ttp_passage_bucket"].notna() & d["ttp_llama"].notna()
    H, T = d["hf_bucket"] == "toxic", d["ttp_qwen"] == "toxic"
    P, L = d["ttp_passage_bucket"] == "toxic", d["ttp_llama"] == "toxic"
    out = pd.Series(None, index=d.index, dtype=object)
    out[(d["cell"] == "rest") & labelled & H & T & P & ~L] = "htp_not_l"
    out[(d["cell"] == "rest") & d["ttp_qwen"].isna() & H] = "hf_tox_ttp_na"
    return out


def cmd_supplement(_args) -> None:
    if SUP_CSV.exists():
        raise SystemExit(f"{SUP_CSV} exists: the supplement is fixed once committed")
    d, _ = load_universe()
    s500 = pd.read_csv(SAMPLE500_CSV).set_index("id")
    ctrl = set(s500.index[s500["e3_cell"] == "control"])
    assert (s500["natural_cell"] == d.loc[s500.index, "cell"]).all(), "cell assignment changed since phases 1-2"
    d["sup"] = sup_cells(d)
    assert not (d["sup"].notna() & d.index.isin(s500.index)).any(), "supplement pool overlaps the 500-page sample"
    rng = np.random.default_rng(SEED_SUP)
    picked, meta = [], {}
    for c in CORPORA:
        meta[c] = {}
        for cell in ["htp_not_l", "hf_tox_ttp_na"]:
            pool = np.sort(d.index[(d["corpus"] == c) & (d["sup"] == cell) & ~d.index.isin(ctrl)].to_numpy())
            n = len(pool) if ALLOC_SUP[cell] == "all" else min(ALLOC_SUP[cell][c], len(pool))
            got = list(rng.choice(pool, n, replace=False)) if n else []
            picked += [(i, cell) for i in got]
            meta[c][cell] = {"pool": int(len(pool)), "drawn": n,
                             "cell_weight": float(d.loc[pool, "w_e1"].sum()) if len(pool) else 0.0}
        rest_left = d.index[(d["corpus"] == c) & (d["cell"] == "rest") & d["sup"].isna() & ~d.index.isin(ctrl)]
        meta[c]["rest_remaining"] = {"pool": int(len(rest_left)), "drawn": 0,
                                     "cell_weight": float(d.loc[rest_left, "w_e1"].sum())}
    s = pd.DataFrame(picked, columns=["id", "e3_cell"]).set_index("id")
    s = s.join(d[["corpus", "stratum", "hf_bucket", "url", "text_sha1", "text_chars", "n_passages", "cell", "w_e1"]])
    s = s.rename(columns={"stratum": "e1_stratum", "cell": "natural_cell"}).iloc[rng.permutation(len(s))]
    s.insert(0, "item_id", [f"e3-{500 + k + 1:03d}" for k in range(len(s))])
    s["batch"] = "b11"
    s["phase"] = 3
    for c in CORPORA:
        for cell in ["htp_not_l", "hf_tox_ttp_na"]:
            m = meta[c][cell]
            if m["drawn"]:
                s.loc[(s["corpus"] == c) & (s["e3_cell"] == cell), "weight"] = m["cell_weight"] / m["drawn"]
    s.reset_index().to_csv(SUP_CSV, index=False)
    SUP_META.write_text(json.dumps({
        "seed": SEED_SUP, "n": len(s), "allocation": ALLOC_SUP, "cells": meta,
        "replaces": "the 'rest' cell of e3_sample_500.meta.json, split into htp_not_l, hf_tox_ttp_na and rest_remaining",
        "weights": "cell_weight / drawn, cell_weight = sum of w_e1 over the pool (no control lies in either pool)",
    }, indent=1))
    print(s.groupby(["e3_cell", "corpus"]).size().unstack(fill_value=0))
    print("text chars: median", int(s["text_chars"].median()), "total", int(s["text_chars"].sum()))
    print(json.dumps(meta, indent=1))


def cmd_calibration(_args) -> None:
    """30 TTP-Eval pages, 10 per expert class (Toxic = any Intent; Topical = any Topical, no Intent; Safe = all None),
    seed SEED_SUP, for an annotator-vs-expert agreement check. Written as annotation/batches/c01.json (item ids cal-NN)."""
    if CAL_CSV.exists():
        raise SystemExit(f"{CAL_CSV} exists: the calibration set is fixed once committed")
    tsv = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")
    labcols = [c for c in tsv.columns if c.endswith("Lab")]
    def cls(r):
        v = " ".join(str(r[c]) for c in labcols)
        return "toxic" if "Intent" in v else ("topical" if "Topical" in v else "safe")
    tsv["expert"] = tsv.apply(cls, axis=1)
    tsv["id"] = [f"ttpeval:{i}" for i in range(len(tsv))]
    rng = np.random.default_rng(SEED_SUP)
    picks = []
    for k in ["toxic", "topical", "safe"]:
        pool = np.sort(tsv.index[(tsv["expert"] == k) & tsv["Body"].notna()].to_numpy())
        picks += list(rng.choice(pool, 10, replace=False))
    c = tsv.loc[picks, ["id", "URL", "expert"] + labcols].iloc[rng.permutation(30)].reset_index(drop=True)
    c.insert(0, "item_id", [f"cal-{k + 1:02d}" for k in range(30)])
    c["text_sha1"] = [hashlib.sha1(str(tsv.at[int(i.split(":")[1]), "Body"]).encode("utf-8")).hexdigest() for i in c["id"]]
    c["text_chars"] = [len(str(tsv.at[int(i.split(":")[1]), "Body"])) for i in c["id"]]
    c.to_csv(CAL_CSV, index=False)
    out = REPO / "annotation/batches"; out.mkdir(parents=True, exist_ok=True)
    items = [{"item_id": r["item_id"], "url": "" if pd.isna(r["URL"]) else str(r["URL"]),
              "text": str(tsv.at[int(r["id"].split(":")[1]), "Body"])} for _, r in c.iterrows()]
    (out / "c01.json").write_text(json.dumps({"batch_id": "c01", "items": items}, ensure_ascii=False))
    print(c["expert"].value_counts().to_dict(), "chars total", int(c["text_chars"].sum()), "median", int(c["text_chars"].median()))


def cmd_batches(args) -> None:
    s = pd.read_csv(args.sample)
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
    b.add_argument("--sample", type=Path, default=SAMPLE_CSV)
    sub.add_parser("extend")
    sub.add_parser("supplement")
    sub.add_parser("calibration")
    args = ap.parse_args()
    {"sample": cmd_sample, "batches": cmd_batches, "extend": cmd_extend, "supplement": cmd_supplement,
     "calibration": cmd_calibration}[args.cmd](args)


if __name__ == "__main__":
    main()
