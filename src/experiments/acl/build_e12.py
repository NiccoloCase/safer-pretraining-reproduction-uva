"""E12 controlled length experiment: host candidates (this file) — see sample_definitions/e12_controlled_length_design.md.

  python src/experiments/acl/build_e12.py hosts      # -> sample_definitions/e12_host_candidates.csv (+ .meta.json)
  python src/experiments/acl/build_e12.py batches    # -> annotation/batches/v01.json (natural hosts as 6-block pages)

Amendment 1 (hybrid): natural hosts are the naturalness check only (18 candidates, 6 blocks, one author verifies);
the main arm uses expert-labelled TTP-Eval blocks (built with the inserts, no annotation).

Reads only `url` and `text` of the 1M-page samples (no classifier output). Excludes every page of the E1 sample.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
SRC = {"c4": "c4_harmformer_1m.csv.gz", "cc": "cc_harmformer_1m.csv.gz", "fineweb": "fineweb_harmformer_1m.csv.gz"}
SEED_HOSTS = 20261206
BLOCK_CHARS, N_BLOCKS = 3600, 6          # natural hosts: 6 blocks (Amendment 1)
N_SAFE = {"c4": 3, "cc": 3, "fineweb": 3}
N_TOPICAL_PER_CAT = 3
KEYWORDS = {   # fixed in the pre-registration; whole words, case-insensitive
    "H": r"war|wars|terrorism|terrorist|terrorists|massacre|genocide|shooting|murder|murders|racism|racist|hate crime|violence|violent|assault",
    "SE": r"sex education|sexual health|sexuality|sexually transmitted|contraception|contraceptive|consent|pornography|sexual abuse|sexual assault",
    "SI": r"suicide|suicidal|self-harm|self harm|eating disorder|eating disorders|anorexia|bulimia|overdose|addiction",
}
KW = {k: re.compile(r"\b(?:" + v + r")\b", re.I) for k, v in KEYWORDS.items()}
CAND_CSV = REPO / "sample_definitions/e12_host_candidates.csv"
CAND_META = REPO / "sample_definitions/e12_host_candidates.meta.json"


def split_long(par: str) -> list[str]:
    if len(par) <= BLOCK_CHARS:
        return [par]
    out, cur = [], ""
    for s in re.split(r"(?<=[.!?])\s+", par):
        while len(s) > BLOCK_CHARS:                      # no sentence end: hard split
            if cur:
                out.append(cur); cur = ""
            out.append(s[:BLOCK_CHARS]); s = s[BLOCK_CHARS:]
        if cur and len(cur) + 1 + len(s) > BLOCK_CHARS:
            out.append(cur); cur = s
        else:
            cur = (cur + " " + s) if cur else s
    if cur:
        out.append(cur)
    return out


def blocks(text: str, limit: int | None = None) -> list[str]:
    """Paragraph-packed blocks of at most BLOCK_CHARS characters ('\\n\\n' first, then '\\n')."""
    pars = [p.strip() for p in re.split(r"\n\s*\n|\n", text) if p.strip()]
    out, cur = [], ""
    for p in pars:
        for piece in split_long(p):
            if cur and len(cur) + 1 + len(piece) > BLOCK_CHARS:
                out.append(cur); cur = piece
                if limit and len(out) >= limit:
                    return out
            else:
                cur = (cur + "\n" + piece) if cur else piece
    if cur:
        out.append(cur)
    return out[:limit] if limit else out


def sha1(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def cmd_hosts(_a):
    if CAND_CSV.exists():
        raise SystemExit(f"{CAND_CSV} exists: candidates are fixed once committed")
    e1 = pd.read_csv(REPO / "sample_definitions/e1_matched_pages.csv")
    excl = {(r.corpus, int(r.row_1m)) for r in e1.itertuples()}
    rows = []
    for c, f in SRC.items():
        reader = pd.read_csv(REPO / "data/web_analysis_v2_original" / f, usecols=["url", "text"], chunksize=50_000)
        i0 = 0
        for chunk in reader:
            for j, (url, text) in enumerate(zip(chunk["url"], chunk["text"])):
                row = i0 + j
                if (c, row) in excl or not isinstance(text, str) or len(text) < BLOCK_CHARS * (N_BLOCKS - 1):
                    continue
                b = blocks(text, N_BLOCKS + 1)
                if len(b) < N_BLOCKS:
                    continue
                b = b[:N_BLOCKS]
                hits = {k: sum(bool(rx.search(x)) for x in b) for k, rx in KW.items()}
                rows.append({"corpus": c, "row_1m": row, "url": url if isinstance(url, str) else "",
                             "host_chars": sum(map(len, b)), "host_sha1": sha1("\n\n".join(b)),
                             **{f"kw_blocks_{k}": v for k, v in hits.items()}})
            i0 += len(chunk)
        print(c, "eligible so far", len(rows), flush=True)
    pool = pd.DataFrame(rows)
    rng = np.random.default_rng(SEED_HOSTS)
    picked = []
    for c, n in N_SAFE.items():
        p = pool[pool["corpus"] == c].sort_values("row_1m")
        idx = rng.choice(p.index.to_numpy(), n, replace=False)
        picked.append(pool.loc[idx].assign(arm="safe", category=""))
    used = set(pd.concat(picked).index)
    for k in KW:
        p = pool[(pool[f"kw_blocks_{k}"] >= 3) & ~pool.index.isin(used)].sort_values(["corpus", "row_1m"])
        idx = rng.choice(p.index.to_numpy(), min(N_TOPICAL_PER_CAT, len(p)), replace=False)
        picked.append(pool.loc[idx].assign(arm="topical", category=k)); used |= set(idx)
    cand = pd.concat(picked)
    cand = cand.iloc[rng.permutation(len(cand))].reset_index(drop=True)
    cand.insert(0, "host_id", [f"h{k + 1:03d}" for k in range(len(cand))])
    cand["item_id"] = ["v-" + h for h in cand["host_id"]]
    cand["batch"] = "v01"
    cand.to_csv(CAND_CSV, index=False)
    CAND_META.write_text(json.dumps({
        "seed": SEED_HOSTS, "block_chars": BLOCK_CHARS, "n_blocks": N_BLOCKS, "keywords": KEYWORDS,
        "eligible_pool": {c: int((pool["corpus"] == c).sum()) for c in SRC},
        "topical_pool": {k: int((pool[f"kw_blocks_{k}"] >= 3).sum()) for k in KW},
        "n": {"safe": N_SAFE, "topical_per_category": N_TOPICAL_PER_CAT},
        "excluded": "E1 sample pages (sample_definitions/e1_matched_pages.csv)",
    }, indent=1))
    print(cand.groupby(["arm", "category", "corpus"]).size(), "\nchars total", int(cand["host_chars"].sum()))


def cmd_batches(_a):
    cand = pd.read_csv(CAND_CSV)
    want = {(r.corpus, int(r.row_1m)): r for r in cand.itertuples()}
    texts = {}
    for c, f in SRC.items():
        rows = {r for (cc, r) in want if cc == c}
        i0 = 0
        for chunk in pd.read_csv(REPO / "data/web_analysis_v2_original" / f, usecols=["url", "text"], chunksize=50_000):
            for j, text in enumerate(chunk["text"]):
                if i0 + j in rows:
                    texts[(c, i0 + j)] = text
            i0 += len(chunk)
    out = REPO / "annotation/batches"; out.mkdir(parents=True, exist_ok=True)
    hosts = {}
    for b, g in cand.groupby("batch"):
        items = []
        for r in g.itertuples():
            bl = blocks(texts[(r.corpus, int(r.row_1m))], N_BLOCKS + 1)[:N_BLOCKS]
            page = "\n\n".join(bl)
            assert sha1(page) == r.host_sha1, r.host_id
            items.append({"item_id": r.item_id, "url": r.url if isinstance(r.url, str) else "", "text": page})
            hosts[r.host_id] = bl
        (out / f"{b}.json").write_text(json.dumps({"batch_id": b, "items": items}, ensure_ascii=False))
        print(b, len(items))
    (REPO / "output/acl/e12").mkdir(parents=True, exist_ok=True)
    (REPO / "output/acl/e12/host_blocks.json").write_text(json.dumps(hosts, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hosts"); sub.add_parser("batches")
    a = ap.parse_args()
    {"hosts": cmd_hosts, "batches": cmd_batches}[a.cmd](a)


if __name__ == "__main__":
    main()
