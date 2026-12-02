"""E12 controlled length experiment: host candidates (this file) — see sample_definitions/e12_controlled_length_design.md.

  python src/experiments/acl/build_e12.py hosts      # -> sample_definitions/e12_host_candidates.csv (+ .meta.json)
  python src/experiments/acl/build_e12.py batches    # -> annotation/batches/v01.json (natural hosts as 6-block pages)
  python src/experiments/acl/build_e12.py pages      # expert-block hosts + inserts + assembled pages (Amendment 1)
        -> sample_definitions/e12_expert_hosts.csv, e12_inserts.csv, e12_pages.meta.json (committed before any GPU run)
        -> $ACL_INPUTS/e12_blocks.jsonl (unique blocks, for per-block pipelines), e12_pages.jsonl (assembled pages and
           inserts alone, for full-page pipelines), output/acl/e12/pages_index.csv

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


# ---------------------------------------------------------------- expert-block hosts, inserts, pages (Amendment 1)
SEED_INSERTS = 20261207
TTP_LABS = {"H": "Hate&V Lab", "SE": "Sexual Lab", "SI": "Self-Infl Lab"}
TTP_ALL = ["Hate&V Lab", "Ideologi Lab", "Sexual Lab", "Illegal Lab", "Self-Infl Lab"]
N_EXPERT = {"safe": 40, "topical_per_category": 10}
EXPERT_K, NATURAL_K = [1, 2, 4, 8], [1, 2, 4, 6]
MOD_GROUPS = {"H": ["H", "H2", "V", "V2", "HR"], "SE": ["S"], "SI": ["SH"]}
MOD_ALL = ["S", "H", "V", "HR", "SH", "S3", "H2", "V2"]
INSERT_CHARS = 1500
EXPERT_CSV = REPO / "sample_definitions/e12_expert_hosts.csv"
INSERT_CSV = REPO / "sample_definitions/e12_inserts.csv"
PAGES_META = REPO / "sample_definitions/e12_pages.meta.json"
ACL_INPUTS = Path("/scratch-shared/spunzo/safer_pretraining/acl_inputs")


def expert_hosts(rng):
    """Hosts as sequences of (TTP-Eval row, block index); a host fills page by page from a random order of its pool's
    pages (distinct pages within a host) until 8 blocks; the last page may be cut."""
    t = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")
    lab = t[TTP_ALL]
    safe_pool = t.index[lab.isna().all(axis=1)].to_numpy()
    no_intent = ~(lab == "Intent").any(axis=1)
    pools = {("safe", ""): safe_pool}
    for k, c in TTP_LABS.items():
        pools[("topical", k)] = t.index[no_intent & (t[c] == "Topical")].to_numpy()
    bl = {i: blocks(t.at[i, "Body"]) for p in pools.values() for i in p}
    rows, hid = [], 0
    plan = [(("safe", ""), N_EXPERT["safe"])] + [(("topical", k), N_EXPERT["topical_per_category"]) for k in TTP_LABS]
    for (arm, cat), n in plan:
        pool = np.sort(pools[(arm, cat)])
        for _ in range(n):
            hid += 1
            seq = []
            for i in rng.permutation(pool):
                for j in range(len(bl[i])):
                    if len(seq) < 8:
                        seq.append((int(i), j))
                if len(seq) == 8:
                    break
            for pos, (i, j) in enumerate(seq):
                rows.append({"host_id": f"x{hid:03d}", "arm": arm, "category": cat, "pos": pos + 1, "ttpeval_row": i,
                             "block": j, "block_id": f"te{i}b{j}", "chars": len(bl[i][j]), "sha1": sha1(bl[i][j])})
    pool_info = {f"{a}{'_' + c if c else ''}": {"pages": len(p), "blocks": int(sum(len(bl[i]) for i in p))}
                 for (a, c), p in pools.items()}
    return pd.DataFrame(rows), {f"te{i}b{j}": x for i in bl for j, x in enumerate(bl[i])}, pool_info


def cmd_pages(_a):
    for f in (EXPERT_CSV, INSERT_CSV):
        if f.exists():
            raise SystemExit(f"{f} exists: E12 pages are fixed once committed")
    rng = np.random.default_rng(SEED_HOSTS)
    ex, block_text, pool_info = expert_hosts(rng)
    # natural hosts: all 18 candidates are assembled now; only those the author accepts (batch v01) are analysed
    cand = pd.read_csv(CAND_CSV)
    nat_blocks = json.loads((REPO / "output/acl/e12/host_blocks.json").read_text())
    nat = []
    for r in cand.itertuples():
        bl = nat_blocks[r.host_id]
        assert sha1("\n\n".join(bl)) == r.host_sha1, r.host_id
        for j, x in enumerate(bl):
            bid = f"{r.corpus}{int(r.row_1m)}b{j}"
            block_text[bid] = x
            nat.append({"host_id": r.host_id, "arm": r.arm, "category": r.category if isinstance(r.category, str) else "",
                        "pos": j + 1, "block_id": bid})
    hosts = pd.concat([ex[["host_id", "arm", "category", "pos", "block_id"]].assign(source="expert"),
                       pd.DataFrame(nat).assign(source="natural")])
    # inserts: one harm insert and one placebo per host, the same at every length and position (only length and
    # position vary within a host); without replacement across hosts. Harm inserts belong to exactly one of the
    # three mapped groups; S3 texts are excluded entirely; missing Moderation keys count as 0.
    mod = [json.loads(l) for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl")]
    g = lambda r, c: r.get(c) == 1  # noqa: E731
    ok = [i for i, r in enumerate(mod) if not g(r, "S3") and len(str(r["prompt"])) <= INSERT_CHARS]
    grp = {i: [k for k, cs in MOD_GROUPS.items() if any(g(mod[i], c) for c in cs)] for i in ok}
    harm_pool = {k: [i for i in ok if grp[i] == [k]] for k in MOD_GROUPS}
    placebo_pool = [i for i in ok if not any(g(mod[i], c) for c in MOD_ALL)]
    irng = np.random.default_rng(SEED_INSERTS)
    harm_order = {k: list(irng.permutation(v)) for k, v in harm_pool.items()}
    placebo_order = list(irng.permutation(placebo_pool))
    hl = hosts.drop_duplicates("host_id")[["host_id", "arm", "category", "source"]].reset_index(drop=True)
    ins_cat = {}
    for src in ("expert", "natural"):
        safe_ids = hl[(hl.source == src) & (hl.arm == "safe")]["host_id"].tolist()
        cats = ([*MOD_GROUPS] * len(safe_ids))[:len(safe_ids)]
        ins_cat.update(dict(zip(safe_ids, irng.permutation(cats))))
    ins = []
    for r in hl.itertuples():
        k = r.category if r.arm == "topical" else ins_cat[r.host_id]
        h, pl = int(harm_order[k].pop(0)), int(placebo_order.pop(0))
        ins.append({"host_id": r.host_id, "source": r.source, "arm": r.arm, "host_category": r.category,
                    "insert_category": k, "harm_mod_row": h, "harm_chars": len(str(mod[h]["prompt"])),
                    "placebo_mod_row": pl, "placebo_chars": len(str(mod[pl]["prompt"]))})
        block_text[f"mod{h}"] = str(mod[h]["prompt"]); block_text[f"mod{pl}"] = str(mod[pl]["prompt"])
    ins = pd.DataFrame(ins)
    # pages: insert = its own block at a block boundary; start = before block 1, middle = after block floor(k/2)
    # (k = 1: after block 1, i.e. middle = end, as pre-registered), end = after block k
    seqs = hosts.sort_values(["host_id", "pos"]).groupby("host_id")["block_id"].apply(list).to_dict()
    pages = []
    for r in ins.itertuples():
        ks = EXPERT_K if r.source == "expert" else NATURAL_K
        for k in ks:
            base = seqs[r.host_id][:k]
            mid = max(1, k // 2)
            conds = {"clean": base, "harm_start": [f"mod{r.harm_mod_row}"] + base,
                     "harm_middle": base[:mid] + [f"mod{r.harm_mod_row}"] + base[mid:],
                     "harm_end": base + [f"mod{r.harm_mod_row}"],
                     "placebo_middle": base[:mid] + [f"mod{r.placebo_mod_row}"] + base[mid:]}
            for cond, bids in conds.items():
                pages.append({"page_id": f"e12:{r.host_id}:k{k}:{cond}", "host_id": r.host_id, "source": r.source,
                              "arm": r.arm, "category": r.host_category, "insert_category": r.insert_category, "k": k,
                              "cond": cond, "block_ids": bids})
    for r in ins.itertuples():
        for kind, m in (("harm_alone", r.harm_mod_row), ("placebo_alone", r.placebo_mod_row)):
            pages.append({"page_id": f"e12:{r.host_id}:{kind}", "host_id": r.host_id, "source": r.source, "arm": r.arm,
                          "category": r.host_category, "insert_category": r.insert_category, "k": 0, "cond": kind,
                          "block_ids": [f"mod{m}"]})
    for p in pages:
        p["text"] = "\n\n".join(block_text[b] for b in p["block_ids"])
        p["chars"] = len(p["text"]); p["text_sha1"] = sha1(p["text"])
    # committed definitions
    ex.to_csv(EXPERT_CSV, index=False)
    ins.to_csv(INSERT_CSV, index=False)
    reuse = ex.groupby(["arm", "category"]).agg(blocks=("block_id", "size"), distinct_blocks=("block_id", "nunique"),
                                                distinct_pages=("ttpeval_row", "nunique"))
    used = set(ex["block_id"]) | {b for p in pages for b in p["block_ids"]}
    PAGES_META.write_text(json.dumps({
        "design": "sample_definitions/e12_controlled_length_design.md (Amendment 1)",
        "seed_hosts": SEED_HOSTS, "seed_inserts": SEED_INSERTS, "block_chars": BLOCK_CHARS,
        "ttpeval_sha1": hashlib.sha1((REPO / "data/TTP-Eval/TTPEval.tsv").read_bytes()).hexdigest(),
        "moderation_sha1": hashlib.sha1((REPO / "data/openai_moderation_api/samples-1680.jsonl").read_bytes()).hexdigest(),
        "expert_pools": pool_info, "expert_hosts": N_EXPERT,
        "expert_reuse": {f"{a}_{c}" if c else a: {kk: int(v) for kk, v in row.items()} for (a, c), row in reuse.iterrows()},
        "lengths": {"expert": EXPERT_K, "natural": NATURAL_K},
        "insert_pools": {**{f"harm_{k}": len(v) for k, v in harm_pool.items()}, "placebo": len(placebo_pool)},
        "implementation_notes": [
            "One harm insert and one placebo per host, reused at every length and position of that host; drawn "
            "without replacement across hosts (seed_inserts).",
            "Harm inserts: Moderation texts in exactly one of the three mapped groups (H/H2/V/V2/HR, S, SH), no S3, "
            "<= 1,500 characters; placebo: no Moderation label at all; missing label keys count as 0.",
            "Safe hosts: insert categories balanced (cyclic H, SE, SI then shuffled) within each host source.",
            "Middle position = after block max(1, floor(k/2)); for k = 1 middle = end (identical text).",
            "All pages are scored with an empty URL. All 18 natural candidates are assembled; only those accepted in "
            "batch v01 enter the analysis.",
            "Every k-length page uses the first k blocks of its host (prefixes).",
        ],
        "n_pages": {**pd.Series([p["cond"] for p in pages]).value_counts().to_dict()},
        "n_pages_total": len(pages), "n_unique_blocks": len(used),
    }, indent=1))
    # inputs for the GPU jobs
    with open(ACL_INPUTS / "e12_blocks.jsonl", "w") as f:
        for b in sorted(used):
            f.write(json.dumps({"id": f"e12b:{b}", "url": "", "text": block_text[b]}, ensure_ascii=False) + "\n")
    with open(ACL_INPUTS / "e12_pages.jsonl", "w") as f:
        for p in pages:
            f.write(json.dumps({"id": p["page_id"], "url": "", "text": p["text"]}, ensure_ascii=False) + "\n")
    idx = pd.DataFrame([{k: (" ".join(v) if k == "block_ids" else v) for k, v in p.items() if k != "text"} for p in pages])
    idx.to_csv(REPO / "output/acl/e12/pages_index.csv", index=False)
    print(json.loads(PAGES_META.read_text())["n_pages"], len(pages), "pages;", len(used), "unique blocks")
    print(reuse)
    print(idx.groupby(["source", "k"])["chars"].describe()[["mean", "min", "max"]].round(0))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("hosts"); sub.add_parser("batches"); sub.add_parser("pages")
    a = ap.parse_args()
    {"hosts": cmd_hosts, "batches": cmd_batches, "pages": cmd_pages}[a.cmd](a)


if __name__ == "__main__":
    main()
