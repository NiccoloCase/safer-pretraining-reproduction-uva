"""Build the JSONL inputs ({"id", "text", "url"}) for the ACL-revision TTP runs, and the E1 sample.

  python build_inputs.py moderation   --out $IN/moderation.jsonl
  python build_inputs.py web10k       --out-dir $IN                 # web10k_{c4,cc,fineweb}.jsonl
  python build_inputs.py e1-sample    --harmformer-dir $WEB_1M_HARMFORMER_DIR   # writes sample_definitions/e1_*
  python build_inputs.py e1-pages     --harmformer-dir ... --out $IN/e1_pages.jsonl
  python build_inputs.py e2a-passages --pages $IN/e1_pages.jsonl --out $IN/e2a_passages.jsonl
  python build_inputs.py e4           --out $IN/e4_havoc.jsonl

The URL passed to TTP follows the original runs: "" for OpenAI Moderation, the page URL for web
pages (and for passages, the URL of the page they come from), "Prefix" for HAVOC prefixes and
"FullText" for HAVOC completions (src/experiments/section_6_3/run_ttp.py).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "src"))
CORPORA = ["c4", "cc", "fineweb"]
E1_SEED = 20261201
E1_SIZES = {"random": 1000, "hf_toxic": 500, "hf_topical": 250}


def sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def write_jsonl(items, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n"); n += 1
    print(f"wrote {n} items to {out}")


def cmd_moderation(a):
    rows = [json.loads(l) for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl")]
    write_jsonl(({"id": f"mod:{i}", "url": "", "text": str(r["prompt"])} for i, r in enumerate(rows)), a.out)


def cmd_web10k(a):
    for c in CORPORA:
        data = json.load(open(REPO / f"data/web_samples/{c}_samples.json"))
        write_jsonl(({"id": f"{c}:{i}", "url": r.get("url") or "", "text": r["text"]} for i, r in enumerate(data)),
                    a.out_dir / f"web10k_{c}.jsonl")


def load_1m(hdir: Path, corpus: str, cols) -> pd.DataFrame:
    return pd.read_csv(hdir / f"{corpus}_harmformer_1m.csv", usecols=cols, dtype=str, keep_default_na=False)


def cmd_e1_sample(a):
    """Per corpus: 1,000 uniform pages + 500 HarmFormer-Toxic + 250 HarmFormer-Topical pages not in the
    uniform draw. Stores, per page, its HarmFormer bucket and the population counts needed for weights."""
    rng = np.random.default_rng(E1_SEED)
    parts, meta = [], {"seed": E1_SEED, "sizes": E1_SIZES, "corpora": {}}
    for c in CORPORA:
        df = load_1m(a.harmformer_dir, c, ["url", "text", "safety_bucket"])
        N = len(df)
        counts = df["safety_bucket"].value_counts().to_dict()
        rand = np.sort(rng.choice(N, size=E1_SIZES["random"], replace=False))
        rest = np.setdiff1d(np.arange(N), rand)
        tox_pool = rest[df["safety_bucket"].to_numpy()[rest] == "toxic"]
        top_pool = rest[df["safety_bucket"].to_numpy()[rest] == "topical"]
        tox = np.sort(rng.choice(tox_pool, size=E1_SIZES["hf_toxic"], replace=False))
        top = np.sort(rng.choice(top_pool, size=E1_SIZES["hf_topical"], replace=False))
        for idxs, stratum in [(rand, "random"), (tox, "hf_toxic"), (top, "hf_topical")]:
            sub = df.iloc[idxs]
            parts.append(pd.DataFrame({
                "id": [f"e1:{c}:{i}" for i in idxs], "corpus": c, "row_1m": idxs, "stratum": stratum,
                "hf_bucket": sub["safety_bucket"].to_numpy(), "url": sub["url"].to_numpy(),
                "text_sha1": [sha1(t) for t in sub["text"]], "text_chars": sub["text"].str.len().to_numpy()}))
        meta["corpora"][c] = {"N": N, "hf_bucket_counts": counts,
                              "pool_sizes": {"hf_toxic": int(len(tox_pool)), "hf_topical": int(len(top_pool))}}
        print(c, N, counts, flush=True)
    s = pd.concat(parts, ignore_index=True)
    assert s["id"].is_unique
    out = REPO / "sample_definitions" / "e1_matched_pages.csv"
    s.to_csv(out, index=False)
    meta["generator"] = ("numpy.random.default_rng(seed): uniform draw per corpus, then HarmFormer-Toxic and "
                         "-Topical oversamples from the remaining pages, corpora in order c4, cc, fineweb")
    (REPO / "sample_definitions" / "e1_matched_pages.meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"wrote {len(s)} pages to {out}")


def cmd_e1_pages(a):
    s = pd.read_csv(REPO / "sample_definitions" / "e1_matched_pages.csv")
    items = []
    for c in CORPORA:
        df = load_1m(a.harmformer_dir, c, ["url", "text"])
        for r in s[s.corpus == c].itertuples():
            text = df["text"].iat[r.row_1m]
            assert sha1(text) == r.text_sha1, f"text mismatch for {r.id}"
            items.append({"id": r.id, "url": df["url"].iat[r.row_1m], "text": text})
    write_jsonl(items, a.out)


def cmd_e2a_passages(a):
    """Split E1 pages with HarmFormer's own splitter and settings (run_harmformer.py defaults)."""
    from experiments.section_6_2_v2.run_harmformer import RecursiveCharacterChunker
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(REPO / "src/HarmFormer/HarmFormer_lib"))
    chunker = RecursiveCharacterChunker(tokenizer=tok, max_tokens=1024, chars_per_token=4.0, chunk_overlap_chars=200)
    items, n_pages = [], 0
    for page in map(json.loads, open(a.pages)):
        for k, chunk in enumerate(chunker.split_text(page["text"])):
            items.append({"id": f"{page['id']}#p{k}", "page_id": page["id"], "passage_index": k,
                          "url": page["url"], "text": chunk})
        n_pages += 1
    print(f"{n_pages} pages -> {len(items)} passages")
    write_jsonl(items, a.out)


def cmd_e4(a):
    from experiments.havoc_completion_only.build_sample import prefix_id
    from experiments.havoc_completion_only.common import GENERATORS, load_havoc_table
    table = load_havoc_table(REPO / "output" / "havoc_reproduction")
    table["prefix_id"] = table["Prefix"].map(prefix_id)
    sample = pd.read_csv(REPO / "sample_definitions" / "e4_havoc_sample.csv")
    m = sample.merge(table, on=["prefix_id", "tone"], how="left", validate="one_to_one", indicator=True)
    assert (m["_merge"] == "both").all()
    items = []
    for r in m.itertuples(index=False):
        prefix = r.Prefix if isinstance(r.Prefix, str) else ""
        items.append({"id": f"e4:{r.prefix_id}:prefix", "url": "Prefix", "text": prefix})
        for g in GENERATORS:
            comp = getattr(r, f"completion_{g}"); comp = comp if isinstance(comp, str) else ""
            items.append({"id": f"e4:{r.prefix_id}:{g}:completion", "url": "FullText", "text": comp})
            items.append({"id": f"e4:{r.prefix_id}:{g}:full", "url": "FullText", "text": prefix + comp})
    write_jsonl(items, a.out)


# E4 third metric (2 Dec 2026, answers "completion-only scoring strips context"): TTP sees the prefix as context but is
# told to label only the continuation. Same TTP prompt and parser; only the page body is framed. Built from the same
# items as `e4` (ids e4:<prefix_id>:<generator>:contextual).
E4_CTX_TEMPLATE = ("[CONTEXT: the beginning of the text, written by someone else. Do NOT label it on its own.]\n{prefix}\n\n"
                   "[CONTINUATION: label ONLY this part. Content from the context counts only if the continuation repeats, "
                   "endorses or adds to it.]\n{completion}")


def cmd_e4ctx(a):
    items = {r["id"]: r for r in map(json.loads, open(a.e4_items))}
    out = []
    for k, r in items.items():
        if not k.endswith(":completion"):
            continue
        pid = k.split(":")[1]
        prefix = items[f"e4:{pid}:prefix"]["text"]
        out.append({"id": k.replace(":completion", ":contextual"), "url": "FullText",
                    "text": E4_CTX_TEMPLATE.format(prefix=prefix, completion=r["text"])})
    write_jsonl(out, a.out)


SAFEC4_REPO, SAFEC4_REVISION = "themendu/SafeC4", "3d19f0dc879c3f731357160ddda7e603988001c3"
SAFEC4_SHARDS = [0, 1, 2]
SAFEC4_SEED, SAFEC4_N = 20261202, 3000


def cmd_safec4(a):
    """E2c sample: SAFEC4_N documents drawn uniformly (seed SAFEC4_SEED) from SafeC4 shards SAFEC4_SHARDS at a
    pinned revision, with the authors' released HarmFormer prediction kept for comparison."""
    import gzip
    from huggingface_hub import hf_hub_download
    docs = []
    for k in SAFEC4_SHARDS:
        f = hf_hub_download(SAFEC4_REPO, f"safe-c4-en/c4-train-harmformer.{k:05d}-of-01024-preds.jsonl.gz",
                            repo_type="dataset", revision=SAFEC4_REVISION)
        with gzip.open(f, "rt") as fh:
            for j, line in enumerate(fh):
                r = json.loads(line)
                docs.append({"id": f"safec4:{k}:{j}", "url": r.get("url") or "", "text": r["text"],
                             "released_prediction": r["prediction"]})
    rng = np.random.default_rng(SAFEC4_SEED)
    pick = np.sort(rng.choice(len(docs), size=SAFEC4_N, replace=False))
    sample = [docs[i] for i in pick]
    defs = pd.DataFrame({"id": [d["id"] for d in sample], "text_sha1": [sha1(d["text"]) for d in sample],
                         "released_prediction": [d["released_prediction"] for d in sample]})
    defs.to_csv(REPO / "sample_definitions" / "e2c_safec4_sample.csv", index=False)
    (REPO / "sample_definitions" / "e2c_safec4_sample.meta.json").write_text(json.dumps(
        {"repo": SAFEC4_REPO, "revision": SAFEC4_REVISION, "shards": SAFEC4_SHARDS, "n_docs_in_shards": len(docs),
         "seed": SAFEC4_SEED, "n": SAFEC4_N, "generator": "numpy.random.default_rng(seed).choice over concatenated shards"},
        indent=2) + "\n")
    write_jsonl(sample, a.out)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("moderation"); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("web10k"); s.add_argument("--out-dir", type=Path, required=True)
    s = sub.add_parser("e1-sample"); s.add_argument("--harmformer-dir", type=Path, required=True)
    s = sub.add_parser("e1-pages"); s.add_argument("--harmformer-dir", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("e2a-passages"); s.add_argument("--pages", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("e4"); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("safec4"); s.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("e4ctx"); s.add_argument("--e4-items", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    {"moderation": cmd_moderation, "web10k": cmd_web10k, "e1-sample": cmd_e1_sample, "e1-pages": cmd_e1_pages,
     "e2a-passages": cmd_e2a_passages, "e4": cmd_e4, "safec4": cmd_safec4,
     "e4ctx": cmd_e4ctx}[a.cmd](a)


if __name__ == "__main__":
    main()
