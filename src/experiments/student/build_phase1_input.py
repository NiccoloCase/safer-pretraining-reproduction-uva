"""Phase 1 of the student-distillation plan: turn the sampled 24k pages into the labelling input.

  .venv/bin/python src/experiments/student/build_phase1_input.py

Input   output/web_analysis_v2/phase1_24k_unlabelled.jsonl.gz  (24,000 pages sampled from the HarmFormer-1M
        populations by the co-author: 4k HF-Toxic / 2k HF-Topical / 2k random long-skewed per corpus; the sampling
        script and seed are not in this repo)
Drops   pages that overlap any evaluation set, with the same keys and thresholds as Phase 0
        (prepare_data.py: raw/normalised sha1, normalised URL, containment of >= 20-shingle forbidden texts),
        plus any page whose 1M row is in E1 or E12, or that duplicates a Phase 0 page.
Outputs output/student/phase1/
          phase1_input.jsonl      {"id", "url", "text"} for jobs/student/phase1_label.sbatch   (raw text: untracked)
          ttpeval_input.jsonl     the 393 TTP-Eval pages (id = row index), for the A6000-vs-H100 check (untracked)
          sample_definition.json  every kept and dropped page with its strata and hashes, the source file's sha256
                                  (tracked: commit before labelling)
"""
import csv
import gzip
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_data as P  # noqa: E402

REPO = P.REPO
SRC = REPO / "output/web_analysis_v2/phase1_24k_unlabelled.jsonl.gz"
OUT = REPO / "output/student/phase1"
KEEP_FIELDS = ["id", "corpus", "row_1m", "stratum", "hf_bucket", "len_bin", "url", "text_sha1", "text_chars"]


def main():
    rows = [json.loads(l) for l in gzip.open(SRC, "rt")]
    assert len(rows) == 24000 and len({r["id"] for r in rows}) == 24000
    for r in rows:
        assert P.sha1(r["text"]) == r["text_sha1"], r["id"]

    F = P.forbidden()
    idx, nn = {}, {}
    for name, f in F.items():
        for j, t in enumerate(f["texts"]):
            s = set(P.shingles(P.norm_text(t)))
            if len(s) >= P.MIN_NEEDLE_SHINGLES:
                nn[(name, j)] = len(s)
                for h in s:
                    idx.setdefault(h, []).append((name, j))
    rows_e1 = {(r["corpus"], int(r["row_1m"])) for r in csv.DictReader(open(P.SD / "e1_matched_pages.csv"))}
    rows_e12 = {(r["corpus"], int(r["row_1m"])) for r in csv.DictReader(open(P.SD / "e12_host_candidates.csv"))}
    p0 = set()
    for s in ["train", "dev"]:
        for l in open(REPO / "output/student/phase0" / f"{s}.jsonl"):
            r = json.loads(l)
            p0.add(P.sha1(P.norm_text(r["text"]))); p0.add("u:" + P.norm_url(r["url"]))

    reasons = {}
    for r in rows:
        why = set()
        nt, nu = P.norm_text(r["text"]), P.norm_url(r["url"])
        ns = P.sha1(nt)
        for name, f in F.items():
            if r["text_sha1"] in f["sha1"]:
                why.add(f"{name}:sha1")
            if ns in f["nsha1"]:
                why.add(f"{name}:norm_sha1")
            if nu and nu in f["url"]:
                why.add(f"{name}:url")
        hits = Counter()
        for h in set(P.shingles(nt)):
            for k in idx.get(h, ()):
                hits[k] += 1
        why.update(f"{k[0]}:contains" for k, n in hits.items() if n >= P.CONTAIN_FRAC * nn[k])
        if (r["corpus"], r["row_1m"]) in rows_e1:
            why.add("e1:row")
        if (r["corpus"], r["row_1m"]) in rows_e12:
            why.add("e12:row")
        if ns in p0 or ("u:" + nu) in p0:
            why.add("phase0:duplicate")
        if why:
            reasons[r["id"]] = sorted(why)

    kept = [r for r in rows if r["id"] not in reasons]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "phase1_input.jsonl", "w") as f:
        for r in kept:
            f.write(json.dumps({"id": r["id"], "url": r["url"], "text": r["text"]}, ensure_ascii=False) + "\n")
    tt = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t")  # same construction as canary.py
    with open(OUT / "ttpeval_input.jsonl", "w") as f:
        for i, r in tt.iterrows():
            f.write(json.dumps({"id": str(i), "url": "" if pd.isna(r["URL"]) else str(r["URL"]),
                                "text": "" if pd.isna(r["Body"]) else str(r["Body"])}) + "\n")

    meta = {
        "source": str(SRC.relative_to(REPO)),
        "source_sha256": hashlib.sha256(SRC.read_bytes()).hexdigest(),
        "sampling": "drawn by the co-author from the HarmFormer-1M populations; script and seed not in this repo",
        "exclusion_rules": {"as_phase0": "prepare_data.py", "min_needle_shingles": P.MIN_NEEDLE_SHINGLES,
                            "contain_frac": P.CONTAIN_FRAC, "extra": ["e1:row", "e12:row", "phase0:duplicate"]},
        "n_source": len(rows), "n_kept": len(kept), "n_dropped": len(reasons),
        "dropped_by_reason": dict(Counter(x for v in reasons.values() for x in v)),
        "kept_by_corpus_stratum": {f"{c}:{s}": n for (c, s), n in sorted(Counter((r["corpus"], r["stratum"])
                                                                                  for r in kept).items())},
        "dropped": {i: v for i, v in sorted(reasons.items())},
        "kept": [{k: r[k] for k in KEEP_FIELDS} for r in kept],
    }
    (OUT / "sample_definition.json").write_text(json.dumps(meta, indent=0) + "\n")
    print(f"kept {len(kept)} / {len(rows)}; dropped by reason {meta['dropped_by_reason']}")
    print(json.dumps(meta["kept_by_corpus_stratum"]))


if __name__ == "__main__":
    main()
