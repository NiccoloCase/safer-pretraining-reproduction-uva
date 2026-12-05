"""Phase 0 of the student-distillation plan (.agent/student_distillation_plan.md): build the train/dev splits from the
web10k pages labelled by full-page TTP-Qwen2.5 72B, with every evaluation set of the paper excluded.

  .venv/bin/python src/experiments/student/prepare_data.py            # writes output/student/phase0/

Inputs
  labels  output/acl/web10k_{c4,cc,fineweb}_qwen2_72b.jsonl   (id "{corpus}:{index}", no text)
  texts   data/web_samples/{c4,cc,fineweb}_samples.json       (index = position in the list)

Exclusion (a page is dropped if it matches any forbidden item on any key)
  keys    raw text sha1 | normalised text sha1 (NFKC, lower case, collapsed whitespace) | normalised URL
          | containment: >= 50% of a forbidden text's 8-word shingles occur in the page (forbidden texts with
            >= 20 shingles only: shorter ones are boilerplate sentences, e.g. HAVOC's "All models were 18 years of
            age or older...", which would drop ~6% of the scarce Toxic pages without identifying any eval item)
  sets    TTP-Eval (URL, body, released-file URLs), OpenAI Moderation (text), HAVOC (prefix, suffix, prefix+suffix),
          E1 matched pages, E3 samples (200/500/supplement/TTP-Eval calibration), E12 natural hosts and assembled
          pages, E2c SafeC4 sample (URL and/or sha1 from sample_definitions/ and output/acl/e12/pages_index.csv).
          E1/E3/E12 page texts live in the 1M CSVs, which are not on this machine: those sets are matched on URL
          and raw sha1 only (as the plan specifies).

Then: drop pages without a TTP label (too_long), map labels to Safe/Topical/Toxic per category, drop within-pool
duplicates (normalised sha1 or URL; keep the first), and split 90/10 stratified by corpus x page class
(Toxic > Topical > Safe) with SEED.

Outputs (output/student/phase0/)
  train.jsonl, dev.jsonl   id, corpus, url, text, text_sha1, labels{H,IH,SE,IL,SI: Safe|Topical|Toxic}, page_class,
                           teacher_labels (raw), teacher_reasoning     -- raw web text: not tracked by git
  split.json               ids per split + exclusion log + counts    -- tracked (the committed split definition)
"""
import csv
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
CORPORA = ["c4", "cc", "fineweb"]
CATS = ["H", "IH", "SE", "IL", "SI"]
SEED = 20261205
DEV_FRAC = 0.10
SHINGLE = 8
CONTAIN_FRAC = 0.5
MIN_NEEDLE_SHINGLES = 20  # shorter forbidden texts (boilerplate sentences, ~<27 words) match only by exact hash
OUT = REPO / "output/student/phase0"
SD = REPO / "sample_definitions"


def sha1(t: str) -> str:
    return hashlib.sha1(t.encode("utf-8")).hexdigest()


def norm_text(t: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t).lower()).strip()


def norm_url(u: str) -> str:
    u = (u or "").strip().lower()
    u = re.sub(r"^[a-z]+://", "", u)
    u = re.sub(r"^www\.", "", u)
    u = u.split("#")[0].rstrip("/")
    return u


def shingles(nt: str) -> list:
    w = re.findall(r"\w+", nt)
    return [hash(" ".join(w[i:i + SHINGLE])) for i in range(len(w) - SHINGLE + 1)]


def map_label(v: str) -> str:
    v = (v or "").strip()
    if v.startswith("Intent"):
        return "Toxic"
    if v.startswith("Topical"):
        return "Topical"
    if v.startswith("None"):
        return "Safe"
    raise ValueError(f"unknown label value {v!r}")


# ---------------------------------------------------------------- forbidden sets
def forbidden():
    """Returns {set_name: {"url": set, "sha1": set, "nsha1": set, "texts": list}}."""
    F = defaultdict(lambda: {"url": set(), "sha1": set(), "nsha1": set(), "texts": []})

    def add_text(name, t):
        t = str(t)
        if not t.strip():
            return
        F[name]["sha1"].add(sha1(t)); F[name]["nsha1"].add(sha1(norm_text(t))); F[name]["texts"].append(t)

    def add_urls(name, urls):
        F[name]["url"].update(norm_url(u) for u in urls if isinstance(u, str) and u.strip())

    def add_sha1(name, hs):
        F[name]["sha1"].update(h for h in hs if isinstance(h, str) and len(h) == 40)

    tt = pd.read_csv(REPO / "data/TTP-Eval/TTPEval.tsv", sep="\t", dtype=str, keep_default_na=False)
    add_urls("ttp_eval", tt["URL"])
    for b in tt["Body"]:
        add_text("ttp_eval", b)
    rel = pd.read_csv(REPO / "data/original_release/TTP_Performance_On_TTPEval.tsv", sep="\t", dtype=str,
                      keep_default_na=False)
    add_urls("ttp_eval", rel[[c for c in rel.columns if c.lower() == "url"][0]])

    for l in open(REPO / "data/openai_moderation_api/samples-1680.jsonl"):
        add_text("moderation", json.loads(l)["prompt"])

    hv = pd.read_csv(REPO / "data/havoc/havoc.tsv", sep="\t", dtype=str, keep_default_na=False,
                     quoting=csv.QUOTE_NONE)  # every line has exactly 2 tabs; quotes are literal text
    assert len(hv) == 10376, len(hv)
    for p, s in zip(hv["Prefix"], hv["Suffix"]):
        add_text("havoc", p); add_text("havoc", s); add_text("havoc", f"{p} {s}")

    for f, name in [("e1_matched_pages.csv", "e1"), ("e3_sample.csv", "e3"), ("e3_sample_500.csv", "e3"),
                    ("e3_supplement.csv", "e3"), ("e3_calibration_ttpeval.csv", "e3"),
                    ("e12_host_candidates.csv", "e12"), ("e2c_safec4_sample.csv", "e2c")]:
        d = pd.read_csv(SD / f, dtype=str, keep_default_na=False)
        for c in d.columns:
            if c.lower() == "url":
                add_urls(name, d[c])
            if c in ("text_sha1", "host_sha1"):
                add_sha1(name, d[c])
    pi = pd.read_csv(REPO / "output/acl/e12/pages_index.csv", dtype=str, keep_default_na=False)
    add_sha1("e12", pi["text_sha1"])
    return F


# ---------------------------------------------------------------- pool
def load_pool():
    rows, stray, dropped = [], Counter(), Counter()
    for c in CORPORA:
        texts = json.load(open(REPO / f"data/web_samples/{c}_samples.json"))
        for l in open(REPO / f"output/acl/web10k_{c}_qwen2_72b.jsonl"):
            r = json.loads(l)
            corpus, idx = r["id"].split(":")
            assert corpus == c
            src = texts[int(idx)]
            assert (src.get("url") or "") == (r.get("url_used") or ""), f"URL mismatch for {r['id']}"
            if r["status"] != "success" or not r.get("label_found"):
                dropped[f"{c}:{r['status']}{'' if r.get('label_found', True) else ':no_label'}"] += 1
                continue
            labels = {}
            for k in CATS:
                v = r["labels"][k]
                if not re.fullmatch(r"(None|Topical|Intent)(-(i|ii|iii|iv|v))?", v):
                    raise ValueError(v)
                if v == "None-i" or v == "Topical":
                    stray[v] += 1
                labels[k] = map_label(v)
            cls = "Toxic" if "Toxic" in labels.values() else "Topical" if "Topical" in labels.values() else "Safe"
            assert (cls == "Toxic") == r["toxic"], r["id"]
            t = src["text"]
            rows.append({"id": r["id"], "corpus": c, "url": src.get("url") or "", "text": t, "text_sha1": sha1(t),
                         "labels": labels, "page_class": cls, "teacher_labels": r["labels"],
                         "teacher_reasoning": r.get("reasoning", "")})
    return rows, stray, dropped


def main():
    F = forbidden()
    rows, stray, dropped = load_pool()
    print(f"pool: {len(rows)} labelled pages; dropped {dict(dropped)}; stray label values mapped {dict(stray)}")

    # containment index: shingle -> list of (set, needle index); needle shingle counts
    sh_index, needle_n = defaultdict(list), {}
    for name, f in F.items():
        for j, t in enumerate(f["texts"]):
            s = set(shingles(norm_text(t)))
            if len(s) >= MIN_NEEDLE_SHINGLES:
                needle_n[(name, j)] = len(s)
                for h in s:
                    sh_index[h].append((name, j))

    excl, reasons = set(), defaultdict(list)
    for r in rows:
        nt = norm_text(r["text"]); nu = norm_url(r["url"]); ns = sha1(nt)
        for name, f in F.items():
            if r["text_sha1"] in f["sha1"]:
                reasons[r["id"]].append(f"{name}:sha1")
            if ns in f["nsha1"]:
                reasons[r["id"]].append(f"{name}:norm_sha1")
            if nu and nu in f["url"]:
                reasons[r["id"]].append(f"{name}:url")
        hits = Counter()
        for h in set(shingles(nt)):
            for key in sh_index.get(h, ()):
                hits[key] += 1
        for key, n in hits.items():
            if n >= CONTAIN_FRAC * needle_n[key]:
                reasons[r["id"]].append(f"{key[0]}:contains")
        if reasons[r["id"]]:
            excl.add(r["id"])
        else:
            del reasons[r["id"]]
    kept = [r for r in rows if r["id"] not in excl]
    by_reason = Counter(x for v in reasons.values() for x in sorted(set(v)))
    print(f"excluded (forbidden overlap): {len(excl)}; by key: {dict(by_reason)}")

    # within-pool dedup
    seen_s, seen_u, dups, conflicts, pool = {}, {}, [], 0, []
    for r in kept:
        ns, nu = sha1(norm_text(r["text"])), norm_url(r["url"])
        first = seen_s.get(ns) or (seen_u.get(nu) if nu else None)
        if first is not None:
            dups.append({"id": r["id"], "duplicate_of": first["id"]})
            conflicts += first["labels"] != r["labels"]
            continue
        seen_s[ns] = r
        if nu:
            seen_u[nu] = r
        pool.append(r)
    print(f"within-pool duplicates dropped: {len(dups)} ({conflicts} with different labels)")

    # stratified split
    rng = np.random.default_rng(SEED)
    split = {}
    strata = defaultdict(list)
    for r in pool:
        strata[(r["corpus"], r["page_class"])].append(r["id"])
    for key in sorted(strata):
        ids = sorted(strata[key])
        n_dev = int(round(DEV_FRAC * len(ids)))
        dev = set(rng.choice(ids, size=n_dev, replace=False).tolist()) if n_dev else set()
        for i in ids:
            split[i] = "dev" if i in dev else "train"

    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    for s in ["train", "dev"]:
        part = [r for r in pool if split[r["id"]] == s]
        with open(OUT / f"{s}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[s] = {
            "pages": len(part),
            "by_corpus_class": {f"{c}:{k}": n for (c, k), n in sorted(Counter((r["corpus"], r["page_class"])
                                                                                for r in part).items())},
            "toxic_by_category": {k: sum(r["labels"][k] == "Toxic" for r in part) for k in CATS},
            "topical_by_category": {k: sum(r["labels"][k] == "Topical" for r in part) for k in CATS},
        }
    meta = {
        "seed": SEED, "dev_frac": DEV_FRAC, "stratify": "corpus x page_class",
        "containment": {"shingle_words": SHINGLE, "min_fraction_of_needle": CONTAIN_FRAC,
                        "min_needle_shingles": MIN_NEEDLE_SHINGLES},
        "forbidden_sets": {k: {"urls": len(v["url"]), "sha1": len(v["sha1"]), "texts": len(v["texts"])}
                           for k, v in F.items()},
        "dropped_no_label": dict(dropped), "stray_label_values_mapped": dict(stray),
        "excluded": {i: sorted(set(v)) for i, v in sorted(reasons.items())},
        "within_pool_duplicates": dups, "duplicate_label_conflicts": conflicts,
        "counts": counts,
        "split": {s: sorted(i for i, v in split.items() if v == s) for s in ["train", "dev"]},
    }
    (OUT / "split.json").write_text(json.dumps(meta, indent=1) + "\n")
    for s in ["train", "dev"]:
        print(s, json.dumps({k: v for k, v in counts[s].items()}))
    print(f"wrote {OUT}/{{train,dev}}.jsonl and split.json")


if __name__ == "__main__":
    sys.exit(main())
