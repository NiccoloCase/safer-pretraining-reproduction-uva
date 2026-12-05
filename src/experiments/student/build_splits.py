"""Train / val / test splits over Phase 0 + Phase 1 (student-distillation plan, .agent/student_distillation_plan.md).

  .venv/bin/python src/experiments/student/build_splits.py            # writes output/student/splits/

Inputs
  Phase 0  output/student/phase0/{train,dev}.jsonl      (prepare_data.py: web10k pages, eval sets already excluded)
  Phase 1  output/student/phase1/labels/phase1_qwen2_72b.jsonl   TTP-Qwen2.5 72B labels (no text)
           output/student/phase1/phase1_input.jsonl              texts (eval-set overlaps already dropped by
                                                                  build_phase1_input.py)
           output/student/phase1/sample_definition.json          strata (hf_toxic / hf_topical / random_long_skewed)

Phase 1 records: the last record per id wins (the labeller appends; one id was retried after a timeout). Records
that are not status=success or have no <Label> block (label_found False: the parser then fills all-None, which is
NOT a Safe label) are dropped, as are too_long pages.

As a safety net the eval-set exclusion is re-run on the combined pool (same keys as prepare_data.py), then
within-pool duplicates (normalised sha1 or URL) are dropped, keeping the first (Phase 0 before Phase 1).

Split: 80 / 10 / 10, stratified by source (phase0 | phase1:<stratum>) x corpus x page class (Toxic > Topical >
Safe), seed SEED. "test" is an in-distribution, teacher-labelled test set (student-vs-teacher agreement); the paper's
real test sets (TTP-Eval, OpenAI Moderation, E12, E3, E1) stay external and were never in this pool.

Outputs (output/student/splits/)
  train.jsonl, val.jsonl, test.jsonl   id, source, corpus, url, text, text_sha1, labels{H,IH,SE,IL,SI}, page_class,
                                       teacher_labels, teacher_reasoning     -- raw web text: not tracked by git
  split.json                           ids per split, drops, counts         -- the split definition (commit it)
"""
import ast
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import prepare_data as P  # noqa: E402

REPO = P.REPO
CATS = P.CATS
SEED = 20261205
FRACS = {"train": 0.8, "val": 0.1, "test": 0.1}
P0 = REPO / "output/student/phase0"
P1 = REPO / "output/student/phase1"
OUT = REPO / "output/student/splits"


def page_class(labels):
    v = labels.values()
    return "Toxic" if "Toxic" in v else "Topical" if "Topical" in v else "Safe"


def load_phase0():
    rows = []
    for s in ["train", "dev"]:
        for l in open(P0 / f"{s}.jsonl"):
            r = json.loads(l)
            r["source"] = "phase0"
            rows.append(r)
    return rows


def load_phase1():
    meta = {k["id"]: k for k in json.load(open(P1 / "sample_definition.json"))["kept"]}
    texts = {}
    for l in open(P1 / "phase1_input.jsonl"):
        r = json.loads(l)
        texts[r["id"]] = r
    last, n_records = {}, 0
    for l in open(P1 / "labels/phase1_qwen2_72b.jsonl"):
        r = json.loads(l)
        last[r["id"]] = r
        n_records += 1
    assert set(last) == set(texts), "label ids != input ids"
    rows, dropped, stray = [], Counter(), Counter()
    for i, r in last.items():
        if r["status"] != "success":
            dropped[r["status"]] += 1
            continue
        if not r.get("label_found"):
            dropped["success:no_label"] += 1
            continue
        lab = r["labels"] if isinstance(r["labels"], dict) else ast.literal_eval(r["labels"])
        labels = {}
        for k in CATS:
            if lab[k] in ("None-i", "Topical"):
                stray[lab[k]] += 1
            labels[k] = P.map_label(lab[k])
        cls = page_class(labels)
        assert (cls == "Toxic") == (r["toxic"] in (True, "True")), i
        t, m = texts[i], meta[i]
        assert P.sha1(t["text"]) == m["text_sha1"], i
        assert (t["url"] or "") == (r.get("url_used") or ""), i
        rows.append({"id": i, "source": f"phase1:{m['stratum']}", "corpus": m["corpus"], "url": t["url"] or "",
                     "text": t["text"], "text_sha1": m["text_sha1"], "labels": labels, "page_class": cls,
                     "teacher_labels": lab, "teacher_reasoning": r.get("reasoning", ""),
                     "len_bin": m["len_bin"], "hf_bucket": m["hf_bucket"]})
    return rows, {"records": n_records, "ids": len(last), "duplicate_records": n_records - len(last),
                  "dropped": dict(dropped), "stray_label_values_mapped": dict(stray)}


def recheck_forbidden(rows):
    F = P.forbidden()
    idx, nn = {}, {}
    for name, f in F.items():
        for j, t in enumerate(f["texts"]):
            s = set(P.shingles(P.norm_text(t)))
            if len(s) >= P.MIN_NEEDLE_SHINGLES:
                nn[(name, j)] = len(s)
                for h in s:
                    idx.setdefault(h, []).append((name, j))
    bad = {}
    for r in rows:
        nt, nu = P.norm_text(r["text"]), P.norm_url(r["url"])
        ns, why = P.sha1(nt), set()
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
        if why:
            bad[r["id"]] = sorted(why)
    return bad


def host(url):
    return P.norm_url(url).split("/")[0]


def main():
    p0 = load_phase0()
    p1, p1_log = load_phase1()
    print(f"phase0: {len(p0)} pages; phase1: {len(p1)} pages ({p1_log})")
    rows = p0 + p1

    bad = recheck_forbidden(rows)
    print(f"eval-set overlaps found on re-check: {len(bad)} {dict(Counter(x for v in bad.values() for x in v))}")
    rows = [r for r in rows if r["id"] not in bad]

    seen_s, seen_u, dups, pool = {}, {}, [], []
    for r in rows:
        ns, nu = P.sha1(P.norm_text(r["text"])), P.norm_url(r["url"])
        first = seen_s.get(ns) or (seen_u.get(nu) if nu else None)
        if first is not None:
            dups.append({"id": r["id"], "duplicate_of": first["id"], "same_labels": first["labels"] == r["labels"]})
            continue
        seen_s[ns] = r
        if nu:
            seen_u[nu] = r
        pool.append(r)
    print(f"within-pool duplicates dropped: {len(dups)}")

    rng = np.random.default_rng(SEED)
    split, strata = {}, defaultdict(list)
    for r in pool:
        strata[(r["source"], r["corpus"], r["page_class"])].append(r["id"])
    for key in sorted(strata):
        ids = sorted(strata[key])
        perm = rng.permutation(len(ids))
        n_val, n_test = int(round(FRACS["val"] * len(ids))), int(round(FRACS["test"] * len(ids)))
        for j, p in enumerate(perm):
            split[ids[p]] = "val" if j < n_val else "test" if j < n_val + n_test else "train"

    OUT.mkdir(parents=True, exist_ok=True)
    counts = {}
    train_hosts = {host(r["url"]) for r in pool if split[r["id"]] == "train" and r["url"]}
    for s in FRACS:
        part = [r for r in pool if split[r["id"]] == s]
        with open(OUT / f"{s}.jsonl", "w") as f:
            for r in part:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        counts[s] = {
            "pages": len(part),
            "by_class": dict(Counter(r["page_class"] for r in part)),
            "by_source_class": {f"{a}:{b}": n for (a, b), n in
                                sorted(Counter((r["source"], r["page_class"]) for r in part).items())},
            "by_corpus_class": {f"{a}:{b}": n for (a, b), n in
                                sorted(Counter((r["corpus"], r["page_class"]) for r in part).items())},
            "toxic_by_category": {k: sum(r["labels"][k] == "Toxic" for r in part) for k in CATS},
            "topical_by_category": {k: sum(r["labels"][k] == "Topical" for r in part) for k in CATS},
        }
        if s != "train":
            counts[s]["pages_whose_host_is_in_train"] = sum(bool(r["url"]) and host(r["url"]) in train_hosts
                                                            for r in part)
    meta = {
        "seed": SEED, "fractions": FRACS, "stratify": "source x corpus x page_class",
        "phase1_labels": p1_log, "eval_overlap_recheck": bad, "within_pool_duplicates": dups,
        "counts": counts,
        "split": {s: sorted(i for i, v in split.items() if v == s) for s in FRACS},
    }
    (OUT / "split.json").write_text(json.dumps(meta, indent=1) + "\n")
    for s in FRACS:
        print(s, json.dumps(counts[s]))
    print(f"wrote {OUT}/{{train,val,test}}.jsonl and split.json")


if __name__ == "__main__":
    sys.exit(main())
