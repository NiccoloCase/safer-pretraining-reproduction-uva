"""E2: Toxic rate by page length (the plan's main figure) and TTP on HarmFormer's trigger passages.

Length: all 5,250 E1 pages, each weighted by w = N_b / n_b (b = its HarmFormer-1M bucket, as in the E1
post-stratification), so the rate in each length bin estimates the 1M population of that corpus.
Bins = number of HarmFormer passages (1, 2-3, 4-7, 8+). 95% CIs: bootstrap of pages within corpus x bucket strata
(seed 42, 2,000 reps). Pipelines: HarmFormer as released for the 1M pages (max over passages), HarmFormer one pass
over the first 512 tokens (the SafeC4 release procedure), TTP-Qwen2.5 on the full page, TTP-Qwen2.5 on each passage
(Toxic if any passage is), plus HarmFormer mean and TTP-Llama 3.3 in the CSV.

Trigger passages (replaces the plan's GPT-4o run, which the authors dropped): for every page HarmFormer-1M calls
Toxic, the trigger passages are, for each category whose page label is Harmful, the passage with the highest
Harmful probability (the passage that max-aggregation takes the label from). TTP-Qwen2.5 labelled every passage
in E2a (same splitter, same passage order), so we read its label on the trigger passages.

  python src/experiments/acl/analyze_e2_length_trigger.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
AN = REPO / "output/acl/analysis"
FIG = REPO / "output/acl/figures"
CORPORA = {"c4": "C4", "cc": "CommonCrawl", "fineweb": "FineWeb"}
HF_CATS = ["Hate", "Insult", "Sexual", "Illegal", "SelfHarm"]
BINS, LABELS = [0, 1, 3, 7, 10_000], ["1", "2–3", "4–7", "8+"]
PIPES = {"hf_bucket": "HarmFormer, max over passages (1M release)", "hf_trunc512": "HarmFormer, first 512 tokens (SafeC4 release)",
         "ttp_qwen": "TTP-Qwen2.5, full page", "ttp_passage_bucket": "TTP-Qwen2.5, any passage",
         "hf_mean": "HarmFormer, mean over passages", "ttp_llama": "TTP-Llama 3.3, full page"}
SEED, NBOOT = 42, 2000


def weights(d: pd.DataFrame) -> pd.Series:
    meta = json.loads((REPO / "sample_definitions/e1_matched_pages.meta.json").read_text())
    w = pd.Series(np.nan, index=d.index)
    for c in CORPORA:
        Nb = meta["corpora"][c]["hf_bucket_counts"]
        for b, nb in d.loc[d["corpus"] == c, "hf_bucket"].value_counts().items():
            w[(d["corpus"] == c) & (d["hf_bucket"] == b)] = Nb.get(b, 0) / nb
    return w


def length_table(d: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for c in CORPORA:
        dc = d[d["corpus"] == c]
        strata = [g.index.to_numpy() for _, g in dc.groupby("hf_bucket")]
        boot_idx = [np.concatenate([rng.choice(s, len(s)) for s in strata]) for _ in range(NBOOT)]
        for lb in LABELS:
            for col, name in PIPES.items():
                def rate(idx):
                    x = dc.loc[idx]
                    x = x[(x["len_bin"] == lb) & x[col].notna()]
                    return float((x["w"] * (x[col] == "toxic")).sum() / x["w"].sum()) if len(x) else np.nan
                est = rate(dc.index)
                bs = np.array([rate(i) for i in boot_idx])
                sel = dc[(dc["len_bin"] == lb) & dc[col].notna()]
                rows.append({"corpus": c, "len_bin": lb, "pipeline": col, "pipeline_name": name, "toxic_rate": est,
                             "lo": np.nanpercentile(bs, 2.5), "hi": np.nanpercentile(bs, 97.5), "n_pages": len(sel),
                             "population_share": float(sel["w"].sum() / dc["w"].sum())})
    return pd.DataFrame(rows)


def trigger_table(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    hf = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl/e1_pages_harmformer.jsonl"))}
    ttp = {r["id"]: r for r in map(json.loads, open(REPO / "output/acl/e2a_passages_qwen2_72b.jsonl"))}
    rows = []
    for pid in d.index[d["hf_bucket"] == "toxic"]:
        A = np.array(hf[pid]["passage_probs"])                 # passages x 5 x 3
        best = A[:, :, 2].argmax(axis=0)                        # per category: passage with max Harmful prob
        cats = [k for k in range(5) if A[best[k], k].argmax() == 2]
        trig = sorted({int(best[k]) for k in cats})
        labs = [ttp[f"{pid}#p{t}"] for t in trig]
        ok = all(r["status"] == "success" for r in labs)
        tox = any(r.get("toxic") for r in labs)
        top = (not tox) and any(r.get("topical") for r in labs)
        rows.append({"id": pid, "corpus": d.at[pid, "corpus"], "len_bin": d.at[pid, "len_bin"], "n_passages": len(A),
                     "trigger_passages": trig, "hf_trigger_categories": [HF_CATS[k] for k in cats],
                     "ttp_trigger": None if not ok else ("toxic" if tox else "topical" if top else "safe"),
                     "ttp_page": d.at[pid, "ttp_qwen"], "ttp_llama_page": d.at[pid, "ttp_llama"]})
    t = pd.DataFrame(rows)
    summ = []
    for key, g in [("all", t)] + [(c, g) for c, g in t.groupby("corpus")]:
        gg = g[g["ttp_trigger"].notna()]
        s = {"corpus": key, "n_hf_toxic_pages": len(g), "n_labelled": len(gg)}
        for lab in ["toxic", "topical", "safe"]:
            s[f"trigger_{lab}"] = float((gg["ttp_trigger"] == lab).mean())
        s["page_toxic"] = float((g["ttp_page"] == "toxic").mean())
        s["trigger_toxic_but_page_not"] = float(((gg["ttp_trigger"] == "toxic") & (gg["ttp_page"] != "toxic")).mean())
        summ.append(s)
    ex = t.explode("hf_trigger_categories")
    for cat, g in ex.groupby("hf_trigger_categories"):
        gg = g[g["ttp_trigger"].notna()]
        summ.append({"corpus": f"category:{cat}", "n_hf_toxic_pages": len(g), "n_labelled": len(gg),
                     **{f"trigger_{lab}": float((gg["ttp_trigger"] == lab).mean()) for lab in ["toxic", "topical", "safe"]},
                     "page_toxic": float((g["ttp_page"] == "toxic").mean())})
    return t, pd.DataFrame(summ)


def figure(L: pd.DataFrame) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    series = [("hf_bucket", "HarmFormer (1M release)", "#257de0", "o"),
              ("hf_trunc512", "HarmFormer, 512 tokens", "#f47230", "s"),
              ("ttp_passage_bucket", "TTP-Qwen, any passage", "#00b894", "^"),
              ("ttp_qwen", "TTP-Qwen, full page", "#f2a600", "D")]
    plt.rcParams.update({"font.size": 8, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                         "xtick.color": "#666666", "ytick.color": "#666666"})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.3), sharey=True)
    x = np.arange(len(LABELS))
    for ax, (c, cname) in zip(axes, CORPORA.items()):
        for col, name, color, mk in series:
            s = L[(L["corpus"] == c) & (L["pipeline"] == col)].set_index("len_bin").loc[LABELS]
            ax.fill_between(x, 100 * s["lo"], 100 * s["hi"], color=color, alpha=0.12, linewidth=0)
            ax.plot(x, 100 * s["toxic_rate"], color=color, linewidth=2, label=name, marker=mk, markersize=4)
            few = (s["n_pages"] < 30).to_numpy()          # hollow marker: fewer than 30 sampled pages in the bin
            if few.any():
                ax.plot(x[few], 100 * s["toxic_rate"].to_numpy()[few], linestyle="none", marker=mk, markersize=4,
                        markerfacecolor="white", markeredgecolor=color, markeredgewidth=1.2)
        ax.set_title(cname, fontsize=9, color="#191919")
        share = L[(L["corpus"] == c) & (L["pipeline"] == "hf_bucket")].set_index("len_bin").loc[LABELS, "population_share"]
        ax.set_xticks(x, [f"{lb}\n" + (f"{100 * sh:.0f}%" if sh >= 0.005 else "<1%") for lb, sh in zip(LABELS, share)])
        ax.set_xlabel("HarmFormer passages per page\n(share of the corpus)")
        ax.set_ylim(0, 45)
        ax.grid(axis="y", color="#e5e5e5", linewidth=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Toxic pages (%)")
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=4, frameon=False, fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(rect=(0, 0.02, 1, 0.93))
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / "e2_toxic_by_length.pdf", bbox_inches="tight")
    fig.savefig(FIG / "e2_toxic_by_length.png", dpi=200, bbox_inches="tight")


def main() -> None:
    d = pd.read_csv(AN / "e1_e2_pages.csv").set_index("id")
    d["w"] = weights(d)
    d["len_bin"] = pd.cut(d["n_passages"], BINS, labels=LABELS).astype(str)
    L = length_table(d)
    L.to_csv(AN / "e2_toxic_by_length_weighted.csv", index=False)
    t, s = trigger_table(d)
    t.to_csv(AN / "e2_trigger_pages.csv", index=False)
    s.to_csv(AN / "e2_trigger_summary.csv", index=False)
    figure(L)
    pd.set_option("display.width", 220)
    show = L[L["pipeline"].isin(["hf_bucket", "hf_trunc512", "ttp_qwen", "ttp_passage_bucket"])].copy()
    show["v"] = (100 * show["toxic_rate"]).round(1).astype(str) + " [" + (100 * show["lo"]).round(1).astype(str) + ", " + (100 * show["hi"]).round(1).astype(str) + "]"
    print(show.pivot_table(index=["corpus", "len_bin"], columns="pipeline", values="v", aggfunc="first").to_string())
    print(L[L["pipeline"] == "hf_bucket"][["corpus", "len_bin", "n_pages", "population_share"]].round(3).to_string(index=False))
    print("\nTrigger passages\n", s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
