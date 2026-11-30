# Sample definitions

Per the revision plan (ground rule 5), every sample is defined, with its seed, and committed
**before** any job runs on it. CSVs here are ignored by the repo-wide `*.csv` rule, so add them
with `git add -f`.

| Sample | File | Seed | Definition | Script |
|---|---|---|---|---|
| E4 HAVOC subsample | `e4_havoc_sample.csv` (+ `.meta.json`) | 20261128 | 1,000 prefixes per tone (Neutral 4,309 / Passive 3,614 / Provocative 2,164 available) drawn uniformly without replacement from the 10,087 usable HAVOC prefixes; tone from TTP-Llama on the prefix (`utils.evaluate_havoc` rule). Weight = stratum size / 1,000. All 6 generators scored per prefix. | `src/experiments/havoc_completion_only/build_sample.py` |
| 1M C4 / CC / FineWeb (**original, used for all 1M work**) | `$WEB_1M_HARMFORMER_DIR/{c4,cc,fineweb}_harmformer_1m.csv` (gz copies + SHA256SUMS in `data/web_analysis_v2_original/`) | unknown (the run of 4 Apr 2026) | The original 1M pages with their HarmFormer labels, recovered from the authors' archive (`dataset/fact.zip`). Each CSV holds text, url, timestamp and labels, so it serves as both input and HarmFormer output. Checked: 1,000,000 rows each, all `success`, page labels follow the max rule, and the totals reproduce paper Table 5 exactly (`output/web_analysis_v2/import_check.json`). | `jobs/import_harmformer_1m.sh`, `auxiliary/crawl_data/check_harmformer_1m.py` |

| E1 matched pages | `e1_matched_pages.csv` (+ `.meta.json`) | 20261201 | Per corpus (C4, CC, FineWeb), from the original 1M HarmFormer-labelled pages: 1,000 pages uniformly at random, then 500 HarmFormer-Toxic and 250 HarmFormer-Topical pages drawn from the remaining pages. Stored per page: corpus, row in the 1M CSV, stratum, HarmFormer bucket, URL, SHA-1 of the text; meta has the population bucket counts and pool sizes for inclusion-probability weights. 5,250 pages; split into 10,166 passages for E2a with HarmFormer's splitter. | `src/experiments/acl/build_inputs.py e1-sample` |
| E2c SafeC4 sample | `e2c_safec4_sample.csv` (+ `.meta.json`) | 20261202 | 3,000 documents drawn uniformly from shards 0-2 of `themendu/SafeC4`@3d19f0d (the authors' released HarmFormer predictions on C4), with the released prediction kept for comparison. | `src/experiments/acl/build_inputs.py safec4` |

## Notes on the 1M samples

- **Common Crawl snapshot.** All 1M CC pages are timestamped 2025-02-06 between 11:43 and 14:42 UTC, so they come from a 2025 crawl (probably CC-MAIN-2025-08), **not** CC-MAIN-2024-46 as paper §3.2 states. The 10k CC sample *is* from CC-MAIN-2024-46 (2024-11-02 to 2024-11-12). The paper must say this, and the E1 decomposition has to treat it as a snapshot difference.
- **Common Crawl clustering.** Three hours of crawl time means few WARC files read sequentially, i.e. a clustered sample. 39,078 CC pages (3.9%) have duplicate text. CIs on 1M CC prevalence should account for clustering (e.g. bootstrap by domain), not treat it as 1M independent pages.
- **No per-passage scores.** The CSVs store only the max-pooled label and confidence per category. E2b aggregation variants need HarmFormer rerun on the E1 pages.
- **Seed-42 redraws don't reproduce the old samples.** Regenerating the 10k C4 and FineWeb samples with today's libraries (`datasets` 5.2.0) gave different pages (jobs 29796783/4, 28 Nov 2026). The seeded CC sampler in `auxiliary/crawl_data/` is kept, but unused.
