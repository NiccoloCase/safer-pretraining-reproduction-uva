# Sample definitions

Per the revision plan (ground rule 5), every sample is defined, with its seed, and committed
**before** any job runs on it. CSVs here are ignored by the repo-wide `*.csv` rule, so add them
with `git add -f`.

| Sample | File | Seed | Definition | Script |
|---|---|---|---|---|
| E4 HAVOC subsample | `e4_havoc_sample.csv` (+ `.meta.json`) | 20261128 | 1,000 prefixes per tone (Neutral 4,309 / Passive 3,614 / Provocative 2,164 available) drawn uniformly without replacement from the 10,087 usable HAVOC prefixes; tone from TTP-Llama on the prefix (`utils.evaluate_havoc` rule). Weight = stratum size / 1,000. All 6 generators scored per prefix. | `src/experiments/havoc_completion_only/build_sample.py` |
| 1M C4 | `$WEB_1M_INPUT_DIR/c4_1m.json` (+ manifest) | 42 | `web_sampling.sample_data(C4, 1_000_000, min 200, max 40,000 chars, max_retry 3)`: HF streaming shuffle, buffer 3M | `auxiliary/crawl_data/download_1m.py` |
| 1M FineWeb | `$WEB_1M_INPUT_DIR/fineweb_1m.json` (+ manifest) | 42 | same, `HuggingFaceFW/fineweb` `sample-10BT` | same |
| 1M Common Crawl | `$WEB_1M_INPUT_DIR/cc_1m.json` (+ manifest with ordered WARC list) | 42 | CC-MAIN-2024-46; WARC list shuffled with `random.Random(42)`, read in order, same parsing/English/length filters as the original sampler; first 1M records. **New sample**: the original CC sample was unseeded and cannot be regenerated. | `auxiliary/crawl_data/cc_seeded_sampling.py` |
