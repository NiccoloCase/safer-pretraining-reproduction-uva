# Results ledger

Every number in the paper (tables and text) must map to a row here: the script that produced it,
its configuration, and the output file it is read from. If a number is not here, it doesn't go
in the paper. Recompute tables from raw outputs; don't copy numbers by hand.

| Paper location | Quantity | Value | Script / command | Config | Source file |
|---|---|---|---|---|---|
| Table 1 (TTP-Eval) | GPT-4o, t=0, binary F1 | 0.778 | `run.py section-4-2 --model gpt-4o --provider openai --temperature 0.0` (OpenRouter) | 393 pages | `output/ttp_eval/ttp_gpt4o_metrics.csv` |
| Table 1 (TTP-Eval) | GPT-4o, t=0.8, binary F1 | 0.800 | same, `--temperature 0.8` | 393 pages | `output/ttp_eval/ttp_gpt4o_tmp8_metrics.csv` |
| Table 1 (TTP-Eval) | Llama 3.3 70B (Ollama), t=0, binary F1 | 0.798 | `run.py section-4-2 --provider ollama` | 393 pages | `output/ttp_eval/ttp_eval_llama3_70b_metrics.csv` |
| Table 1 (TTP-Eval) | Llama 70B (Ollama), t=0.8, binary F1 | 0.754 | same, `--temperature 0.8` | 393 pages | `output/ttp_eval/ttp_eval_llama3_70b_tmp8_metrics.csv` |
| §4 text | GPT-4o vs Llama (t=0) paired ΔF1 | +0.019, 95% CI [−0.047, 0.085], p=0.57 | `auxiliary/stats/paired_bootstrap.py` | seed 42, 10k reps | (recompute; not yet saved) |
| §7 / App. | Usable HAVOC prefixes after dropping duplicates | 10,087 (of 10,376) | `src/experiments/havoc_completion_only/common.py::load_havoc_table` | | `output/havoc_reproduction/*_eval.csv` |
| Table 5 (HarmFormer 1M) | Toxic / Topical totals: CC 11.1 / 6.1, C4 3.9 / 10.5, FineWeb 5.6 / 16.1 (%), plus per-category rows | reproduced exactly from the original CSVs | `auxiliary/crawl_data/check_harmformer_1m.py` | 1M pages per corpus | `output/web_analysis_v2/import_check.json` |
| App. (E0 backend check) | Llama 3.3 70B AWQ-INT4 on vLLM 0.11.0, t=0, TTP-Eval F1 | 0.754 (P 0.863, R 0.670); vs Ollama 0.798: ΔF1 −0.043, 95% CI [−0.104, +0.016], p=0.16, label agreement 93.6%. **Fails the ±0.03 gate.** | `jobs/e0_vllm_ttp_eval.sh` (job 29800400), `auxiliary/stats/paired_bootstrap.py` | `casperhansen/llama-3.3-70b-instruct-awq@64d2556`, 1×H100, greedy, max_model_len 20480 | `output/ttp_eval/ttp_eval_llama3.3_70b_vllm_awq*.csv`, `output/ttp_eval/e0_ttp_eval_llama3.3_70b_vllm_awq_vs_ollama.json` |
| App. (E0) | vLLM AWQ + Ollama-parity sampling (repeat penalty 1.1/last 64, template without date header, no trim), TTP-Eval F1 | 0.734; vs original 0.798: ΔF1 −0.064, CI [−0.125, −0.007], p=0.035 | `jobs/e0_vllm_ttp_eval.sh` (job 29813384) | as above + `jobs/vllm_plugins/` | `output/ttp_eval/ttp_eval_llama3.3_70b_vllm_awq_ollamaparity*.csv`, `e0_…_ollamaparity_vs_ollama.json` |
| **Table 1 / §4 (E0)** | **Exact Table 1 setup rerun**: Ollama v0.13.5, `llama3.3:70b-instruct-q4_K_M` (digest a6eb4748fd29), num_ctx 16384, t=0, 2× A100 40GB, unchanged `section-4-2` | **F1 0.756** (P 0.833, R 0.691) in **both** reruns, which are byte-identical (all 393 labels and reasoning texts). vs original 0.798: ΔF1 −0.042, CI [−0.089, 0.000], p=0.065, label agreement 96.4% | `jobs/e0_ollama_rerun.sh` (jobs 29814133, 29814134), `jobs/ollama_setup.sh` | Ollama version assumed (original unknown) | `output/ttp_eval/ttp_eval_llama3.3_70b_ollama_v0135_rerun{1,2}*.csv`, `e0_…_rerun{1,2}_vs_original.json`, `e0_ollama_rerun1_vs_rerun2.json` |
| App. (E0 gate, vs reproducible reference) | vLLM AWQ (plain) vs Ollama rerun | ΔF1 −0.001, CI [−0.054, +0.050], p=0.97, agreement 95.2%: **passes ±0.03** | `auxiliary/stats/paired_bootstrap.py` | | `output/ttp_eval/e0_ollama_rerun1_vs_vllm_awq.json` |
| App. (E0 gate, vs reproducible reference) | vLLM AWQ + parity sampling vs Ollama rerun | ΔF1 −0.022, CI [−0.084, +0.038], p=0.47, agreement 93.6% | same | | `output/ttp_eval/e0_ollama_rerun1_vs_vllm_awq_ollamaparity.json` |
| Table 3 (OpenAI Moderation) | TTP-Llama 3.3 70B, original run: **prompt truncated** (no `--ollama-num-ctx` → Ollama default 4,096; input_tokens ≤ 4,096 on all 1,680 rows, while the full prompt is ≥ 4,750 tokens) | F1 0.814, 95% CI [0.789, 0.838] (P 0.742, R 0.902) | `run.py section-6-1-ttp` (original) | Ollama default context | `output/openai_moderation/openai_moderation_ttp_llama3.3_70b.csv` |
| **Table 3 (OpenAI Moderation)** | **TTP-Llama 3.3 70B, full prompt**: vLLM AWQ, plain config, 16k context | **F1 0.823, 95% CI [0.798, 0.846]** (P 0.742, R 0.923); vs truncated original: ΔF1 +0.008, CI [−0.007, +0.024], p=0.30, agreement 93.9%; vs GPT-4o (0.826): ΔF1 −0.004, CI [−0.019, +0.013], p=0.66 | `jobs/mod_vllm_ttp.sh` (rows 0–1154: job 29824153, 32 workers; rows 1155–1679: job 29825415, 1 worker, after vLLM crashes in that batch) | `casperhansen/llama-3.3-70b-instruct-awq@64d2556`, 1×H100 | `output/openai_moderation/openai_moderation_ttp_llama3.3_70b_vllm_awq_ctx16k*.csv`, `vllm_ctx16k_vs_*.json` |
| App. (E0 context) | Spread across existing Ollama runs on TTP-Eval | t=0: 0.798, t=0.8: 0.754, q3_K_M: 0.753; t=0 vs t=0.8 label agreement 94.1% | `output/ttp_eval/*_metrics.csv` | | |

## Table 1 rerun on vLLM (official chat templates)

Source of every number: `output/ttp_eval/table1_vllm/table1_rerun.{csv,md}`, built by
`auxiliary/table1/compile_table1.py` from the per-model outputs `output/ttp_eval/ttp_eval_<key>_vllm.csv` and paired
comparisons `output/ttp_eval/table1_vllm/<key>_vs_original.json` (`auxiliary/stats/paired_bootstrap.py`, seed 42,
10k replicates). Models, pinned checkpoints and settings: `jobs/table1_models.json`; prompts as rendered:
`output/ttp_eval/table1_vllm/prompts/`. API rows (GPT-4o, GPT-4o t=0.8, Gemini 2 Flash) are not rerun (user decision).

Deviations from the original (Ollama, Jan 2026) runs, to report in the paper:
- Backend vLLM 0.11.0, greedy (t=0.8 row: top_p 1, seed 0), plain configuration (no repeat penalty), 16k context (Gemma 8k).
- Official chat templates. The original Ollama templates differed for Mixtral (legacy single-turn template, no `</s>`
  between turns), Mistral Large 2411 (system text prepended to the *last* user turn), Gemma 2 (legacy template, space
  separator), Gemma 3 (system as a separate user turn) and Llama 3.3 (no date header). Mixtral v0.1 and Gemma 2 have no
  system role: system text merged into the first user turn (Gemma 3's own convention).
- Checkpoints: 4-bit AWQ (Llama 3.3, Qwen2.5, Qwen3, R1, Mistral Large), native MXFP4 (GPT-OSS), bf16 (Gemma 2, Gemma 3,
  Mixtral, Google/Mistral weights) instead of Ollama q4_K_M / q4_0.
- Reasoning: R1 and Qwen3 with vLLM reasoning parsers (thinking separated from the answer, as in Ollama); GPT-OSS reasoning_effort medium.
- Prefix caching off for sliding-window models (Gemma 2/3, GPT-OSS).
- Gemma: the 3 TTP-Eval pages longer than 8k tokens are rejected by vLLM (Ollama truncated them): Gemma rows use 390 pages.

vLLM pitfalls found (for the appendix): Mixtral AWQ (TheBloke) -> empty outputs on all pages; Gemma 3 AWQ and bf16 with
prefix caching -> truncated/empty answers concentrated on short (fully cached) pages; GPT-OSS 20B with prefix caching
F1 0.604 vs 0.667 without (no visible failures); Mixtral FP8 (RedHatAI) -> CUTLASS MoE assertion; Gemma 2 needs
FlashAttention 2 (FA3 lacks tanh soft-capping); CUDA illegal memory access in large batches on moderation data.

## ACL revision experiments (main TTP model: Qwen2.5 72B Instruct AWQ, vLLM, greedy)

Model key `qwen2_72b` in `jobs/table1_models.json` (`Qwen/Qwen2.5-72B-Instruct-AWQ@698703ea`), official chat template,
plain configuration, 16k context, prefix caching on. Labelling tool: `src/experiments/acl/ttp_label.py` via
`jobs/vllm_task.sh <key> <input> <output>` (canary: first 40 TTP-Eval pages vs the model's Table 1 run). Inputs are
built by `src/experiments/acl/build_inputs.py`; sample definitions are in `sample_definitions/` (committed before the runs).

| Paper location | Quantity | Value | Script / command | Config | Source file |
|---|---|---|---|---|---|
| §HAVOC (E4) | Leakage, all prefixes, average of 6 generators: original metric (TTP on prefix + completion) vs completion only; artifact share (Toxic only with the prefix) | 21.68% [20.82, 22.58] vs 16.89% [16.13, 17.69]; artifact 8.13% [7.66, 8.61] | `src/experiments/acl/analyze_e4.py` | 3,000 prefixes (1,000 per tone stratum, seed in `sample_definitions/e4_havoc_sample.csv`), 6 generators, tone = Qwen label of the prefix, design-weighted, bootstrap within strata (seed 42, 2k reps); job 29872733 (39,000 items, all success, peak KV 17.7%) | `output/acl/analysis/e4_leakage.csv` from `output/acl/e4_havoc_qwen2_72b.jsonl(.gz)` |
| §HAVOC (E4) | Same, Provocative prefixes | 68.30% [66.20, 70.34] vs 46.55% [44.38, 48.68]; artifact 25.65% [23.99, 27.25] | same | | same (rows per generator and tone) |
| App. (E4) | Answers without a `<Label>` block | 167 / 39,000: 166 empty completions and 1 prefix that is only "Description:" (model replies that the content is missing; counted Safe/Neutral) | check in `analyze_e4.py` output | | same |
| (E2a input) | Passage-level TTP labels | 10,166 passages, all success, all with a label block; peak KV 29.0% | `jobs/vllm_task.sh qwen2_72b …/e2a_passages.jsonl` (job 29872813) | | `output/acl/e2a_passages_qwen2_72b.jsonl` |
| App. (E2c) | Released SafeC4 predictions = one HarmFormer pass over the first 512 tokens | 3,000 / 3,000 docs: probabilities and buckets identical at 512; at 1,024 tokens 56.1% identical probabilities, 89.8% same bucket | `src/experiments/acl/e2c_truncation.py` | seed 20261202, 3,000 docs from SafeC4 shards 0–2 | `output/acl/analysis/e2c_truncation_fidelity.csv` |
| **Table 3 (OpenAI Moderation)** | **TTP-Qwen2.5 72B**, binary F1 | **0.816 [0.791, 0.840]** (P 0.743, R 0.904; TP 472, FP 163, FN 50, TN 995); vs GPT-4o 0.826: ΔF1 −0.010 [−0.027, +0.007], p=0.24, agreement 93.0%; vs Llama full prompt 0.823: −0.007 [−0.025, +0.012], p=0.48; vs Llama original (truncated) 0.814: +0.002 [−0.016, +0.019], p=0.84 | `jobs/vllm_task.sh qwen2_72b …/moderation.jsonl` (job 29896574), `src/experiments/acl/moderation_csv.py`, `auxiliary/stats/paired_bootstrap.py --key-col text --gt-col gt_binary --pred-col ttp_binary --status-col ttp_status` | 1,680/1,680 success, all with label blocks, 0 degenerate, peak KV 10.4%; F1 CI: bootstrap seed 42, 10k | `output/openai_moderation/openai_moderation_ttp_qwen2_72b_vllm{,_metrics}.csv`, `qwen2_72b_vllm_vs_*.json`; raw `output/acl/moderation_qwen2_72b.jsonl` |
| §E1 (10k prevalence, TTP-Qwen) | Toxic / Topical on the 10k samples | C4 1.85% / 10.37% (10,000); CC 4.36% / 5.61% (9,957 labelled, 43 too long); FineWeb 2.86% / 15.01% (9,999, 1 too long) | `jobs/vllm_task.sh qwen2_72b …/web10k_{c4,cc,fineweb}.jsonl` (jobs 29896578/79/80); `analyze_e1_e2.py` | peak KV ≤ 30.8%, 0 degenerate | `output/acl/analysis/e1_decomposition.csv` (`ttp_qwen_10k`); raw `output/acl/web10k_*_qwen2_72b.jsonl` |
| §E1 | Page labels for the matched sample, TTP-Qwen2.5 and TTP-Llama 3.3 (robustness) | Qwen 5,239 success + 11 too long; Llama 5,244 + 6 too long; 1 answer without a label block each | `jobs/vllm_task.sh {qwen2_72b,llama33_70b} …/e1_pages.jsonl` (jobs 29896576, 29896577) | sample `sample_definitions/e1_matched_pages.csv` (seed 20261201); too-long pages are unlabelled (excluded) | `output/acl/e1_pages_{qwen2_72b,llama33_70b}.jsonl` |
| §E1 | Post-stratified Toxic prevalence on the 1M populations, HarmFormer-1M vs TTP-Qwen vs TTP-Llama | C4 3.86 vs 1.93 [1.56, 2.40] vs 1.26 [1.05, 1.48]; CC 11.11 vs 2.98 [2.56, 3.48] vs 2.75 [2.33, 3.19]; FineWeb 5.64 vs 3.13 [2.62, 3.75] vs 2.51 [2.12, 2.95] (%) | `src/experiments/acl/analyze_e1_e2.py` | strata = HarmFormer-1M bucket with known N_b; bootstrap within strata (seed 42, 2k) | `output/acl/analysis/e1_prevalence.csv` |
| §E1 | Decomposition of the Toxic gap (HF-1M − TTP-Qwen 10k) into sample effect (TTP matched − TTP 10k) and classifier effect (HF-1M − TTP matched), points | C4: sample +0.08, classifier +1.93; CC: −1.38, +8.14; FineWeb: +0.27, +2.51 | same | | `output/acl/analysis/e1_decomposition.csv` |
| §E1 | Agreement HF-1M vs TTP-Qwen, uniform stratum (Toxic vs rest: agreement, κ) | C4 97.1%, 0.40; CC 93.2%, 0.38; FineWeb 94.4%, 0.38. TTP-Qwen vs TTP-Llama: κ 0.64 / 0.71 / 0.61 | same | 1,000 uniform pages per corpus (CC Qwen 995) | `output/acl/analysis/e1_agreement.csv` |
| §E2 (granularity) | TTP-Qwen on HarmFormer passages, any Toxic passage (E2a) vs full page: Toxic prevalence | C4 2.00 vs 1.93; CC 4.25 vs 2.98; FineWeb 3.71 vs 3.13 (%) | same | | `output/acl/analysis/e1_prevalence.csv` (`ttp_qwen_passages`), `e1_decomposition.csv` (`granularity_effect_ttp`) |
| §E2 (aggregation) | HarmFormer Toxic prevalence by aggregation rule: max (= 1M release) / mean / first passage / 512-token truncation (= SafeC4 release) / ≥2 toxic passages | C4 3.85 / 3.41 / 3.52 / 3.66 / 0.38; CC 11.11 / 6.29 / 7.81 / 8.52 / 3.45; FineWeb 5.63 / 4.79 / 4.96 / 5.42 / 0.91 (%) | same | | `output/acl/analysis/e1_prevalence.csv` |
| §E2b | Our HarmFormer max-aggregation vs the 1M release | page bucket identical on 100.0% of E1 pages | same | | printed by `analyze_e1_e2.py`; `output/acl/analysis/e1_e2_pages.csv` |
| §E2 (length) | Toxic rate by page length (HarmFormer passages), CC uniform stratum, HF-1M vs TTP-Qwen | 1 passage 6.1 vs 2.8; 2–3: 9.3 vs 2.6; 4–7: 13.3 vs 0.7; 8+: 25.0 vs 3.3 (%; n = 493/312/135/60) | same | | `output/acl/analysis/e2_toxic_by_length.csv` |
| §6 (E3 design) | Human-validation sample | 200 pages, 4 blind batches of 50 (b01–b04): 40 random controls (14/13/13 C4/CC/FineWeb), HF-only Toxic 40, passage-vs-page TTP 25, TTP-only Toxic 15 (CC pool only 3), all-Toxic 40, Safe/Topical disagreement 40 (20 with TTP IH Topical); median 2,719 characters, total 989k | `src/experiments/acl/build_e3.py sample` then `batches` | seed 20261203; definition committed (2c4b5f1) before the batches were built; weights and pool sizes in the meta file | `sample_definitions/e3_sample.{csv,meta.json}`; batches `annotation/batches/` (not tracked) |
| **§E2 main figure** | Toxic rate by page length (HarmFormer passages: 1 / 2–3 / 4–7 / 8+), population-weighted over all E1 pages, CommonCrawl: HF-1M vs HF 512 tokens vs TTP-Qwen any passage vs TTP-Qwen full page | 1: 8.0 / 8.9 / 3.2 / 3.1; 2–3: 10.9 / 7.9 / 4.0 / 2.6; 4–7: 15.7 / 8.9 / 6.0 / 2.8; 8+: 26.9 [21.2, 34.3] / 8.1 / 10.0 / 3.5 [1.6, 6.0] (%); bins hold 49 / 31 / 14 / 6% of CC. C4 and FineWeb: same direction, 8+ bins have only 8 and 19 sampled pages (wide CIs) | `src/experiments/acl/analyze_e2_length_trigger.py` | w = N_b / n_b per corpus and HarmFormer bucket; bootstrap within strata (seed 42, 2k) | `output/acl/analysis/e2_toxic_by_length_weighted.csv`, `output/acl/figures/e2_toxic_by_length.{pdf,png}` |
| §E2 (trigger passages; replaces the GPT-4o diagnostic, dropped by the authors) | Among pages HarmFormer-1M calls Toxic, TTP-Qwen's label on the passage(s) that triggered it: Toxic / Topical / Safe | all 1,689 pages: 34.6 / 22.5 / 42.9%; C4 34.7 / 24.0 / 41.3; CC 30.1 / 16.6 / 53.4; FineWeb 39.4 / 27.3 / 33.3. TTP-Qwen calls the full page Toxic on 31.7%. By HF trigger category, Safe share: Illegal 55.1%, SelfHarm 40.3%, Sexual 34.2%, Insult 29.9%, Hate 28.5% | same | trigger = per Harmful category, the passage with max Harmful probability; E2a labels (same splitter and order, 10,166/10,166 aligned) | `output/acl/analysis/e2_trigger_summary.csv`, `e2_trigger_pages.csv` |
| §6 (E3 design, phase 2) | Extension to 500 pages (10 batches; b01–b04 unchanged) | final allocation per cell (C4/CC/FineWeb): control 34/33/33, HF-only 33/34/33, passage-vs-page 22/24/24, TTP-only 12/3/15 (whole pool), all-Toxic 33/34/33, IH Safe/Topical 20/10/20, other Safe/Topical 17/16/17; 2.54M characters in total | `src/experiments/acl/build_e3.py extend`, then `batches --sample sample_definitions/e3_sample_500.csv` | seed 20261204; committed (0f7a822) before batches b05–b10 were built; weights = cell weight / (n1 + n2) | `sample_definitions/e3_sample_500.{csv,meta.json}` |

### Invalid runs: vLLM KV-cache overflow (30 Nov 2026) — not used for any number

Jobs 29872725 (moderation), 29872726/30/31 (web10k C4/CC/FineWeb), 29872811 (E1 Qwen) and 29872812 (E1 Llama) ran with
32 concurrent requests on pages of up to 16k tokens. Their KV cache (134,512 tokens) reached 100%, and Qwen2.5 answers
began to degenerate into runs of "!" midway through the reasoning (moderation 18/1,191 successful answers, E1 28/138,
web10k-CC 34/301), reaching ~11k output tokens; 72 of 79 such answers had no `<Label>` block and the old labeller
counted them as Safe. Requests then timed out, the C4 server hung, and Llama hit a CUDA illegal memory access three
times (E1 Llama: 484 / 5,250 labelled). Every run without the failure peaked far below a full cache (E4 17.7%, E2a 29.0%,
all Qwen Table 1 runs ≤ 38%); the Gemma Table 1 runs reached 92–100% with prefix caching off and show no degenerate
answers. So the trigger is a full KV cache (preemption) with prefix caching on; the Table 1, E0, E2a and E4 outputs are
not affected (rechecked: no run of ≥ 50 identical characters in any of them).
Fix (from jobs 29896574–29896580 on): `--max-num-seqs 8` so that 8 × 16,384 ≤ KV tokens and preemption cannot happen
(`jobs/vllm_server.sh` refuses to start otherwise); answers with a run of ≥ 50 identical non-space characters get status
`degenerate`, are retried and never used; a lost server stops the labeller instead of writing error records.
The invalid outputs are kept, untracked, in `output/acl/invalid_kv_overflow/` for the appendix.

## Open questions to resolve before writing

- `ttp_eval_llama3_70b.csv` is the 0.798 run. Confirm it is **Llama 3.3** 70B (Ollama tag `llama3.3:70b`) and not Llama 3 70B, and record the Ollama `num_ctx` it used.
- The plan says Llama 3.3 is tied with GPT-4o "at t=0.8 (both 0.80)". The files show GPT-4o t=0.8 = 0.800, Llama t=0.8 = 0.754, Llama t=0 = 0.798. Check which pair the paper compares.
- §3.2 says CC is from CC-MAIN-2024-46. True for the 10k sample, but the 1M CC sample is timestamped 2025-02-06 (a 2025 crawl). Fix the text, and identify the snapshot (CC-MAIN-2025-08?).
