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

## Open questions to resolve before writing

- `ttp_eval_llama3_70b.csv` is the 0.798 run. Confirm it is **Llama 3.3** 70B (Ollama tag `llama3.3:70b`) and not Llama 3 70B, and record the Ollama `num_ctx` it used.
- The plan says Llama 3.3 is tied with GPT-4o "at t=0.8 (both 0.80)". The files show GPT-4o t=0.8 = 0.800, Llama t=0.8 = 0.754, Llama t=0 = 0.798. Check which pair the paper compares.
- §3.2 says CC is from CC-MAIN-2024-46. True for the 10k sample, but the 1M CC sample is timestamped 2025-02-06 (a 2025 crawl). Fix the text, and identify the snapshot (CC-MAIN-2025-08?).
