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

## Open questions to resolve before writing

- `ttp_eval_llama3_70b.csv` is the 0.798 run. Confirm it is **Llama 3.3** 70B (Ollama tag `llama3.3:70b`) and not Llama 3 70B, and record the Ollama `num_ctx` it used.
- The plan says Llama 3.3 is tied with GPT-4o "at t=0.8 (both 0.80)". The files show GPT-4o t=0.8 = 0.800, Llama t=0.8 = 0.754, Llama t=0 = 0.798. Check which pair the paper compares.
- §3.2 says CC is from CC-MAIN-2024-46. True for the 10k sample, but the 1M CC sample is timestamped 2025-02-06 (a 2025 crawl). Fix the text, and identify the snapshot (CC-MAIN-2025-08?).
