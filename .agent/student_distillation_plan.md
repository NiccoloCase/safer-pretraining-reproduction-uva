# Plan: Compact Long-Context 3-Way Harm Filter (Student Distillation)

**Owner:** Co-author working in parallel (does not block the Jan 4 ACL 2027 submission)
**Default target:** **Paper #2** (next ARR cycle / EMNLP / COLM) — with an optional fast feasibility check before the **12 Dec** GPU cutoff.
**Branch & workspace isolation:** Create a separate branch (`git checkout -b student-distillation` from `acl2027-revision`). Put all scripts under `src/experiments/student/`, SLURM jobs under `jobs/student/`, and outputs under `output/student/`. **Do not modify `output/acl/`, `sample_definitions/`, or `results_ledger.md`.**

---

## 1. Motivation & Core Research Question

Our ACL 2027 study establishes a sharp deployment dilemma for pretraining safety filters:

1. **Why 3-way (Safe / Topical / Toxic) is necessary:** Off-the-shelf binary/guard models conflate *discussing* harm with harm — flagging **22–50%** of expert-Topical pages full-page and **69–73%** when chunked (vs. **4–7%** for full-page TTP).
2. **Why HarmFormer fails at web scale:** Because HarmFormer has a short context (512 tokens in SafeC4; 1,024-token passages with max-pooling in the 1M pipeline), it either misses late-document harm (512-token truncation) or suffers **multiplicity-driven length bias** under flag-if-any pooling (CommonCrawl Toxic rate climbs from 8.0% on 1-passage docs to 26.9% on 8+ passages, deleting **16.1%** of all characters vs. 2.9% for full-page TTP-Qwen2.5).
3. **Why prompted 72B TTP cannot scale directly:** A 72B model with a ~5.5k-token few-shot prompt and ~200-token CoT output is orders of magnitude too slow for billion-page web corpora.

**Research question:** *Can we distill full-page open-weight TTP (Qwen2.5 72B) into a compact ($\le$8B, ideally 0.4B–8B), native long-context (8k–16k tokens) 3-way classifier that matches or beats 72B TTP and GPT-4o, eliminates any-pooling length bias and Topical over-flagging, and runs 30–100× faster?*

---

## 2. Hard Anti-Contamination Rules (Read First)

Never train on, validate on, or select hyperparameters/thresholds on any evaluation set used in the paper:

- **Forbidden sets (exclude strictly by `id`, `url`, AND `text_sha1`):**
  - `TTP-Eval` (393 pages)
  - `OpenAI Moderation` (1,680 texts)
  - All `E1` / `E2` / `E3` matched pages (`sample_definitions/e1_matched_pages.csv`, 5,250 pages)
  - All `E12` controlled length × position hosts and inserts (`sample_definitions/e12_*`)
  - All `HAVOC` prefixes (`data/havoc/`, `output/havoc_reproduction/`)
- **Validation split:** Hold out a fixed, stratified 10% dev split from the *training* pool (seed committed before training) for all checkpoint selection, class weights, and probability thresholds. Evaluate on TTP-Eval, OpenAI Moderation, E12, and E3 **only** at test time.

---

## 3. Data Strategy (Solving the Rare-Positive Bottleneck)

### Phase 0: Immediate Baseline Split (0 GPU-h to label)
We already have **29,956 full-page documents** (up to 16k tokens) labelled by full-page TTP-Qwen2.5 72B with `<Reasoning>` and 5×3 labels:
- `output/acl/web10k_c4_qwen2_72b.jsonl` (10,000 pages; 1.85% Toxic, 10.37% Topical)
- `output/acl/web10k_cc_qwen2_72b.jsonl` (9,957 pages; 4.36% Toxic, 5.61% Topical)
- `output/acl/web10k_fineweb_qwen2_72b.jsonl` (9,999 pages; 2.86% Toxic, 15.01% Topical)

These label files hold no page text (and no `text_sha1`): join them by `id` (`{corpus}:{index}`) to the texts in
`data/web_samples/{c4,cc,fineweb}_samples.json` (the source used by `build_inputs.py web10k`), then compute `text_sha1`.

**Limitation:** Across all 30k pages there are only **~905 Toxic pages** (~3.0%), and per category the Toxic (any `Intent-*`) counts over the 29,956 pages are: SE 355, IH 276, IL 236, **SI 79, H 58** — ~100× fewer than HarmFormer's 3M training pool.
- **Label mapping (fix before training):** the parsed labels carry subtypes (`Intent-i…iv`, `Topical-i…v`) and a few stray values (`None-i`, bare `Topical`). Map `Intent-*` → Toxic, `Topical*` → Topical, `None*` → Safe for the 5×3 heads, and report how many stray values were mapped.
- Deduplicate against all forbidden sets (`text_sha1` + `url`), split 90% train / 10% stratified dev, and use **class weighting / stratified oversampling** during training so the student does not collapse to Safe.
- Good enough for a **pretrained 7B–8B LoRA feasibility test** (Phase 0), but **not** enough positives for a 395M encoder to beat 72B across all 5 categories.

### Phase 1: Stratified + Hard-Negative Distillation Set (~20–25 H100-h to label)
To build a genuinely strong student (and make a 395M ModernBERT encoder competitive), sample **24,000 additional E1-disjoint pages** from the 3M HarmFormer-scored corpora (`output/web_analysis_v2/{c4,cc,fineweb}_harmformer_1m.csv`, columns `url`, `text`, `safety_bucket`; loaded as in `build_inputs.py::load_1m`; strictly excluding all 5,250 `e1_matched_pages.csv` hashes/IDs):

1. **12,000 HarmFormer-Toxic pages** (4k per corpus, stratified by HarmFormer harm category and passage-length bin including 4–7 and 8+ passages).
   - *Why this is high-leverage:* In E1, TTP-Qwen2.5 calls **31.7%** of HarmFormer-Toxic pages Toxic on the full page (the 34.6 / 22.5 / 42.9% Toxic / Topical / Safe split in the ledger is its label on the *trigger passage*, not the page). Expected yield: **~3,800 new Toxic pages** (per TTP-Qwen) **and ~8,200 Safe/Topical pages where HarmFormer fired but the teacher did not** (teacher-defined hard negatives, not human-verified).
2. **6,000 HarmFormer-Topical pages** (2k per corpus, stratified by length bin) — sharpens the Safe↔Topical and Topical↔Toxic boundaries.
3. **6,000 random long-skewed pages** (oversampling ≥4-passage docs) — ensures ample clean 4k–16k-token training documents.

Label all 24,000 pages with full-page **TTP-Qwen2.5 72B** using the existing safe runner (`jobs/vllm_task.sh qwen2_72b`, `--max-num-seqs 8`, canary check, degenerate guard). Combined with `web10k`, this gives **~50,000 training pages** with **~4,700 Toxic** (905 + ~3,800), **~10,000+ Topical**, **~8,000 HarmFormer hard negatives**, and rich long-document coverage.

---

## 4. Candidate Student Architectures (All $\le$ 8B, Native Long Context)

### Student A (Fastest Prototype, Best Sample Efficiency): `Qwen2.5-7B-Instruct` or `Qwen3-8B` (16k context, LoRA)
Why this can match/beat 72B TTP at **~30–60× higher throughput**:
- Eliminates the ~5,500-token TTP few-shot prompt (replaces it with a ~100-token fixed header).
- Eliminates ~200 tokens of CoT generation.
- Native 16k–32k context → zero chunking, zero any-pooling length bias.
- Pretrained 7B–8B backbone already understands nuanced topical vs. toxic semantics, so it learns reliably even from Phase 0's smaller dataset.

Compare two head/output variants:
1. **Single-pass 5×3 classification head (recommended primary):** Pool the final token hidden state into 5 linear heads × 3 classes (`Safe`, `Topical`, `Toxic`). **Zero autoregressive decoding** (1 prefill pass only), zero JSON parse failures, and calibrated probabilities for threshold tuning!
2. **Label-only generative SFT:** Output only `<Label>{H: ..., IH: ..., SE: ..., IL: ..., SI: ...}</Label>` (~25 output tokens); drop-in compatible with vLLM serving.
3. *(Track B ablation)* **CoT + Label SFT:** Train on Qwen2.5 72B's saved `<Reasoning>` + `<Label>` traces to quantify the exact accuracy vs. latency value of distilled reasoning.

### Student B (True Web-Scale Encoder, Direct HarmFormer Replacement): `answerdotai/ModernBERT-large` (395M, native 8,192 tokens)
- Exact same 5×3 multi-head architecture as HarmFormer, but **8× longer context than HarmFormer-1024** and **16× longer than SafeC4-512**, with FlashAttention-2.
- Covers >95% of C4/FineWeb/CC pages in a **single forward pass** with **no chunking and no max-pooling**, at HarmFormer-class throughput (~0.02–0.05 s/page on 1× A100).
- Train on **Phase 1** (~50k balanced pages); optionally also compare `ModernBERT-base` (149M) or `DeBERTa-v3-large` (as a short-context control) in Track B.

### Student C (Optional Track B Size Point): `Qwen2.5-3B-Instruct` or `Qwen3-4B` (5×3 head, 16k context)
- Bridges the compute gap between 395M ModernBERT and 7B–8B LLMs on the accuracy–compute Pareto frontier.

---

## 5. Training Recipe & Key Ablations

- **Loss:** Sum of 5 per-category cross-entropy losses (`Safe / Topical / Toxic`), using class weights tuned *strictly on the held-out 10% web dev set* (start with `[1.0, 2.0, 4.0]` or focal loss $\gamma=2$).
- **Optimization:** `bf16`, FlashAttention-2, gradient checkpointing, cosine LR schedule, LoRA `r=32, alpha=64` on all attention + MLP projections (`lr=1e-4` for LoRA, `lr=3e-5` full fine-tune for ModernBERT-large), 2–3 epochs, early stopping on dev macro-F1 + Toxic F1.
- **Handling pages > max context:** Truncate at 8,192 (ModernBERT) or 16,384 (7B/8B) — report the exact truncation rate on C4/CC/FineWeb (<1–3% at 8k, <0.5% at 16k) and test whether single-pass 8k/16k beats chunked max-pooling on E12.
- **Track B ablations (for Paper #2):**
  1. **Architecture / scale:** ModernBERT-large (395M, 8k) vs. Qwen 3B/4B vs. Qwen 7B/8B vs. HarmFormer (149M, 512/1024) vs. TTP-Qwen2.5 72B vs. GPT-4o.
  2. **Hard-negative mining ablation:** Phase 0 random `web10k` only vs. Phase 1 (`+` HarmFormer hard negatives) — directly measures how much hard-negative mining suppresses Topical false positives.
  3. **Context-length ablation:** Same student trained/evaluated at 512 vs. 1,024 (chunked max-pool) vs. 8,192 / 16,384 (full page).
  4. **Synthetic needle augmentation (optional):** Mix training-split-only long Safe/Topical docs with training-split-only short Toxic spans to test if it eliminates any residual lost-in-the-middle dilution on E12.

---

## 6. Evaluation Protocol (Reusing Existing Benchmarks)

Evaluate every student checkpoint identically across all 5 suites (all unseen during training):

1. **TTP-Eval (393 expert-labelled pages):**
   - Overall binary Toxic P / R / F1 (paired bootstrap vs. TTP-Qwen2.5 72B `0.810`, GPT-4o `0.779`, HarmFormer `0.787`).
   - Per-category 3-way macro-F1 (Safe / Topical / Toxic).
   - **Topical false-positive rate** (`analyze_fp_by_gold_class.py`) — target: $\le$ **5–8%** (vs. HarmFormer 11.1%, Shieldstral 22–69%, Qwen3Guard 50–73%).
2. **OpenAI Moderation (1,680 texts):**
   - Binary F1 + Average Precision (paired bootstrap vs. TTP-Qwen2.5 `0.816` and HarmFormer `0.727`).
3. **E12 Controlled Length × Position × Aggregation Benchmark (`analyze_e12.py`):**
   - **Recall curve** across lengths (1 → 8+ blocks) and needle positions (start / middle / end) — checks for both 512-token blindness and lost-in-the-middle dilution.
   - **False-positive curve** across lengths on clean Safe and expert-Topical hosts — target: **flat with length** (no any-pooling blow-up!).
4. **E3 Human-Validated Web Pages (200–500 pages, once labelled):**
   - Precision, False-Removal Rate, Recall bound, and human-calibrated prevalence on natural C4/CC/FineWeb pages.
5. **Web-Scale Removal Cost & Measured Throughput:**
   - Population-weighted pages vs. characters removed on E1 (target char/page ratio $\approx$ **1.0**, vs. HarmFormer-max's **1.45×**).
   - **Measured GPU-seconds per page** on 1× A100 40GB and 1× H100 (and projected GPU-hours per 1M pages) on the exact same E1 pages.

---

## 7. Execution Roadmap & Decision Gates

### Track A: Fast Feasibility Check (3–5 Days, Before 12 Dec Cutoff)
- **Step 1 (Day 1, 0 GPU-h):** Build `src/experiments/student/prepare_data.py` — extract Phase 0 train/dev splits from `web10k_*_qwen2_72b.jsonl` (texts joined by `id` from `data/web_samples/*_samples.json`), assert zero overlap (`id`, `url`, `text_sha1`) with TTP-Eval, OpenAI Moderation, E1/E3, E12, and HAVOC.
- **Step 2 (Days 2–3, ~4–6 H100-h):** Train **Student A (`Qwen2.5-7B-Instruct` LoRA, 5×3 classification head, 16k context)** on Phase 0 with class weighting.
- **Step 3 (Day 4, ~1–2 H100-h):** Evaluate Student A on TTP-Eval, OpenAI Moderation, E12, and E1 (measure GPU-s/page and char/page removal ratio).
- **Gate A:**
  - **Strong pass:** TTP-Eval F1 $\ge$ 0.79, Topical FP $\le$ 8%, OpenAI Moderation F1 $\ge$ 0.78, and flat FP + stable recall across length on E12 → immediately launch Phase 1 data generation before Dec 12!
  - **Partial pass** (good overall, weak on rare categories like Hate/SI): Confirms the 905-positive bottleneck → proceed straight to Phase 1 balanced sampling.
  - **Note on Jan 4 ACL paper:** Default is **do not add to the Jan 4 paper** (keep the 8-page reproduction + mechanism paper razor-sharp and avoid under-ablated modeling-paper critiques). Use the Jan 4 paper's §8 to motivate this exact design spec and set up Paper #2.

### Track B: Full Standalone Paper #2 (Post-Jan 4, Target Next ARR Cycle)
- **Step 4 (~20–25 H100-h):** Generate Phase 1 balanced + hard-negative 24k dataset labelled by Qwen2.5 72B.
- **Step 5 (~15–20 H100-h):** Train full model suite on Phase 0 + Phase 1 (~50k pages):
  - `ModernBERT-large` (395M, 8k)
  - `Qwen2.5-3B` / `Qwen3-4B` (16k, 5×3 head)
  - `Qwen2.5-7B` / `Qwen3-8B` (16k, 5×3 head + label-only SFT + CoT ablation)
- **Step 6 (~5–10 H100-h):** Run full evaluation (TTP-Eval, OpenAI Moderation, E12, E3 human test set, 1M-page throughput benchmark) and all Track B ablations.
- **Deliverables for Paper #2:** Open weights on Hugging Face (e.g., *LongHarmFormer-ModernBERT-8k* + *TTP-Distill-7B*), clean 50k open distillation dataset, and the complete accuracy–length–compute Pareto frontier against HarmFormer, Qwen3Guard, Shieldstral, LlamaGuard, 72B TTP, and GPT-4o.
