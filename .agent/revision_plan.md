# ACL 2027 revision plan: "[Re] Towards Safer Pretraining"

**For:** the agent who runs the experiments and rewrites the paper
**Deadline:** ARR submission, **4 January 2027 AoE**. Internal target: submit by **2 January**.
**Compute:** Snellius account gisr116900, **expires 31 December 2026**: every GPU job must have finished by then. Remaining
project budget on 2 Dec: ~19,000 SBU (H100 = 192 SBU per GPU-hour, so ~99 H100-hours). Keep ~5,000 SBU in reserve.
**API:** OpenAI key (not OpenRouter). GPT-4o only through the Batch API, total spend ≤ €100 (tool stops at $95).
**Venue:** ACL 2027 long paper (8 pages), *reproduction study*. Realistic outcome: Findings; main track if E3 is clean.

**Last updated:** 2 December 2026. Change log at the end (§9). Every number lives in `results_ledger.md`.

---

## 0. Ground rules (unchanged)

1. **Never fabricate data.** Every number in the paper comes from a logged run or a human-annotation file in the repo and
   has a row in `results_ledger.md` (script, config, output file).
2. **Human annotation comes from humans.** The agent builds tooling, samples and analysis; the authors label. If human
   labels are not in by **20 December**, use the fallback in §5. Never present LLM judgments as human judgments.
3. **Do not change old results quietly.** Superseded numbers stay in the ledger with the reason.
4. **Leave the authors' actions to them.** No TMLR withdrawal, ARR submission, emails or reviewer registration.
5. **Commit sample definitions and seeds before running on them.**

---

## 1. The story (revised 2 Dec)

**Research question.** *How much of what a harmful-content filter reports about pretraining data is decided by the
classifier, and how much by the pipeline around it* (page splitting, passage aggregation, truncation, prompt
formatting, the unit that is scored)?

| Sub-question | Evidence |
|---|---|
| RQ1 Benchmarks: is TTP model-specific, or format-specific? | Table 1 rerun on vLLM (14 open models), prompt-format ablation (E7), cross-group comparison with the other reproduction (8849) |
| RQ2 Web scale: where does the 3–4× prevalence gap come from? | E1 decomposition (classifier effect dominates), E2 length figure, SafeC4 = 512-token truncation (E2c), text-removal cost, GPT-4o teacher check |
| RQ3 Which filter is right? | E3 human labels; HarmFormer vs humans on TTP-Eval (E9) |
| RQ4 Generation: what counts as leakage? | E4 completion-only and contextual re-scoring |

**Narrative (chosen 2 Dec): "Flag-if-any: the unit of classification decides what harm filters remove."** Off-the-shelf
guards conflate discussing harm with harm (FP on expert-Topical pages, E10), and any-pooling over chunks/passages
multiplies that: a page is flagged if any of its k units is (chunk multiplicity: per-chunk rates are not harsher, the
union is). The same mechanism drives HarmFormer's web-scale gap (E2: max over passages, long pages). One novel
controlled experiment (**E12**) tests it causally: only length and harm position vary. Cascade/Pareto: analysis-only, §8.

**Headline results so far** (ledger has CIs and sources):
- The teacher agrees with TTP-Qwen, not with its student: TTP-GPT-4o-2024-11-20 finds 3.4% Toxic in CC (HarmFormer 11.1%,
  Qwen 3.0%), 2.0% in C4, 3.1% in FineWeb. The gap is not "Qwen is a different labeller".
- HarmFormer as released = max over passages. In CC it flags 11.1% of pages (TTP-Qwen 3.0%) and **16.1% of characters**
  (TTP-Qwen 2.9%): any-passage rules remove long pages disproportionately, for HarmFormer and for TTP alike.
- Toxic rate vs page length: HarmFormer-1M rises 8% → 27% across length bins in CC; TTP full page stays ~3%.
- On human-labelled TTP-Eval HarmFormer is **tied** with TTP (F1 0.787 vs 0.810, p=0.54), but TTP-Eval has almost no long
  pages (1.8% with ≥4 passages vs ~20% of CC): the benchmark misses the regime where filters diverge.
- Released SafeC4 labels = one HarmFormer pass over the first 512 tokens, not the max-over-passages rule described.
- Guards over-flag Topical pages (Qwen3Guard strict 50%, Shieldstral 22% of expert-Topical TTP-Eval pages; TTP 4–7%).
- HAVOC: scoring prefix+completion attributes prefix toxicity to the model (artifact 8.1% overall, 25.7% Provocative).
- The original Llama 0.798 does not reproduce in its own setup (byte-identical reruns give 0.756); vLLM matches the rerun.

**Framing fact:** HarmFormer was trained on TTP-GPT-4o labels, so HarmFormer vs TTP is a teacher–student gap. Checked
directly with TTP-GPT-4o-2024-11-20 on all E1 pages (§3, E1).

**Positioning vs the other reproduction** (TMLR submission 8849 = OpenReview `BlUr1G35Aw`, **rejected** Aug 2026; PDF and
reviews read 2 Dec). It covers: GPT-4o snapshot drift, HAVOC 26.7%, HarmFormer on TTP-Eval (0.78), cross-model TTP
("not GPT-locked", Intent-emission audit), machine-translated multilingual tests. Rejected for limited depth beyond
re-running, length/redundancy, and a broken translated-prompt file that made a reviewer doubt the care taken.
Consequences for us:
- §4 (prompt transfer) shrinks; our addition there is the *mechanism* (format ablation, serving-stack variance: the same
  open models score 0.2–0.3 F1 apart across groups, e.g. Gemma 3: 0.57 theirs vs 0.79 ours).
- Only we have: web-scale matched pages, decomposition, length/aggregation, SafeC4 truncation, human validation, HAVOC
  metric artifact, LlamaGuard 1B/8B, teacher check, removal cost, FP-by-class.
- Lead with findings, not with "claim X reproduced"; claims go in one scorecard table.
- Audit the anonymous repo before submission: no stray, broken or unused files.
- Cite it in the third person as an independent (rejected) TMLR submission.

---

## 2. Decisions taken since the original plan

| Topic | Decision |
|---|---|
| Main TTP model | **Qwen2.5 72B Instruct AWQ on vLLM**, greedy, official chat template (Table 1 best open model, F1 0.810). Llama 3.3 = robustness. Chosen before the E1+ runs; say so, and report the panel (below). |
| Backend | vLLM for all new runs (E0: vLLM matches the reproducible Ollama rerun, ΔF1 −0.001). KV-overflow safeguards are mandatory (`--max-num-seqs` so seqs × max_len ≤ KV tokens; degenerate-answer status; see ledger "Invalid runs"). |
| Labeller panel (E1) | Qwen2.5 (main), Llama 3.3, **GPT-4o-2024-11-20** (teacher, Batch API), **Gemma 3 27B** (16k ctx). A claim enters the paper only if it holds for every panel member; report ranges. |
| GPT-4o | One authorised teacher run (2 Dec): E1 5,250 pages + TTP-Eval; pinned `gpt-4o-2024-11-20` (the alias and 08-06 are no longer served), seed 0, `system_fingerprint` logged. No further GPT-4o use without asking. |
| E3 size | 500 pages (b01–b10) + supplement b11 (54) + calibration c01 (30 TTP-Eval pages). Priority: c01 → b01–b04 (both annotators) → b11 (both) → b05–b10 if time allows. |
| E5 models | Qwen3Guard-Gen-8B and Shieldstral-1.0-3B (Llama Guard 4 and WildGuard are gated). Done. |
| Slurm | Never pass parameters through the environment implicitly: use `sbatch --export=ALL,VAR=value` (env vars were lost once on 2 Dec). |

---

## 3. Experiments: status (2 Dec)

| ID | What | Status |
|---|---|---|
| E0 | Backend check; Ollama rerun of the 0.798 Llama run | Done (0.756 byte-identical twice). **E8** context test running: does Ollama's default `num_ctx` (prompt cut at 4,096 tokens) reproduce 0.798 byte for byte? Jobs 30000023 (default), 30000028 (8192). |
| T1 | Table 1 rerun on vLLM, 14 open models | Done |
| T3 | OpenAI Moderation: TTP-Qwen, HarmFormer, guards | Done |
| E1 | Matched pages: 5,250 (1,000 uniform + oversample per corpus), prevalence, agreement, decomposition | Done for Qwen, Llama, **GPT-4o** (5,250/5,250, $47.26 total GPT-4o spend; ledger "§E1 (teacher)"). **Gemma 3: invalid** (garbage with small max_num_seqs, see ledger "Invalid runs: Gemma 3"); diagnostic job 30021952; rerun only if the diagnostic finds a working setting and budget allows. |
| E2a/b/c | Passage-level TTP, HarmFormer aggregation variants and thresholds, SafeC4 fidelity | Done |
| E2 length | Main figure (population-weighted, 4 pipelines) | Done; add panel members when complete |
| E2 removal | Pages vs characters removed per pipeline | Done |
| E2 trigger | TTP-Qwen on HarmFormer trigger passages | Done (replaces the old 120-page GPT-4o diagnostic) |
| E3 | Human validation | Labelling under way (desk https://claude.ai/artifact/VCHPo6TaLiXj7TzsvFGyqe, v5). Expected ~16 Dec. Analysis to build now (see §3.1). |
| E4 | HAVOC completion-only re-scoring (3,000 prefixes × 6 generators) | Done. **E4b** contextual metric (prefix shown as context, only the continuation labelled), 18,000 completions: job 30001502 queued. |
| E5 | Guard baselines (moderation + TTP-Eval, chunked and full) | Done; threshold-free Shieldstral metrics done |
| E6 | Run-to-run variance | Done on Qwen (3 seeds at t=0.8: 0.807 / 0.826 / 0.795) |
| E7 | **Prompt-format ablation**: the released prompt is a raw ChatML string; run it as one user message and as a raw completion on 6 models (Qwen2.5 = native ChatML control) | Done for 5 models: effects in both directions (Llama +0.05, R1 +0.13, GPT-OSS raw −0.35 with 39 missing labels); hypothesis "naive ChatML explains low open-model F1s" **not supported**. Report as serving variance (appendix). Gemma 3 invalid (as E1). |
| E12 | **Controlled length × position × aggregation** (novel; pre-registered `sample_definitions/e12_controlled_length_design.md`, Amendment 1 hybrid + implementation notes). 70 expert-block hosts (TTP-Eval Safe 40, Topical H/SE/SI 10 each) at k=1/2/4/8 blocks + 18 natural hosts at 1/2/4/6; one Moderation harm insert (no S3) + placebo per host at start/middle/end; 1,936 pages, 620 unique blocks | Pages committed (`77d6f8f`). GPU jobs submitted 2 Dec: HarmFormer 30023172, TTP-Qwen full+per-block 30023178, Qwen3Guard 30023180, Shieldstral 30023184. Natural hosts need one author's check (desk batch v01) before the analysis. Analysis script: to write. |
| E9 | **HarmFormer vs human labels** on TTP-Eval (all aggregation rules, by length) and Moderation | Done |
| E10 | **FP by expert class** (Safe vs Topical) on TTP-Eval, all classifiers | Done |
| E11 | Teacher check on TTP-Eval: GPT-4o-2024-11-20 vs the original release labels (F1 0.827) | Done (0.779, p=0.08; TTP-Qwen 0.810, p=0.59) |

### 3.1 E3 analysis (build before labels arrive; test on partial labels; report nothing until complete)
- Read labels from the desk DB (`labels/<uid>/items`); join with `sample_definitions/e3_sample_500.*` **and**
  `e3_supplement.*` (the supplement splits the old "rest" cell into `htp_not_l`, `hf_tox_ttp_na`, `rest_remaining`).
- Annotator agreement: Krippendorff's α (3-way and binary), per batch; α on c01 vs the original experts.
- Per pipeline (HarmFormer max / mean / 512 tokens / thresholds, TTP-Qwen full page and passages, Llama, GPT-4o, Gemma 3,
  guards where available): weighted precision, false-removal rate (removed pages humans call Safe or Topical), missed
  toxicity; pooled bounds for `rest_remaining` (only ~83 controls fall there).
- Human-calibrated Toxic prevalence per corpus with bootstrap CI; direct estimate from controls as a check.
- Precision–recall frontier: HarmFormer threshold sweep + aggregation variants vs TTP panel.
- Safe↔Topical confusion, Ideological Harm focus; 2 paraphrased examples (no verbatim toxic text).

### 3.2 Still open / optional
- Human audit of 60–100 E4 Provocative "artifact" pairs (needs annotator time; offer to the authors, do not assume).
- Raw files for the TMLR draft's §5.5 matched-page diagnostic are missing from every branch: do not reuse its numbers.
- Budget check before any new GPU work: ~19k SBU left on 2 Dec, account expires 31 Dec.

---

## 4. Rewrite (structure revised)

| § | Content | Pages |
|---|---|---|
| 1 Introduction | RQ, 4 contributions, teaser = length figure | 1.0 |
| 2 Original work and claims | Taxonomy, TTP, HarmFormer, HAVOC; **claims scorecard** table | 0.75 |
| 3 Setup and deviations | Released artifacts (393 vs 491 pages; 289 broken HAVOC rows; prompt released as raw ChatML; CC-MAIN-2025-08 not 2024-46), backends, labeller panel, deviations table | 0.75 |
| 4 Does TTP transfer? (RQ1) | Compact Table 1, format ablation, cross-group spread, Moderation table with LlamaGuard 1B/8B and E5 guards, FP-by-class | 1.0 |
| 5 Web-scale estimates (RQ2) | Prevalence table (panel), decomposition, length figure, SafeC4 truncation, removal cost, teacher check; **§5.3 E12** controlled length experiment (two panels: recall and FP rate vs length) | 2.0 |
| 6 Which filter is right? (RQ3) | E3 + HarmFormer-vs-humans on TTP-Eval | 1.25 |
| 7 HAVOC (RQ4) | Full vs completion-only vs contextual | 0.5 |
| 8 Recommendations | Report aggregation rule and truncation; validate on long pages; send prompts in each model's chat format; report Topical separately; contextual scoring for leakage | 0.5 |
| Limitations, Ethics, Appendix | As before, plus vLLM validation, invalid runs, GPT-4o spend and fingerprints | — |

### 4.1 Claims to fix (unchanged list, plus)
- All items of the original list (Llama "highest F1", pretraining-data causation, 1B variant wording, GPT-OSS paragraph,
  IH explanation, HarmFormer "distributional signals", Algorithmic Accountability framing, refs/capitalisation).
- Llama 0.798 → report the reproducible 0.756 and the E8 explanation.
- CC snapshot: CC-MAIN-2025-08 for the 1M sample.
- Every "comparable" backed by a test or reworded.

---

## 5. Gates and fallbacks

| When | Check | If it fails |
|---|---|---|
| ~~Dec 2~~ | E0 vLLM | Passed against the reproducible Ollama rerun |
| ~~Dec 5~~ | E2c | Done: SafeC4 = 512-token truncation |
| Dec 8 | c01 + b01 labelled by both annotators; α ≥ 0.6 | Revise guidelines once, relabel b01 |
| Dec 12 | All GPU work submitted (account expires Dec 31) | Drop optional runs |
| **Dec 20** | **Human labels for c01, b01–b04, b11 complete** | Fallback: 3 LLM judges not used as classifiers, majority vote, clearly labelled a proxy; retitle §6 "model-adjudicated disagreement"; Findings framing; tell the authors |
| Dec 27 | Full draft within 8 pages | Cut §7 to a paragraph + appendix, then shorten §4 |
| Jan 1 | Final checks (§6) | Submit Jan 2–3 with known issues listed |

---

## 6. Final checks before handing back (unchanged)
Ledger ↔ text; one script recomputes every table; compiled PDF checked page by page; anonymity (no names, no Snellius/SURF
in the main text, stripped metadata); Limitations, Ethics, Responsible NLP checklist; no verbatim harmful text; content
warning; independent ACL-style review by a fresh agent, fix top 5 issues. **Plus:** audit the anonymous repo for stray or
unused files (8849 lesson).

---

## 7. What the authors must do
1. **TMLR:** decision or withdrawal before ARR submission (no dual submission).
2. **Annotation:** c01 → b01–b04 → b11 by both annotators; b05–b10 if time allows; done by 20 Dec. Tell annotators not to
   look up calibration pages.
3. **ARR logistics:** OpenReview profiles; reviewer registration.
4. **E12 host check:** one author labels desk batch v01 (18 natural pages, ~3–4 h) by ~20 Dec. Not needed for the GPU runs.
5. **Confirm** the Ollama tag of the 0.798 run (`llama3.3:70b`), unless E8 settles it.
6. **Optional:** raw files of the TMLR §5.5 diagnostic, if anyone has them; human audit of E4 artifact pairs.

---

## 8. Timeline (revised)

| Week | Agent | Authors |
|---|---|---|
| Dec 2 – 6 | Collect GPT-4o, Gemma 3, E7, E8, E4b; update E1/E2 tables with the panel; build and test the E3 analysis; start §2–§5 | Calibration + b01 |
| Dec 7 – 13 | Draft §1–§5, §7; all GPU work submitted by Dec 12 | b02–b04, b11 |
| Dec 14 – 20 | Figures final; Limitations/Ethics; E3 analysis on complete labels as they land | Finish by Dec 20 |
| Dec 21 – 27 | §6, full draft, cut to 8 pages | Read the draft |
| Dec 28 – Jan 3 | Independent review, fixes, final checks | Submit Jan 2–3 |

---

## 9. Change log
- **30 Nov:** original plan.
- **1 Dec:** Qwen2.5 72B main model; vLLM backend; GPT-4o dropped from E1/E2; E3 web desk; E3 extended to 500 pages.
- **2 Dec:** E5 done (Qwen3Guard, Shieldstral). Other reproduction (8849/BlUr1G35Aw) read; RQ reframed (§1). GPT-4o teacher
  run authorised (E1 + TTP-Eval, Batch, pinned 2024-11-20). Labeller panel (+Gemma 3). New E7–E11 and E4b. E3 design gap
  fixed with supplement b11 (H&T&P&~L and HF-Toxic/TTP-unlabelled pages were never sampled) and calibration c01.
  CC 1M sample identified as CC-MAIN-2025-08. Compute budget and account expiry recorded.
- **2 Dec (later):** Narrative "flag-if-any" adopted; E12 pre-registered, switched to hybrid hosts before any draw; pages
  built and committed, GPU jobs submitted. GPT-4o E1 complete (teacher ≈ TTP-Qwen, not HarmFormer). E7 outcome: format
  effects in both directions. Gemma 3 runs with small max_num_seqs produce garbage (E1 Gemma 3 cancelled, outputs
  quarantined); parser counts missing labels as Safe, so `label_found` must be checked for every run.
