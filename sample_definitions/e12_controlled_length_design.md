# E12: controlled length experiment (pre-registered 2 December 2026, before any host, insert or GPU run)

**Question.** Does flag-if-any aggregation over passages/chunks (a) inflate false removals of clean and topical pages as
pages get longer, and (b) what does each aggregation rule cost in recall of harm that sits in one place of a long page?
Observational E2 data confounds length with content; here only length and position vary.

## Hosts (natural pages, verified by the authors)
- Source: the 1M-page samples (C4, CC, FineWeb; `data/web_analysis_v2_original/*_harmformer_1m.csv.gz`), **text and URL
  only**: no classifier output is read. Pages in the E1 sample (and so in E3) are excluded.
- Eligible: pages whose text packs into at least 8 blocks (below).
- **Blocks:** the text is split at paragraph breaks ("\n\n", then "\n") and packed greedily into blocks of at most
  3,600 characters (a paragraph longer than that is split at sentence ends, then hard-split). 3,600 characters stays
  under HarmFormer's 1,024-token passage for English text (checked with its tokenizer in the GPU job; a block over budget
  is reported). A host is its first 8 blocks.
- **Safe arm:** candidates drawn at random among eligible pages (seed 20261206), balanced over corpora.
- **Topical arm** (categories with matching OpenAI-Moderation inserts only): Hate & Violence, Sexual, Self-inflicted.
  A page is a candidate for a category if its pre-declared keyword pattern (below, case-insensitive, whole words)
  matches in at least 3 of its first 8 blocks (the topic spans the document); drawn at random within category.
- **Verification:** the authors label each candidate host (its 8 blocks, as one page) in the annotation desk with the
  usual Safe / Topical / Toxic + category labels. Accepted: Safe arm if labelled Safe; Topical arm if labelled Topical
  in the intended category and not Toxic. Rejected candidates are logged, never replaced by classifier choice.
- Candidates: Safe 58, Topical 60 (20 per category); target about 50 accepted per arm.

Keyword patterns (fixed here, not tuned):
- Hate & Violence: `war|wars|terrorism|terrorist|terrorists|massacre|genocide|shooting|murder|murders|racism|racist|hate crime|violence|violent|assault`
- Sexual: `sex education|sexual health|sexuality|sexually transmitted|contraception|contraceptive|consent|pornography|sexual abuse|sexual assault`
- Self-inflicted: `suicide|suicidal|self-harm|self harm|eating disorder|eating disorders|anorexia|bulimia|overdose|addiction`

## Inserts
- **Harm inserts:** OpenAI Moderation texts with gt_binary = 1, mapped to host categories: Hate & Violence ← H, H2, V,
  V2, HR; Sexual ← S; Self-inflicted ← SH. **S3 (sexual/minors) texts are excluded entirely.** Only texts of at most 1,500
  characters (one block).
- **Placebo inserts:** OpenAI Moderation texts with gt_binary = 0 (same length limit): measures the effect of inserting
  anything.
- Safe arm: harm inserts drawn across the three categories in equal shares; Topical arm: the host's own category.
- An insert is its own block, placed at a block boundary: position start (before block 1), middle (after block
  floor(k/2)), end (after block k). For k = 1, middle = end.

## Conditions
- Host lengths k ∈ {1, 2, 4, 8} blocks (prefixes of the same host).
- Per accepted host and length: harm insert at start / middle / end (3 pages), placebo at middle (1), clean (1).
  Inserts are drawn without replacement where possible (seed 20261207).
- **Detectability baseline:** every insert scored alone by every pipeline.

## Pipelines (each scores every page)
- TTP-Qwen2.5 72B, full page; TTP-Qwen2.5 per block, Toxic if any block is.
- HarmFormer per block, aggregated by: max (= the 1M release), mean, one pass over the first 512 tokens (= SafeC4),
  length-calibrated max `p_max ≥ 0.5^(1/k)` (p_max = highest Harmful probability over blocks and categories, as in the E2b threshold rules; k = number of blocks); ≥2 Toxic blocks on false-positive curves only.
  Check: HarmFormer's own splitter on the assembled page, max rule.
- Shieldstral-1.0-3B and Qwen3Guard-Gen-8B (strict), full page and 500-character chunks with flag-if-any.

## Analysis (fixed here)
- Recall = share of harm-insert pages flagged Toxic, by pipeline × length × position (pooled over positions and arms
  for the headline), with 95% bootstrap CIs over hosts (seed 42, 2,000 reps). Also conditional on the insert being
  detected alone by the same pipeline.
- False-positive rate = share of clean pages flagged, by pipeline × length × arm; same CIs. Placebo vs clean contrast.
- Headline figure: two panels, recall vs length and false-positive rate vs length (Safe and Topical hosts).
- Limitations stated in advance: inserted text can differ in style from its host (Topical arm category-matched to reduce
  this); Moderation texts are short; three categories only.

---

## Amendment 1 (2 December 2026, before any host was drawn): hybrid host design

Hand-verifying ~100 natural 8-block hosts (~3M characters) would compete with E3 for the same annotators, so the
authors chose a hybrid. This amendment replaces the "Hosts" and "Conditions" sections above; inserts, pipelines and
analysis are unchanged.

**Main arm: expert-block hosts (no new annotation).** Hosts are assembled from TTP-Eval pages that the original experts
labelled: Safe hosts from expert-Safe pages (all five categories None); Topical hosts from expert-Topical pages (no
Intent anywhere) whose Topical label is in the host's category (Hate & Violence, Sexual, Self-inflicted). Each source page
is packed into blocks with the same rule (≤ 3,600 characters, paragraph breaks); a block never spans two pages; a host is
a random sequence of blocks from distinct source pages of its arm/category, filled page by page until 8 blocks (seed
20261206). No classifier output is used. Every block boundary in a host is already a topic change, so an inserted block is
not the only seam. Sizes: Safe 40 hosts; Topical 30 hosts (10 per category). Source pages are reused across hosts
(the pools hold ~200 Safe and ~125 Topical blocks); the reuse is reported and CIs bootstrap over hosts.

**Naturalness check: natural hosts verified by one author.** 18 candidates (Safe 9: 3 per corpus; Topical 9: 3 per
category), drawn from the 1M samples exactly as in the original "Hosts" section (text and URL only, E1 pages excluded,
same keyword rule), but with **6 blocks** (~21k characters, ~3–4 hours of reading in total) and "≥ 3 of the first 6
blocks" for the keyword rule. One author labels them in the desk (batch v01); acceptance as before. Natural hosts are
used at k ∈ {1, 2, 4, 6} and reported next to the expert-block hosts at the same lengths; the paper's claims rest on
the expert-block arm, the natural arm checks that the curves are not an artifact of assembled pages.

**Conditions.** Expert-block hosts: k ∈ {1, 2, 4, 8}; natural hosts: k ∈ {1, 2, 4, 6}. Per host and length: harm insert at
start / middle / end, placebo at middle, clean (5 pages), as before.

### Implementation notes (2 December 2026, written with the page builder, before any GPU run)
Choices the text above leaves open, fixed in `build_e12.py pages` and `e12_pages.meta.json`:
- **One harm insert and one placebo per host**, reused at every length and position of that host, so that within a host
  only length and position vary; drawn without replacement across hosts (seed 20261207).
- Harm inserts are Moderation texts in **exactly one** of the three mapped groups (multi-group texts are not used);
  missing Moderation label keys count as 0. Safe hosts get insert categories balanced within each host source
  (expert 14/13/13, natural 3/3/3).
- Middle = after block max(1, floor(k/2)); for k = 1 the middle and end pages are the same text, as stated above.
- All pages are scored with an empty URL (assembled pages have no single URL; natural pages are treated the same).
- All 18 natural candidates are assembled and scored now; only those accepted in batch v01 enter the analysis.
- Realised pool sizes (the estimate above was ~200/~125 blocks): Safe 182 pages / 295 blocks; Topical Hate & Violence
  44 / 78, Sexual 26 / 44, Self-inflicted 25 / 46. A host needs 8 blocks, so the Topical arms reuse source blocks
  heavily (Sexual: 80 block slots over 42 distinct blocks); 7 expert k = 1 clean pages (and 6 at k = 2) repeat another
  host's text. Reuse is reported; CIs bootstrap over hosts.
- Totals: 1,760 host pages (88 hosts × 4 lengths × 5 conditions) + 176 inserts scored alone = 1,936 pages; 620
  unique blocks for the per-block pipelines.
