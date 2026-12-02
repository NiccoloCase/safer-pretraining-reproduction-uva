# E3 annotation (human validation)

**Web version (recommended):** the E3 Annotation Desk on claude.ai (artifact owned by the study lead). To save labels an
annotator needs write access: invite them by email as **Editor** (people outside the owner's organization), or as
Contributor (members of the same Team/Enterprise organization). Visitors through a public link can read but not save.
Access rules let only the artifact owner read across annotators; Editors and Contributors see only their own labels. Labels are
saved per annotator in the artifact's database (`labels/<annotator id>/items/<item_id>`), with the same fields as the
offline CSV plus `batch`, `first_saved_at`, `seconds_on_page` and `n_saves`. Source: `web_desk.html` (it fetches
`pages.json`, built from `batches/`: 500 pages, b01-b10, since phase 2 on 1 Dec 2026). The offline `app.html` below remains as a fallback.


1. Read `guidelines.md` (content warning: pages can contain harmful material; skipping is always fine).
2. Open `app.html` in a browser (double-click; no server or Python needed).
3. Enter your annotator ID (e.g. A1), choose a batch file from `batches/` (50 pages each), start.
4. For each page: overall label (Safe / Topical / Toxic) + primary category, or Skip with a reason.
   Progress is saved in the browser automatically; you can close and reopen.
5. When a batch is done, click **Export CSV** and put the file in `labels/` (name: `e3_<batch>_<annotator>.csv`).

Both annotators label every batch independently. The app never shows model predictions or flagged
passages. Batches are built by `src/experiments/acl/build_e3.py` (after E1/E2) from a stratified sample
whose definition is committed in `sample_definitions/` before annotation starts.

Batch file format: `{"batch_id": "b01", "items": [{"item_id": "...", "url": "...", "text": "..."}, ...]}`.

### Desk version 2 (2 Dec 2026): calibration batch and b11

- **Calibration** (`c01`, 30 TTP-Eval pages, 10 per expert class: `sample_definitions/e3_calibration_ttpeval.csv`): shown
  first. Annotators label them blind like any other page; we compare with the original experts' labels (annotator vs
  expert agreement), which answers "author-annotators may use a different Toxic threshold". Do not look the pages up.
- **Batch 11** (`b11`, 54 pages, `sample_definitions/e3_supplement.csv`): fills two cells the 500-page design never sampled
  (see `build_e3.py`, phase 3). Shown right after b01–b04, before b05–b10.
- Priority for the annotators: Calibration → b01–b04 (both annotators) → b11 (both) → b05–b10 if time allows.

### Desk version 3 (2 Dec 2026): E12 host check `v01`

- **Host check** (`v01`, 18 natural web pages of 6 blocks, ~19k characters each: `sample_definitions/e12_host_candidates.csv`):
  **one author only**, not part of E3. Label each page as usual (Safe / Topical / Toxic + categories). A candidate is
  accepted as a Safe host if labelled Safe, as a Topical host if labelled Topical in its intended category and not Toxic
  (`sample_definitions/e12_controlled_length_design.md`, Amendment 1). Shown last, so the E3 annotators reach it only
  after everything else. Needed before the E12 analysis (~20 Dec), not before the GPU runs.
