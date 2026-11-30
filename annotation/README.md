# E3 annotation (human validation)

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
