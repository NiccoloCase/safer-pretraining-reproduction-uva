# Web Samples v2 (1M)

Canonical input files for Section 6.2 v2:

- `c4_1m.json`
- `cc_1m.json`
- `fineweb_1m.json`

These large JSON files are intentionally **not committed** to git and are ignored by `.gitignore`.

Expected schema: JSON array with at least a `text` field per row.
Additional metadata columns (for example `url`, `timestamp`) are preserved in the output CSV.
