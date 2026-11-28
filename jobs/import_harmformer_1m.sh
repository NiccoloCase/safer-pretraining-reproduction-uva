#!/bin/bash
# Import the original 1M-page HarmFormer outputs from dataset/fact.zip:
#   1. extract only output/web_analysis_v2/*_harmformer_1m.csv into a new, empty scratch folder
#   2. keep gzipped copies in $HOME (scratch-shared deletes files unmodified for 14 days)
#   3. run the integrity check / summary (auxiliary/crawl_data/check_harmformer_1m.py)
#SBATCH --job-name=import_hf1m
#SBATCH --partition=staging
#SBATCH --cpus-per-task=8
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
DEST=$BASE/data/web_analysis_v2_original
HOME_COPY=$REPO/data/web_analysis_v2_original
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate

[[ -e $DEST ]] && { echo "$DEST already exists; refusing to overwrite"; exit 1; }
mkdir -p "$DEST" "$HOME_COPY"
cd "$DEST"
t0=$(date +%s)
unzip -j "$REPO/dataset/fact.zip" \
    output/web_analysis_v2/c4_harmformer_1m.csv \
    output/web_analysis_v2/cc_harmformer_1m.csv \
    output/web_analysis_v2/fineweb_harmformer_1m.csv -d "$DEST"
echo "extracted in $(( $(date +%s) - t0 ))s"; ls -la "$DEST"
sha256sum "$DEST"/*.csv | tee "$DEST/SHA256SUMS"
cp "$DEST/SHA256SUMS" "$HOME_COPY/"

# Gzip copies in parallel, written to .tmp first so a killed job never leaves a truncated .gz.
for f in "$DEST"/*_harmformer_1m.csv; do
    b=$(basename "$f")
    ( gzip -c "$f" > "$HOME_COPY/$b.gz.tmp" && mv "$HOME_COPY/$b.gz.tmp" "$HOME_COPY/$b.gz" ) &
done

python "$REPO/auxiliary/crawl_data/check_harmformer_1m.py" "$DEST" \
    --out "$REPO/output/web_analysis_v2/import_check.json"
wait
ls -la "$HOME_COPY"
echo "done $(date -Is)"
