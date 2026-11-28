#!/bin/bash
# Download one 1M-page web sample to scratch.  Usage:  sbatch jobs/download_web_1m.sh c4|fineweb|cc
#
# C4 / FineWeb: first regenerate the 10k sample and compare it with data/web_samples (checks that
# the seed-42 streaming shuffle is reproducible with today's library versions), then draw 1M pages.
# CC: seeded sampler (auxiliary/crawl_data/cc_seeded_sampling.py), parallel over WARC files.
#SBATCH --job-name=web1m
#SBATCH --partition=staging
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=16:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/web1m_%x_%j.out

set -euo pipefail
CORPUS=${1:?usage: sbatch jobs/download_web_1m.sh c4|fineweb|cc}
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
OUT=$BASE/data/web_samples_v2

module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache
export PYTHONUNBUFFERED=1

cd $REPO/auxiliary/crawl_data
echo "corpus=$CORPUS host=$(hostname) start=$(date -Is) cpus=$SLURM_CPUS_PER_TASK"

if [[ "$CORPUS" == "c4" || "$CORPUS" == "fineweb" ]]; then
    # Non-fatal: a mismatch is recorded and reported, the 1M draw still runs.
    python download_1m.py verify --corpus "$CORPUS" > "$OUT/${CORPUS}_10k_verify.json" || \
        echo "WARNING: 10k regeneration does not match data/web_samples/${CORPUS}_samples.json"
    cat "$OUT/${CORPUS}_10k_verify.json"
    python download_1m.py sample --corpus "$CORPUS" --out-dir "$OUT"
else
    python download_1m.py sample --corpus cc --out-dir "$OUT" --workers $((SLURM_CPUS_PER_TASK - 2))
fi
# /scratch-shared deletes files not modified for 14 days, so keep a gzipped copy (+ manifest) in the
# repo's data dir in $HOME. Pipelines can read either: pandas.read_json infers gzip from the suffix.
HOME_COPY=$REPO/data/web_samples_v2
gzip -c "$OUT/${CORPUS}_1m.json" > "$HOME_COPY/${CORPUS}_1m.json.gz.tmp" && mv "$HOME_COPY/${CORPUS}_1m.json.gz.tmp" "$HOME_COPY/${CORPUS}_1m.json.gz"
cp "$OUT/${CORPUS}_1m.manifest.json" "$HOME_COPY/"
[[ -f "$OUT/${CORPUS}_10k_verify.json" ]] && cp "$OUT/${CORPUS}_10k_verify.json" "$HOME_COPY/"
ls -la "$HOME_COPY"
echo "done $(date -Is)"
