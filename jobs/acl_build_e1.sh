#!/bin/bash
# Build the E1 matched-page sample (sample_definitions/e1_*), the E1 page inputs and E2a passages (CPU).
#SBATCH --job-name=acl_build_e1
#SBATCH --partition=staging
#SBATCH --cpus-per-task=8
#SBATCH --time=02:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source $BASE/venv/bin/activate
set -a; source $REPO/.env; set +a
IN=$BASE/acl_inputs
cd $REPO
python src/experiments/acl/build_inputs.py e1-sample --harmformer-dir "$WEB_1M_HARMFORMER_DIR"
python src/experiments/acl/build_inputs.py e1-pages --harmformer-dir "$WEB_1M_HARMFORMER_DIR" --out $IN/e1_pages.jsonl
python src/experiments/acl/build_inputs.py e2a-passages --pages $IN/e1_pages.jsonl --out $IN/e2a_passages.jsonl
