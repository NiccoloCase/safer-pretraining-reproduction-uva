#!/bin/bash
# GPU: HarmFormer passage-level + truncated scores for E1 pages (E2b) and the SafeC4 sample (E2c).
#SBATCH --job-name=acl_harmformer
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd $REPO
python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/e2c_safec4.jsonl --output output/acl/e2c_safec4_harmformer.jsonl
python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/e1_pages.jsonl --output output/acl/e1_pages_harmformer.jsonl
