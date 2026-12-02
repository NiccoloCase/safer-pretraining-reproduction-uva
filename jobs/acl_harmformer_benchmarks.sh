#!/bin/bash
# GPU: HarmFormer on the human-labelled benchmarks (TTP-Eval pages, OpenAI Moderation texts): passage-level
# (max/mean/... aggregations), one pass over the first 1,024 tokens, and one pass over 512 tokens (SafeC4 release).
# Tests the E2 length effect against human labels.
#SBATCH --job-name=acl_hf_bench
#SBATCH --partition=gpu_a100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=18
#SBATCH --time=00:45:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd $REPO
for ds in ttp_eval moderation; do
  python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/$ds.jsonl --output output/acl/${ds}_harmformer.jsonl
  python src/experiments/acl/harmformer_scores.py --input $BASE/acl_inputs/$ds.jsonl --output output/acl/${ds}_harmformer_trunc512.jsonl --trunc-length 512 --trunc-only
done
