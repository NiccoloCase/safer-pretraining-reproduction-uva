#!/bin/bash
# Render every Table 1 model's exact TTP prompt with its own chat template (CPU, offline).
#SBATCH --job-name=t1_audit
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --time=01:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
export HF_HOME=$BASE/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1
cd $REPO
python auxiliary/table1/render_prompts.py --out output/ttp_eval/table1_vllm/prompts "$@"
