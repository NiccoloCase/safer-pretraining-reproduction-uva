#!/bin/bash
# E12: draw host candidates from the 1M samples (text and URL only) and write the verification batches.
#SBATCH --job-name=e12_hosts
#SBATCH --partition=staging
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
cd /gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge; module load 2024 Python/3.12.3-GCCcore-13.3.0; source /scratch-shared/spunzo/safer_pretraining/venv/bin/activate
python src/experiments/acl/build_e12.py hosts
python src/experiments/acl/build_e12.py batches
