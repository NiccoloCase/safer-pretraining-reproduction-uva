#!/bin/bash
# Evaluate a student checkpoint: test split, TTP-Eval, OpenAI Moderation, E12 expert hosts, speed (eval_classifier.py).
#
#   CKPT=/var/scratch/sbhethan/runs/student_train/<run>/best sbatch jobs/student/eval_student.sbatch
#   CKPT=... EXTRA="--limit 200 --out /tmp/x" sbatch --time=00:20:00 jobs/student/eval_student.sbatch   # smoke
#SBATCH --job-name=stu_eval
#SBATCH --partition=defq,subopt
#SBATCH --constraint=A6000
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=/var/scratch/sbhethan/runs/student_train/logs/%x_%j.out

set -euo pipefail
REPO=/var/scratch/sbhethan/safer-pretraining-reproduction-uva
VENV=/var/scratch/sbhethan/venvs/student_train
SCRATCH=/var/scratch/sbhethan
EXTRA=${EXTRA:-}
cd $REPO
export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=8
export XDG_CACHE_HOME=$SCRATCH/xdg_cache PYTHONPYCACHEPREFIX=$SCRATCH/pycache
DRV=/cm/local/apps/cuda-driver/libs/current
[[ -d $DRV ]] && export LD_LIBRARY_PATH="$DRV/lib64:${LD_LIBRARY_PATH:-}" PATH="$DRV/bin:$PATH"
echo "host $(hostname) | job $SLURM_JOB_ID | ckpt $CKPT | git $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) dirty"
eval $VENV/bin/python src/experiments/student/eval_classifier.py --ckpt "$CKPT" $EXTRA
