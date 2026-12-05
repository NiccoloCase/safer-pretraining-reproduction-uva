#!/bin/bash
# Student distillation: fine-tune a 5x3 harm classifier on output/student/splits (train/val) on one A6000.
#
#   sbatch jobs/student/train_student.sbatch                                   # Qwen3-Embedding-0.6B, defaults
#   SMOKE=1 sbatch --time=00:45:00 jobs/student/train_student.sbatch           # ~60 updates + a val pass on 1k pages
#   MODEL=answerdotai/ModernBERT-large NAME=modernbert_large EXTRA="--pooling first --instruction '' --max-len 8192 --lr 3e-5" \
#     sbatch jobs/student/train_student.sbatch
#
# W&B: project student-distillation; the API key is read from ~/.netrc (never put it in the repo).
#SBATCH --job-name=stu_train
#SBATCH --partition=defq,subopt
#SBATCH --constraint=A6000
#SBATCH --gres=gpu:A6000:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1-00:00:00
#SBATCH --output=/var/scratch/sbhethan/runs/student_train/logs/%x_%j.out

set -euo pipefail
REPO=/var/scratch/sbhethan/safer-pretraining-reproduction-uva
VENV=/var/scratch/sbhethan/venvs/student_train
SCRATCH=/var/scratch/sbhethan
MODEL=${MODEL:-Qwen/Qwen3-Embedding-0.6B}
NAME=${NAME:-qwen3emb_0.6b}
SMOKE=${SMOKE:-0}
EXTRA=${EXTRA:-}
cd $REPO

export HF_HOME=$SCRATCH/hf_cache HF_HUB_OFFLINE=1
export WANDB_DIR=$SCRATCH/wandb WANDB_CACHE_DIR=$SCRATCH/wandb/cache
export TRITON_CACHE_DIR=$SCRATCH/triton_cache XDG_CACHE_HOME=$SCRATCH/xdg_cache PYTHONPYCACHEPREFIX=$SCRATCH/pycache
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=true OMP_NUM_THREADS=8
# NVIDIA userspace driver is not on the default path of DAS compute nodes
DRV=/cm/local/apps/cuda-driver/libs/current
[[ -d $DRV ]] && export LD_LIBRARY_PATH="$DRV/lib64:${LD_LIBRARY_PATH:-}" PATH="$DRV/bin:$PATH"
mkdir -p $WANDB_DIR

if [[ $SMOKE == 1 ]]; then
  OUT=$SCRATCH/runs/student_train/smoke_${NAME}_${SLURM_JOB_ID}
  ARGS="--limit-val 1000 --max-updates 60 --eval-every 60 --run-name smoke_${NAME}_${SLURM_JOB_ID}"
else
  OUT=$SCRATCH/runs/student_train/${NAME}_${SLURM_JOB_ID}
  ARGS="--run-name ${NAME}_${SLURM_JOB_ID}"
fi
echo "host $(hostname) | job $SLURM_JOB_ID | model $MODEL | out $OUT | git $(git rev-parse --short HEAD) $(git status --porcelain | wc -l) dirty"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

eval $VENV/bin/python src/experiments/student/train_classifier.py --model "$MODEL" --out "$OUT" \
  --wandb-project student-distillation $ARGS $EXTRA
