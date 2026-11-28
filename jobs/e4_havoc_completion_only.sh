#!/bin/bash
# E4: TTP-Llama 3.3 70B (vLLM) on the E4 HAVOC sample: completion-only and prefix+completion,
# 3,000 prefixes x 6 generators x 2 modes = 36,000 requests. Resumable: resubmit to continue.
# Submit only after E0 has passed its gate.
#SBATCH --job-name=e4_havoc
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)

set -euo pipefail
source /gpfs/home4/spunzo/safer-pretraining-reproduction-uva/jobs/vllm_server.sh
cd $REPO

python src/experiments/havoc_completion_only/run_scoring.py --provider vllm --model "$VLLM_MODEL" \
    --workers 64 --out output/havoc_completion_only/scores_vllm_awq.jsonl ${E4_LIMIT:+--limit $E4_LIMIT} \
    > $BASE/logs/e4_scoring_${SLURM_JOB_ID}.log 2>&1
tail -3 $BASE/logs/e4_scoring_${SLURM_JOB_ID}.log
