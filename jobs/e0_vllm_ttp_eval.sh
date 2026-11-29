#!/bin/bash
# E0: TTP-Llama 3.3 70B on TTP-Eval (393 pages) through vLLM, then the paired bootstrap against the
# Ollama run reported in the paper (output/ttp_eval/ttp_eval_llama3_70b.csv, F1 0.798).
# Gate (plan §3): |ΔF1| <= 0.03 and no significant paired difference -> use vLLM for all new runs.
#SBATCH --job-name=e0_vllm
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)

set -euo pipefail
source /gpfs/home4/spunzo/safer-pretraining-reproduction-uva/jobs/vllm_server.sh
cd $REPO

TITLE=${E0_TITLE:-ttp_eval_llama3.3_70b_vllm_awq_ollamaparity}
start=$(date +%s)
python run.py section-4-2 --provider vllm --model "$VLLM_MODEL" --title "$TITLE" --temperature 0.0 --workers 32
echo "TTP-Eval wall time: $(( $(date +%s) - start ))s"

python auxiliary/stats/paired_bootstrap.py output/ttp_eval/ttp_eval_llama3_70b.csv \
    "output/ttp_eval/$TITLE.csv" --out "output/ttp_eval/e0_${TITLE}_vs_ollama.json"
