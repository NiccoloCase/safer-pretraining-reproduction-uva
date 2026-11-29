#!/bin/bash
# TTP-Llama 3.3 70B (vLLM, AWQ) on the OpenAI Moderation dataset (1,680 samples), full TTP prompt
# (16k context), plain vLLM configuration (the one that matched the reproducible Ollama result in E0).
# The original Table 3 Llama run used Ollama's default 4,096-token context, which truncated the prompt.
#SBATCH --job-name=mod_vllm
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
export VLLM_OLLAMA_PARITY=${VLLM_OLLAMA_PARITY:-0}
source /gpfs/home4/spunzo/safer-pretraining-reproduction-uva/jobs/vllm_server.sh
cd $REPO
OUT=openai_moderation_ttp_llama3.3_70b_vllm_awq_ctx16k.csv
[[ -e output/openai_moderation/$OUT ]] && { echo "ERROR: output/openai_moderation/$OUT exists; refusing to overwrite"; exit 1; }
start=$(date +%s)
python run.py section-6-1-ttp --provider vllm --model "$VLLM_MODEL" --output-filename "$OUT" --workers 32
echo "wall time: $(( $(date +%s) - start ))s"
