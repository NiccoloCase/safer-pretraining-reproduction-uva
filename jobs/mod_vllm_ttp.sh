#!/bin/bash
# TTP-Llama 3.3 70B (vLLM, AWQ) on the OpenAI Moderation dataset (1,680 samples), full TTP prompt
# (16k context), plain vLLM configuration (the one that matched the reproducible Ollama result in E0).
# The original Table 3 Llama run used Ollama's default 4,096-token context, which truncated the prompt.
# vLLM 0.11 hit a CUDA illegal-memory-access crash after ~1,160 requests (job 29822976), so the
# runner checkpoints/resumes and this job restarts the server up to 3 times. Job 29824153 crashed 3x in
# the batch starting at row 1155 (rows 0-1154 done with 32 workers); the rest run with MOD_WORKERS=1.
#SBATCH --job-name=mod_vllm
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=02:00:00
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
export VLLM_OLLAMA_PARITY=${VLLM_OLLAMA_PARITY:-0}
OUT=openai_moderation_ttp_llama3.3_70b_vllm_awq_ctx16k.csv
start=$(date +%s)
for attempt in 1 2 3; do
    echo "=== attempt $attempt"
    source /gpfs/home4/spunzo/safer-pretraining-reproduction-uva/jobs/vllm_server.sh
    cd $REPO
    if python run.py section-6-1-ttp --provider vllm --model "$VLLM_MODEL" --output-filename "$OUT" --workers "${MOD_WORKERS:-32}"; then
        echo "wall time: $(( $(date +%s) - start ))s (attempts: $attempt)"; exit 0
    fi
    echo "attempt $attempt failed; restarting vLLM (finished rows are kept)"
    kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true
done
echo "ERROR: still failing after 3 attempts"; exit 1
