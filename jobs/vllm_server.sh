# Sourced by GPU job scripts: starts a vLLM OpenAI-compatible server for Llama 3.3 70B (AWQ INT4)
# in the background and waits until it answers.  After sourcing:
#   $VLLM_MODEL       served model name to pass as --model
#   $VLLM_BASE_URL    exported for src/llm_wrapper.py (provider "vllm")
#   $VLLM_PID         server process id

BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva

module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
set -a; source $REPO/.env; set +a          # HF_TOKEN, OPENAI_API_KEY, ...
export HF_HOME=$BASE/hf_cache
export PYTHONUNBUFFERED=1

# Pinned checkpoint: casperhansen/llama-3.3-70b-instruct-awq (4-bit AWQ of meta-llama/Llama-3.3-70B-Instruct).
VLLM_HF_REPO=casperhansen/llama-3.3-70b-instruct-awq
VLLM_HF_REVISION=64d255621f40b42adaf6d1f32a47e1d4534c0f14
VLLM_MODEL=llama3.3-70b-instruct-awq
VLLM_PORT=${VLLM_PORT:-8000}
export VLLM_BASE_URL=http://localhost:$VLLM_PORT/v1

# Node-local NVMe (job must request `#SBATCH --constraint=scratch-node`; $TMPDIR then lives on
# /scratch-node and is wiped at job end). Copy the pinned checkpoint there so vLLM reads the
# weights from local disk instead of the shared GPFS scratch. -a keeps the HF cache's relative symlinks.
HF_MODEL_DIR=hub/models--${VLLM_HF_REPO//\//--}
if [[ "${TMPDIR:-}" == /scratch-node/* ]]; then
    t0=$(date +%s)
    mkdir -p "$TMPDIR/hf_cache/hub"
    cp -a "$BASE/hf_cache/$HF_MODEL_DIR" "$TMPDIR/hf_cache/hub/"
    export HF_HOME=$TMPDIR/hf_cache
    export HF_HUB_OFFLINE=1
    echo "copied weights to node-local $TMPDIR in $(( $(date +%s) - t0 ))s"
else
    echo "WARNING: not on a scratch-node (TMPDIR=${TMPDIR:-unset}); loading weights from $BASE/hf_cache"
fi

VLLM_LOG=$BASE/logs/vllm_server_${SLURM_JOB_ID:-local}.log
echo "vllm $(python -c 'import vllm; print(vllm.__version__)'), $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"

vllm serve "$VLLM_HF_REPO" --revision "$VLLM_HF_REVISION" \
    --served-model-name "$VLLM_MODEL" \
    --tensor-parallel-size "${VLLM_TP:-1}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-20480}" \
    --gpu-memory-utilization 0.92 \
    --enable-prefix-caching \
    --seed 0 \
    --port "$VLLM_PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "waiting for vLLM (log: $VLLM_LOG)"
for i in $(seq 1 240); do          # up to 40 min (first run downloads ~40 GB of weights)
    if curl -sf "http://localhost:$VLLM_PORT/health" > /dev/null; then echo "vLLM ready after $((i * 10))s"; break; fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died during startup:"; tail -50 "$VLLM_LOG"; exit 1; fi
    sleep 10
done
curl -sf "http://localhost:$VLLM_PORT/health" > /dev/null || { echo "vLLM not ready after 40 min"; tail -50 "$VLLM_LOG"; exit 1; }
