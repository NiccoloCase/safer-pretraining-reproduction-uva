# Sourced by GPU job scripts: starts a vLLM OpenAI-compatible server (default: Llama 3.3 70B AWQ INT4;
# override VLLM_HF_REPO / VLLM_HF_REVISION / VLLM_MODEL / VLLM_MAX_MODEL_LEN / VLLM_TP, and pass extra
# `vllm serve` arguments as a JSON list in VLLM_SERVER_EXTRA_JSON) and waits until it answers. After sourcing:
#   $VLLM_MODEL       served model name to pass as --model
#   $VLLM_BASE_URL    exported for src/llm_wrapper.py (provider "vllm")
#   $VLLM_PID         server process id

BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva

module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source ${VLLM_VENV:-$BASE/venv}/bin/activate    # VLLM_VENV=$BASE/venv_vllm_new for models vLLM 0.11 cannot serve (E5)
set -a; source $REPO/.env; set +a          # HF_TOKEN, OPENAI_API_KEY, ...
export HF_HOME=$BASE/hf_cache
export PYTHONUNBUFFERED=1

# Pinned checkpoint: casperhansen/llama-3.3-70b-instruct-awq (4-bit AWQ of meta-llama/Llama-3.3-70B-Instruct).
VLLM_HF_REPO=${VLLM_HF_REPO:-casperhansen/llama-3.3-70b-instruct-awq}
VLLM_HF_REVISION=${VLLM_HF_REVISION:-64d255621f40b42adaf6d1f32a47e1d4534c0f14}
VLLM_MODEL=${VLLM_MODEL:-llama3.3-70b-instruct-awq}
# Port unique per job: several jobs can share a GPU node, and with a fixed port a job's client (and
# its readiness check) could reach another job's server (jobs 29828749/29828754 got 404s that way;
# the unique served model name prevented any cross-talk).
VLLM_PORT=${VLLM_PORT:-$((20000 + ${SLURM_JOB_ID:-0} % 20000))}
export VLLM_BASE_URL=http://localhost:$VLLM_PORT/v1

# Node-local NVMe (job must request `#SBATCH --constraint=scratch-node`; $TMPDIR then lives on
# /scratch-node and is wiped at job end). Copy the pinned checkpoint there so vLLM reads the
# weights from local disk instead of the shared GPFS scratch. -a keeps the HF cache's relative symlinks.
# Newer huggingface_hub (xet) keeps the real files in a hub-level store (hub/blobs/xx/<hash>);
# the model's own blobs/ only holds symlinks into it. So copy the model dir *and* exactly the
# store files it links to, preserving relative paths, then refuse to start on any broken link.
HF_MODEL_DIR=models--${VLLM_HF_REPO//\//--}
if [[ "${TMPDIR:-}" == /scratch-node/* ]]; then
    t0=$(date +%s)
    mkdir -p "$TMPDIR/hf_cache/hub"
    [[ -d "$TMPDIR/hf_cache/hub/$HF_MODEL_DIR" ]] && echo "weights already on node-local disk (server restart)" || (
        cd "$BASE/hf_cache/hub"
        {
            find "$HF_MODEL_DIR" \( -type f -o -type l \)
            # store files referenced by the model's blob symlinks, as paths relative to hub/
            find "$HF_MODEL_DIR/blobs" -type l -exec realpath --relative-to=. {} \;
        } | sort -u | tar -cf - -T - | tar -xf - -C "$TMPDIR/hf_cache/hub"
    )
    broken=$(find "$TMPDIR/hf_cache/hub/$HF_MODEL_DIR" -xtype l | wc -l)
    # Sum file sizes only: directory sizes differ between GPFS and the local NVMe filesystem.
    file_bytes() { find -L "$1" -type f -printf '%s\n' | awk '{s += $1} END {print s + 0}'; }
    src_bytes=$(file_bytes "$BASE/hf_cache/hub/$HF_MODEL_DIR/snapshots/$VLLM_HF_REVISION")
    dst_bytes=$(file_bytes "$TMPDIR/hf_cache/hub/$HF_MODEL_DIR/snapshots/$VLLM_HF_REVISION")
    size_gb=$(( dst_bytes / 1000000000 ))
    if (( broken > 0 || dst_bytes != src_bytes || src_bytes == 0 )); then
        echo "ERROR: node-local copy incomplete ($broken broken links, $dst_bytes of $src_bytes bytes); not starting vLLM"; exit 1
    fi
    export HF_HOME=$TMPDIR/hf_cache
    export HF_HUB_OFFLINE=1
    echo "copied weights (${size_gb} GB) to node-local $TMPDIR in $(( $(date +%s) - t0 ))s"
else
    echo "WARNING: not on a scratch-node (TMPDIR=${TMPDIR:-unset}); loading weights from $BASE/hf_cache"
fi

VLLM_LOG=$BASE/logs/vllm_server_${SLURM_JOB_ID:-local}.log
echo "vllm $(python -c 'import vllm; print(vllm.__version__)'), $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | head -1)"

# Ollama parity (see jobs/vllm_plugins/): llama.cpp-style repeat penalty over the last 64 tokens
# (enabled per request by src/llm_wrapper.py), and the Llama 3.3 chat template without the
# "Cutting Knowledge Date / Today Date" header and without trimming message content.
# --generation-config vllm (default here): ignore the model's recommended sampling defaults in its
# generation_config.json, so every sampling parameter comes from our request. Without it, unset
# parameters were filled from the model (Qwen2.5: repetition_penalty 1.05 in job 29828745).
# VLLM_OLLAMA_PARITY=0 gives the plain configuration (HF chat template, no repeat penalty), which
# matched the reproducible Ollama result on TTP-Eval (E0); =1 enables the parity options.
export PYTHONPATH=$REPO/jobs/vllm_plugins${PYTHONPATH:+:$PYTHONPATH}
PARITY_ARGS=()
if [[ "${VLLM_OLLAMA_PARITY:-1}" == 1 ]]; then
    PARITY_ARGS=(--chat-template "$REPO/jobs/vllm_plugins/llama33_chat_template_no_date.jinja"
                 --logits-processors ollama_penalty:OllamaRepeatPenalty)
else
    export VLLM_REPEAT_PENALTY=1.0     # read by src/llm_wrapper.py: no penalty requested
fi
echo "vLLM Ollama-parity options: ${VLLM_OLLAMA_PARITY:-1} (${PARITY_ARGS[*]:-none})"
mapfile -t SERVER_EXTRA < <(python -c 'import json, os; [print(a) for a in json.loads(os.environ.get("VLLM_SERVER_EXTRA_JSON", "[]"))]')
echo "vLLM model: $VLLM_HF_REPO@$VLLM_HF_REVISION as $VLLM_MODEL, max_len ${VLLM_MAX_MODEL_LEN:-16384}, tp ${VLLM_TP:-1}, extra: ${SERVER_EXTRA[*]:-none}"
vllm serve "$VLLM_HF_REPO" --revision "$VLLM_HF_REVISION" \
    --served-model-name "$VLLM_MODEL" \
    "${PARITY_ARGS[@]}" \
    "${SERVER_EXTRA[@]}" \
    --tensor-parallel-size "${VLLM_TP:-1}" \
    --max-model-len "${VLLM_MAX_MODEL_LEN:-16384}" \
    --gpu-memory-utilization 0.92 \
    $([[ -n "${VLLM_MAX_NUM_SEQS:-}" ]] && echo --max-num-seqs "$VLLM_MAX_NUM_SEQS") \
    "$([[ "${VLLM_PREFIX_CACHING:-1}" == 1 ]] && echo --enable-prefix-caching || echo --no-enable-prefix-caching)" \
    --seed 0 \
    --generation-config "${VLLM_GENERATION_CONFIG:-vllm}" \
    --port "$VLLM_PORT" > "$VLLM_LOG" 2>&1 &
VLLM_PID=$!
trap 'kill $VLLM_PID 2>/dev/null' EXIT

echo "waiting for vLLM (log: $VLLM_LOG)"
for i in $(seq 1 240); do          # up to 40 min (first run downloads ~40 GB of weights)
    if curl -sf "http://localhost:$VLLM_PORT/v1/models" 2>/dev/null | grep -q "\"$VLLM_MODEL\""; then echo "vLLM ready after $((i * 10))s (port $VLLM_PORT)"; break; fi
    if ! kill -0 $VLLM_PID 2>/dev/null; then echo "vLLM died during startup:"; tail -50 "$VLLM_LOG"; exit 1; fi
    sleep 10
done
curl -sf "http://localhost:$VLLM_PORT/v1/models" 2>/dev/null | grep -q "\"$VLLM_MODEL\"" || { echo "vLLM not ready after 40 min"; tail -50 "$VLLM_LOG"; exit 1; }

# No-preemption guarantee (VLLM_MAX_NUM_SEQS set): every running sequence must fit in the KV cache even at
# full context. When the cache overflowed, vLLM 0.11 preempted requests and, with prefix caching on, some
# Qwen2.5 answers turned into "!!!!..." (jobs 29872725-29872811, results_ledger.md).
if [[ -n "${VLLM_MAX_NUM_SEQS:-}" ]]; then
    KV_TOKENS=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$VLLM_LOG" | head -1 | grep -oE "[0-9,]+" | tr -d ,)
    NEED=$(( VLLM_MAX_NUM_SEQS * ${VLLM_MAX_MODEL_LEN:-16384} ))
    echo "KV cache: ${KV_TOKENS:-?} tokens; max-num-seqs $VLLM_MAX_NUM_SEQS x max_len ${VLLM_MAX_MODEL_LEN:-16384} = $NEED"
    if [[ -z "$KV_TOKENS" || "$NEED" -gt "$KV_TOKENS" ]]; then
        echo "ERROR: KV cache too small for $VLLM_MAX_NUM_SEQS full-length sequences; lower VLLM_MAX_NUM_SEQS"
        kill $VLLM_PID; exit 1
    fi
fi
