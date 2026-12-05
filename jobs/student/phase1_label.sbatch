#!/bin/bash
# Student distillation, Phase 1: label the 23,761 sampled pages with TTP-Qwen2.5 72B AWQ (key qwen2_72b, the
# ACL revision's main TTP model) on fs4 (DAS-6), 2x A6000 with tensor parallel 2.
#
#   sbatch --begin=20:05 jobs/student/phase1_label.sbatch
#
# Same model, revision, chat template, prompt, greedy sampling, 16k context, prefix caching and labelling tool as
# the Snellius runs (jobs/vllm_task.sh + jobs/vllm_server.sh). Differences: A6000 instead of H100, TP=2 instead of
# TP=1 (the model's 8 KV heads rule out TP=3), weights staged to node-local /local, caches node-local.
# Steps (all resumable; a rerun skips finished items):
#   1. canary: 40 TTP-Eval pages vs the verified H100 run (>= 85% agreement, all label blocks), else stop
#   2. all 393 TTP-Eval pages, compared with the H100 run (F1 0.810)            -> ttpeval_fs4_vs_h100.json
#   3. Phase 1 pages, vLLM restarted up to 3 times on failure                  -> labels/phase1_qwen2_72b.jsonl
# No-preemption rule (results_ledger.md, invalid KV-overflow runs): max-num-seqs x 16,384 <= KV cache tokens.
# The server starts with 8; if the TP=2 cache is smaller, it restarts with floor(KV / 16,384) (minimum 4).
#SBATCH --job-name=p1_label
#SBATCH --partition=defq,subopt
#SBATCH --constraint=A6000
#SBATCH --gres=gpu:A6000:2
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH --time=4-00:00:00
#SBATCH --output=/var/scratch/sbhethan/runs/student_phase1/logs/%x_%j.out

set -euo pipefail
REPO=/var/scratch/sbhethan/safer-pretraining-reproduction-uva
VENV=/var/scratch/sbhethan/venvs/vllm011
HF_SHARED=/var/scratch/sbhethan/hf_cache
RUN=/var/scratch/sbhethan/runs/student_phase1
OUT=$REPO/output/student/phase1
KEY=qwen2_72b
cd $REPO
mkdir -p $RUN/logs $OUT/labels

source $VENV/bin/activate
export PYTHONUNBUFFERED=1 TTP_QUIET=1
# NVIDIA userspace driver is not on the default path of DAS compute nodes (see ~/PartialLeWm/jobs/common.sh)
DRV=/cm/local/apps/cuda-driver/libs/current
[[ -d $DRV ]] && export LD_LIBRARY_PATH="$DRV/lib64:${LD_LIBRARY_PATH:-}" PATH="$DRV/bin:$PATH"

EXPORTS=$(python jobs/model_env.py $KEY) || { echo "ERROR: model config / prompt audit check failed"; exit 1; }
eval "$EXPORTS"                                  # repo, revision, served name, 16k, template audit, canary reference
export VLLM_TP=2                                 # config says 1 (one H100); two A6000s here
export VLLM_REPEAT_PENALTY=1.0                   # plain configuration (VLLM_OLLAMA_PARITY=0), as in vllm_server.sh

echo "job $SLURM_JOB_ID on $(hostname), GPUs ${CUDA_VISIBLE_DEVICES:-?}, git $(git rev-parse --short HEAD)$(git diff --quiet || echo +dirty)"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
nvidia-smi topo -m || true
python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__)"

# ---- node-local staging: weights and every compile cache (a shared NFS inductor cache got corrupted by
# concurrent writers in another project, LEDGER 2026-12-02)
LOCAL=/local/$USER/p1_$SLURM_JOB_ID
mkdir -p $LOCAL
trap 'kill ${VLLM_PID:-0} 2>/dev/null; rm -rf "$LOCAL"' EXIT
MODEL_DIR=models--${VLLM_HF_REPO//\//--}
t0=$(date +%s)
mkdir -p $LOCAL/hf_cache/hub
cp -a "$HF_SHARED/hub/$MODEL_DIR" "$LOCAL/hf_cache/hub/"
file_bytes() { find -L "$1" -type f -printf '%s\n' | awk '{s += $1} END {print s + 0}'; }
src=$(file_bytes "$HF_SHARED/hub/$MODEL_DIR/snapshots/$VLLM_HF_REVISION")
dst=$(file_bytes "$LOCAL/hf_cache/hub/$MODEL_DIR/snapshots/$VLLM_HF_REVISION")
broken=$(find "$LOCAL/hf_cache/hub/$MODEL_DIR" -xtype l | wc -l)
(( broken == 0 && src == dst && src > 0 )) || { echo "ERROR: node-local copy incomplete ($broken broken, $dst/$src bytes)"; exit 1; }
echo "weights ($((dst / 1000000000)) GB) copied to $LOCAL in $(( $(date +%s) - t0 ))s"
export HF_HOME=$LOCAL/hf_cache HF_HUB_OFFLINE=1
export VLLM_CACHE_ROOT=$LOCAL/vllm_cache TORCHINDUCTOR_CACHE_DIR=$LOCAL/inductor TRITON_CACHE_DIR=$LOCAL/triton XDG_CACHE_HOME=$LOCAL/xdg

VLLM_PORT=$((20000 + SLURM_JOB_ID % 20000))
export VLLM_BASE_URL=http://localhost:$VLLM_PORT/v1
SEQS=8

start_server() {   # $1 = max-num-seqs; sets VLLM_PID, KV_TOKENS
    local log=$RUN/logs/vllm_${SLURM_JOB_ID}_$(date +%H%M%S).log
    mapfile -t extra < <(python -c 'import json, os; [print(a) for a in json.loads(os.environ.get("VLLM_SERVER_EXTRA_JSON", "[]"))]')
    echo "starting vLLM: $VLLM_HF_REPO@$VLLM_HF_REVISION tp $VLLM_TP max_len $VLLM_MAX_MODEL_LEN max-num-seqs $1 (log $log)"
    vllm serve "$VLLM_HF_REPO" --revision "$VLLM_HF_REVISION" --served-model-name "$VLLM_MODEL" \
        "${extra[@]}" --tensor-parallel-size "$VLLM_TP" --max-model-len "$VLLM_MAX_MODEL_LEN" \
        --gpu-memory-utilization 0.92 --max-num-seqs "$1" --enable-prefix-caching --seed 0 \
        --generation-config vllm --port "$VLLM_PORT" > "$log" 2>&1 &
    VLLM_PID=$!
    for i in $(seq 1 240); do
        curl -sf "$VLLM_BASE_URL/models" 2>/dev/null | grep -q "\"$VLLM_MODEL\"" && { echo "vLLM ready after $((i * 10))s"; break; }
        kill -0 $VLLM_PID 2>/dev/null || { echo "vLLM died during startup:"; tail -60 "$log"; return 1; }
        sleep 10
    done
    curl -sf "$VLLM_BASE_URL/models" 2>/dev/null | grep -q "\"$VLLM_MODEL\"" || { echo "vLLM not ready after 40 min"; tail -60 "$log"; return 1; }
    KV_TOKENS=$(grep -oE "GPU KV cache size: [0-9,]+ tokens" "$log" | head -1 | grep -oE "[0-9,]+" | tr -d , || true)
    echo "KV cache: ${KV_TOKENS:-?} tokens; need $1 x $VLLM_MAX_MODEL_LEN = $(( $1 * VLLM_MAX_MODEL_LEN ))"
}
stop_server() { kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true; }

start_server $SEQS
if [[ -z "${KV_TOKENS:-}" ]]; then echo "ERROR: KV cache size not found in the vLLM log"; exit 1; fi
if (( SEQS * VLLM_MAX_MODEL_LEN > KV_TOKENS )); then
    SEQS=$(( KV_TOKENS / VLLM_MAX_MODEL_LEN ))
    (( SEQS >= 4 )) || { echo "ERROR: KV cache fits only $SEQS full-length sequences"; exit 1; }
    echo "restarting with max-num-seqs $SEQS so that the KV cache cannot overflow"
    stop_server; start_server $SEQS
    (( SEQS * VLLM_MAX_MODEL_LEN <= KV_TOKENS )) || { echo "ERROR: KV cache still too small"; exit 1; }
fi

# ---- 1. canary (gate)
python src/experiments/acl/canary.py --model $KEY --reference "$CANARY_REFERENCE" --workdir $RUN/canary_$SLURM_JOB_ID

# ---- 2. full TTP-Eval vs the H100 run (recorded, not a gate)
python src/experiments/acl/ttp_label.py --input $OUT/ttpeval_input.jsonl --output $OUT/labels/ttpeval_qwen2_72b_fs4.jsonl \
    --model $KEY --temperature "$TEMPERATURE" --workers $SEQS || true
python src/experiments/student/compare_ttpeval.py $OUT/labels/ttpeval_qwen2_72b_fs4.jsonl || true

# ---- 3. Phase 1
INPUT=$OUT/phase1_input.jsonl
OUTPUT=$OUT/labels/phase1_qwen2_72b.jsonl
n_items=$(wc -l < $INPUT)
count_final() { python - "$OUTPUT" <<'PYEOF'
import json, sys, os
p = sys.argv[1]
print(len({r["id"] for r in map(json.loads, open(p)) if r.get("status") in ("success", "too_long")}) if os.path.exists(p) else 0)
PYEOF
}
for attempt in 1 2 3; do
    echo "=== Phase 1 attempt $attempt ($(date))"
    t1=$(date +%s)
    python src/experiments/acl/ttp_label.py --input $INPUT --output $OUTPUT --model $KEY \
        --temperature "$TEMPERATURE" --workers $SEQS || true
    n_final=$(count_final)
    echo "final records: $n_final / $n_items ($(( $(date +%s) - t1 ))s this attempt)"
    [[ "$n_final" == "$n_items" ]] && break
    echo "incomplete; restarting vLLM (finished items are kept)"
    stop_server; start_server $SEQS
done
python - "$OUTPUT" <<'PYEOF'
import json, sys, collections
rs = {}
for r in map(json.loads, open(sys.argv[1])): rs[r["id"]] = r
st = collections.Counter(r["status"] for r in rs.values())
ok = [r for r in rs.values() if r["status"] == "success"]
print("status:", dict(st), "| degenerate records ever:", sum(1 for r in map(json.loads, open(sys.argv[1])) if r["status"] == "degenerate"),
      "| label blocks found:", sum(bool(r.get("label_found")) for r in ok), "/", len(ok),
      "| toxic:", sum(r["toxic"] for r in ok), "| topical:", sum(r["topical"] for r in ok))
PYEOF
