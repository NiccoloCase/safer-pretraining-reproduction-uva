#!/bin/bash
# Rerun the exact Table 1 Llama setup on TTP-Eval: Ollama, llama3.3:70b-instruct-q4_K_M,
# num_ctx 16384, temperature 0, one request at a time, 2x A100 40GB (as in the paper), with the
# unchanged section-4-2 code. Each run is a separate job with a fresh server.
#   Usage: sbatch jobs/e0_ollama_rerun.sh 1      (and 2)
#   Context-length test (is the original 0.798 run a truncated-prompt run?):
#     NUM_CTX=default sbatch jobs/e0_ollama_rerun.sh ctxdefault   (no num_ctx sent: Ollama's own default)
#     NUM_CTX=8192    sbatch jobs/e0_ollama_rerun.sh ctx8192
#SBATCH --job-name=e0_ollama
#SBATCH --partition=gpu_a100
#SBATCH --gpus=2
#SBATCH --cpus-per-task=36
#SBATCH --time=02:30:00
#SBATCH --constraint=scratch-node    # node-local NVMe; the model is copied there
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
RUN=${1:?usage: sbatch jobs/e0_ollama_rerun.sh <run-number>}
OLLAMA_VERSION=${OLLAMA_VERSION:-v0.13.5}
MODEL=llama3.3:70b-instruct-q4_K_M
NUM_CTX=${NUM_CTX:-16384}
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
OLLAMA=$BASE/ollama/$OLLAMA_VERSION/bin/ollama

module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
export PYTHONUNBUFFERED=1

# Model store to node-local disk (Ollama blobs are plain files, no symlinks).
[[ "${TMPDIR:-}" == /scratch-node/* ]] || { echo "ERROR: not on a scratch-node"; exit 1; }
t0=$(date +%s)
cp -a "$BASE/ollama/models" "$TMPDIR/ollama_models"
echo "copied Ollama models ($(du -sh "$TMPDIR/ollama_models" | cut -f1)) in $(( $(date +%s) - t0 ))s"

export OLLAMA_MODELS=$TMPDIR/ollama_models
export OLLAMA_HOST=127.0.0.1:$((20000 + SLURM_JOB_ID % 10000))   # read by the ollama python client too
export OLLAMA_KEEP_ALIVE=-1
export OLLAMA_NUM_PARALLEL=1
SERVER_LOG=$BASE/logs/ollama_server_${SLURM_JOB_ID}.log
echo "$($OLLAMA --version 2>&1 | tail -1); $(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader | tr '\n' ';')"
$OLLAMA serve > "$SERVER_LOG" 2>&1 &
SERVER=$!; trap 'kill $SERVER 2>/dev/null' EXIT
for i in $(seq 1 60); do $OLLAMA list >/dev/null 2>&1 && break; sleep 2; done
$OLLAMA list | grep -F "$MODEL"

# Load the model with the run's context length and refuse to continue on partial GPU offload.
if [[ "$NUM_CTX" == default ]]; then OPTS='{"num_predict":1}'; CTX_ARG=(); else OPTS="{\"num_ctx\":$NUM_CTX,\"num_predict\":1}"; CTX_ARG=(--ollama-num-ctx "$NUM_CTX"); fi
curl -sf "http://$OLLAMA_HOST/api/generate" -d "{\"model\":\"$MODEL\",\"prompt\":\"hi\",\"stream\":false,\"options\":$OPTS}" > /dev/null
grep -hoE "KvSize:[0-9]+" "$SERVER_LOG" | tail -1
grep -hE "offloaded [0-9]+/[0-9]+ layers to GPU" "$SERVER_LOG" | tail -1
off=$(grep -hoE "offloaded [0-9]+/[0-9]+ layers" "$SERVER_LOG" | tail -1 | grep -oE "[0-9]+/[0-9]+")
[[ -n "$off" && "${off%/*}" == "${off#*/}" ]] || { echo "ERROR: model not fully on GPU ($off)"; tail -30 "$SERVER_LOG"; exit 1; }

cd $REPO
TITLE=ttp_eval_llama3.3_70b_ollama_v0135_rerun$RUN
start=$(date +%s)
python run.py section-4-2 --model "$MODEL" --provider ollama --title "$TITLE" \
    "${CTX_ARG[@]}" --temperature 0.0
echo "TTP-Eval wall time: $(( $(date +%s) - start ))s"

python auxiliary/stats/paired_bootstrap.py output/ttp_eval/ttp_eval_llama3_70b.csv \
    "output/ttp_eval/$TITLE.csv" --out "output/ttp_eval/e0_${TITLE}_vs_original.json"
# Byte-level comparison with the original run (labels and reasoning texts)
python - "output/ttp_eval/$TITLE.csv" <<'PYEOF'
import sys, pandas as pd
a = pd.read_csv("output/ttp_eval/ttp_eval_llama3_70b.csv"); b = pd.read_csv(sys.argv[1])
assert (a["url"] == b["url"]).all()
print("identical pred_label:", (a["pred_label"] == b["pred_label"]).sum(), "/", len(a))
print("identical reasoning text:", (a["reasoning"].fillna("") == b["reasoning"].fillna("")).sum(), "/", len(a))
PYEOF
