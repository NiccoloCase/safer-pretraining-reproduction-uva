#!/bin/bash
# E5 guard baselines: serve one guard model with vLLM and label OpenAI Moderation + TTP-Eval (chunks and full pages).
#   sbatch jobs/e5_guard.sh qwen3guard     (vLLM 0.11, project venv)
#   sbatch jobs/e5_guard.sh shieldstral    (needs vLLM >= 0.26: venv from jobs/setup_env_vllm_new.sh)
#   sbatch jobs/e5_guard.sh <model> <input.jsonl> <out.jsonl>   (any JSONL, e.g. E12: unique full texts + chunks)
#SBATCH --job-name=e5_guard
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --constraint=scratch-node
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out
set -euo pipefail
MODEL=${1:?usage: sbatch jobs/e5_guard.sh qwen3guard|shieldstral}
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
BASE=/scratch-shared/spunzo/safer_pretraining
export VLLM_OLLAMA_PARITY=0 VLLM_MAX_MODEL_LEN=32768 VLLM_TP=1
case $MODEL in
  qwen3guard)
    export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-15}   # H100 KV cache: 504,944 tokens >= 15 x 32,768
    export VLLM_HF_REPO=Qwen/Qwen3Guard-Gen-8B VLLM_HF_REVISION=4505cb1a6f1864f21f8b27f7daf1b9a1aab6edbb VLLM_MODEL=qwen3guard_gen_8b
    export VLLM_SERVER_EXTRA_JSON='["--dtype", "bfloat16"]' ;;
  shieldstral)
    export VLLM_VENV=$BASE/venv_vllm_new VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-16}
    export VLLM_HF_REPO=mistralai/Shieldstral-1.0-3B VLLM_HF_REVISION=2bee23abfda3100a092272f402910449148a4a64 VLLM_MODEL=shieldstral_3b
    export VLLM_SERVER_EXTRA_JSON='["--dtype", "bfloat16", "--limit-mm-per-prompt", "{\"image\": 0}"]' ;;
  *) echo "unknown model $MODEL"; exit 1 ;;
esac
INPUT=${2:-}
OUT=${3:-$REPO/output/acl/e5_${MODEL}.jsonl}
for attempt in 1 2; do
    source $REPO/jobs/vllm_server.sh
    cd $REPO
    python src/experiments/acl/guard_eval.py label --model $MODEL --served-name $VLLM_MODEL --out $OUT --workers 32 ${INPUT:+--input $INPUT} || true
    left=$(python - "$OUT" "$INPUT" <<'PYEOF'
import json, sys
from pathlib import Path
sys.path.insert(0, "src/experiments/acl"); import guard_eval as g
done = {r["id"] for r in map(json.loads, open(sys.argv[1])) if r["status"] in ("success", "too_long")}
its = g.items_from_jsonl(Path(sys.argv[2])) if sys.argv[2] else g.items()
print(len([i for i in its if i["id"] not in done]))
PYEOF
)
    echo "items without a final record: $left"
    [[ "$left" == 0 ]] && break
    kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true
done
python - "$OUT" <<'PYEOF'
import json, sys, collections
rs = {}
for r in map(json.loads, open(sys.argv[1])): rs[r["id"]] = r
print("status:", dict(collections.Counter(r["status"] for r in rs.values())))
PYEOF
