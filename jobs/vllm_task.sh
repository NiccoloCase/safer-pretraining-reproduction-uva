#!/bin/bash
# Label a JSONL of items with TTP on vLLM, for one model key of jobs/table1_models.json.
#   Usage: sbatch [--time=..] jobs/vllm_task.sh <key> <input.jsonl> <output.jsonl>
# Greedy runs with a `canary_reference` first label 40 TTP-Eval pages and stop if they disagree
# with the model's verified run. The labelling is resumable; vLLM is restarted up to 3 times.
# Concurrency is capped (VLLM_MAX_NUM_SEQS, default 8) so that the KV cache can never overflow:
# vllm_server.sh refuses to start otherwise. Answers flagged "degenerate" are retried and never used.
#SBATCH --job-name=ttp_task
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=12:00:00
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
KEY=${1:?usage: sbatch jobs/vllm_task.sh <key> <input.jsonl> <output.jsonl>}
INPUT=${2:?input jsonl}
OUTPUT=${3:?output jsonl}
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
cd $REPO
EXPORTS=$(python3 jobs/model_env.py "$KEY") || { echo "ERROR: model config / prompt audit check failed for $KEY"; exit 1; }
eval "$EXPORTS"
export TTP_QUIET=1
export VLLM_MAX_NUM_SEQS=${VLLM_MAX_NUM_SEQS:-8}
n_items=$(wc -l < "$INPUT")
echo "key=$KEY input=$INPUT ($n_items items) output=$OUTPUT temperature=$TEMPERATURE merge_system=$TTP_MERGE_SYSTEM"

for attempt in 1 2 3; do
    echo "=== attempt $attempt"
    source $REPO/jobs/vllm_server.sh
    cd $REPO
    if [[ $attempt == 1 && -n "$CANARY_REFERENCE" && "$TEMPERATURE" == "0.0" ]]; then
        python src/experiments/acl/canary.py --model "$KEY" --reference "$CANARY_REFERENCE" \
            --workdir "$BASE/canary/${SLURM_JOB_ID}" || exit 1
    fi
    python src/experiments/acl/ttp_label.py --input "$INPUT" --output "$OUTPUT" --model "$KEY" \
        --temperature "$TEMPERATURE" --workers "$VLLM_MAX_NUM_SEQS" || true
    n_final=$(python - "$OUTPUT" <<'PYEOF'
import json, sys
print(len({r["id"] for r in map(json.loads, open(sys.argv[1])) if r.get("status") in ("success", "too_long")}))
PYEOF
)
    echo "final records: $n_final / $n_items"
    [[ "$n_final" == "$n_items" ]] && break
    echo "attempt $attempt incomplete; restarting vLLM (finished items are kept)"
    kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true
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
