#!/bin/bash
# Rerun one Table 1 row on vLLM (plain configuration) with the model's own chat template.
#   Usage: sbatch jobs/table1_vllm.sh <key>          (keys: jobs/table1_models.json)
#          sbatch --gpus=2 --cpus-per-task=32 jobs/table1_vllm.sh mistral_large_123b
# Requires the prompt audit (auxiliary/table1/render_prompts.py) for that key: whether the system
# message is merged into the first user turn is taken from it, never guessed.
#SBATCH --job-name=t1_vllm
#SBATCH --partition=gpu_h100
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --time=03:00:00
#SBATCH --constraint=scratch-node    # node-local NVMe; weights are copied there (see jobs/vllm_server.sh)
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
KEY=${1:?usage: sbatch jobs/table1_vllm.sh <key> [seed]}
SEED=${2:-}   # optional: overrides the per-request seed (sampled rows) and suffixes the output name
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
AUDIT=$REPO/output/ttp_eval/table1_vllm/prompts/summary.json
export VLLM_OLLAMA_PARITY=0

EXPORTS=$(python3 - "$REPO/jobs/table1_models.json" "$AUDIT" "$KEY" <<'EOF'
import json, shlex, sys
cfg = json.load(open(sys.argv[1]))["models"][sys.argv[3]]
audit = json.load(open(sys.argv[2])).get(sys.argv[3])
if not audit or "needs_merge" not in audit:
    sys.exit(f"no prompt audit for {sys.argv[3]} in {sys.argv[2]}")
if audit.get("revision") != cfg["revision"]:
    sys.exit(f"{sys.argv[3]}: prompt audit is for revision {audit.get('revision')}, config has {cfg['revision']}; re-run the audit")
if not audit["needs_merge"] and not audit.get("system_text_kept"):
    sys.exit(f"{sys.argv[3]}: chat template drops the system message; refusing to run")
server = []
if cfg.get("reasoning_parser"): server += ["--reasoning-parser", cfg["reasoning_parser"]]
if cfg.get("dtype"): server += ["--dtype", cfg["dtype"]]
server += cfg.get("server_args", [])
env = {
    "VLLM_HF_REPO": cfg["repo"], "VLLM_HF_REVISION": cfg["revision"], "VLLM_MODEL": sys.argv[3],
    "VLLM_MAX_MODEL_LEN": str(cfg["max_model_len"]), "VLLM_TP": str(cfg["gpus"]),
    "VLLM_SERVER_EXTRA_JSON": json.dumps(server), "VLLM_EXTRA_BODY": json.dumps(cfg.get("extra_body", {})),
    "TTP_MERGE_SYSTEM": "1" if audit["needs_merge"] else "0",
    "TEMPERATURE": str(cfg.get("temperature", 0.0)), "ORIGINAL": cfg.get("original") or "",
}
env.update(cfg.get("env", {}))   # per-model environment, e.g. attention backend
for k, v in env.items(): print(f"export {k}={shlex.quote(v)}")
EOF
) || { echo "ERROR: model config / prompt audit check failed for $KEY"; exit 1; }
eval "$EXPORTS"
if [[ -n "$SEED" ]]; then
    export VLLM_EXTRA_BODY=$(python3 -c "import json, os; d = json.loads(os.environ['VLLM_EXTRA_BODY']); d['seed'] = int('$SEED'); print(json.dumps(d))")
    export ORIGINAL=""   # seed replicates are summarised separately (mean +- sd), not vs the original row
fi
echo "key=$KEY seed=${SEED:-config} merge_system=$TTP_MERGE_SYSTEM temperature=$TEMPERATURE extra_body=$VLLM_EXTRA_BODY"

TITLE=ttp_eval_${KEY}_vllm${SEED:+_s$SEED}
prev_bad=-1
for attempt in 1 2 3; do
    echo "=== attempt $attempt"
    source $REPO/jobs/vllm_server.sh
    cd $REPO
    python run.py section-4-2 --provider vllm --model "$KEY" --title "$TITLE" --temperature "$TEMPERATURE" --workers 32 || true
    n_bad=$(python -c "import pandas as pd; d = pd.read_csv('output/ttp_eval/$TITLE.csv'); print(int((d.status != 'success').sum()))" 2>/dev/null || echo 393)
    echo "rows not successful: $n_bad"
    if [[ "$n_bad" == 0 ]]; then break; fi
    # Same failures again (e.g. pages longer than the context window): retrying cannot help.
    if [[ "$n_bad" == "$prev_bad" ]]; then echo "same $n_bad rows failed twice; not retrying"; break; fi
    prev_bad=$n_bad
    echo "attempt $attempt incomplete; restarting vLLM and rerunning"
    kill $VLLM_PID 2>/dev/null || true; wait $VLLM_PID 2>/dev/null || true
done
if [[ -n "$ORIGINAL" ]]; then   # rows added in the rerun (no original Table 1 run) have no comparison
    python auxiliary/stats/paired_bootstrap.py "output/ttp_eval/$ORIGINAL.csv" "output/ttp_eval/$TITLE.csv" \
        --out "output/ttp_eval/table1_vllm/${KEY}_vs_original.json"
fi
