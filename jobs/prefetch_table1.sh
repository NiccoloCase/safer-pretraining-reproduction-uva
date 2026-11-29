#!/bin/bash
# Download the pinned Table 1 checkpoints (jobs/table1_models.json) into the scratch HF cache on a
# CPU (staging) node. Entries without a pinned revision (e.g. pending gated access) are skipped.
#SBATCH --job-name=prefetch_t1
#SBATCH --partition=staging
#SBATCH --cpus-per-task=8
#SBATCH --time=06:00:00
#SBATCH --output=/scratch-shared/spunzo/safer_pretraining/logs/%x_%j.out

set -euo pipefail
BASE=/scratch-shared/spunzo/safer_pretraining
REPO=/gpfs/home4/spunzo/safer-pretraining-reproduction-uva
module purge
module load 2024 Python/3.12.3-GCCcore-13.3.0
source $BASE/venv/bin/activate
set -a; source $REPO/.env; set +a
export HF_HOME=$BASE/hf_cache

python - "$REPO/jobs/table1_models.json" "${@}" <<'EOF'
import json, sys, time
from huggingface_hub import snapshot_download
cfg = json.load(open(sys.argv[1]))["models"]
only = set(sys.argv[2:])
for key, m in cfg.items():
    if only and key not in only:
        continue
    if not all(c in "0123456789abcdef" for c in m["revision"]) or len(m["revision"]) != 40:
        print(f"skip {key}: revision {m['revision']}", flush=True); continue
    t0 = time.time()
    p = snapshot_download(m["repo"], revision=m["revision"], ignore_patterns=m.get("ignore_patterns"), max_workers=8)
    print(f"{key}: {p} ({time.time() - t0:.0f}s)", flush=True)
EOF
du -sh $HF_HOME/hub
