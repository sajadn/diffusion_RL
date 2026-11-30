#!/usr/bin/env bash
# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#SBATCH --nodes=16
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --mem=0
#SBATCH --time=04:00:00
# Submit four invocations with afterany dependencies and one shared campaign directory.
set -euo pipefail
leg=${1:?Set leg 1 through 4}
campaign=${2:?Set the prepared campaign directory}
mode=${3:-run}
[[ "$leg" =~ ^[1-4]$ && "$campaign" == /* ]]
[[ "$mode" == run || "$mode" == preflight ]]
if [[ "$mode" == run ]]; then
  [[ "$SLURM_NNODES" == 16 ]]
fi
source /lustre/fsw/portfolios/coreai/users/snorouzi/RL-Rebase/RL-research/research/just_grpo/tools/math_code_vllm_20261028/env.sh
export REPO_DIR=/lustre/fsw/portfolios/coreai/users/snorouzi/RL-Rebase/RL-research
export RUN_ROOT="$campaign" OUTPUT_DIR="$campaign/long" LOG_DIR="$campaign/long"
export CHECKPOINT_ROOT="$OUTPUT_DIR/checkpoints" CHECKPOINT_DIR="$OUTPUT_DIR/checkpoints"
export CONFIG="$campaign/run-config.yaml" WANDB_RUN_NAME="$(basename "$campaign")"
export EOS_MASK_TRAINING=0 EXPANDABLE_SEGMENTS=false CHAIN_LEG="$leg"
unset DIFFUSION_ONLY_TRAINING SIGNED_ADVANTAGE_TRAINING POSITIVE_ONLY_ADVANTAGE_TRAINING EXPECTED_DIFFUSION_WEIGHT
mkdir -p "$OUTPUT_DIR"
"$POLICY_PYTHON" -I - <<'PREFLIGHT'
import hashlib
import json
import os
from pathlib import Path

root = Path(os.environ['RUN_ROOT'])
manifest = json.loads((root / 'manifest.json').read_text())
for path, expected in manifest['files'].items():
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
        raise SystemExit(f'Source/config changed since preparation: {path}')
leg = int(os.environ['CHAIN_LEG'])
checkpoints = Path(os.environ['CHECKPOINT_ROOT'])
steps = [p for p in checkpoints.glob('step_*') if p.name[5:].isdigit()]
receipt = {'leg': leg, 'full_sequence_training': True, 'additional_metric_names': manifest['additional_metric_names']}
if leg == 1:
    if list(checkpoints.glob('step_*')):
        raise SystemExit('Leg 1 requires a fresh checkpoint directory')
    receipt['resume_step'] = None
else:
    completed = [p for p in steps if (p / 'training_info.json').is_file()]
    if not completed:
        raise SystemExit('Continuation requires a finalized checkpoint; refusing a fresh restart')
    latest = max(completed, key=lambda p: int(p.name[5:]))
    info = json.loads((latest / 'training_info.json').read_text())
    step = info['total_steps']
    if step < 1 or step != int(latest.name[5:]):
        raise SystemExit('Invalid completed optimizer-update checkpoint')
    weights = latest / 'policy/weights/iter_0000000'
    required = [latest / 'config.yaml', latest / 'train_dataloader.pt', weights / '.metadata',
                latest / 'policy/weights/latest_train_state.pt']
    if not all(p.is_file() for p in required) or not list(weights.glob('*.distcp')):
        raise SystemExit(f'Checkpoint missing saved training state or weight shards: {latest}')
    receipt.update(resume_step=step, checkpoint=str(latest))
    if step >= manifest['max_num_steps']:
        receipt['already_complete'] = True
    else:
        url = (Path(os.environ['OUTPUT_DIR']) / 'wandb_url.txt').read_text().strip()
        run_id = url.rstrip('/').rsplit('/', 1)[-1]
        if not run_id or not url.startswith('https://wandb.ai/'):
            raise SystemExit('Continuation requires the original W&B run URL')
        receipt['wandb_run_id'] = run_id
        (Path(os.environ['OUTPUT_DIR']) / 'resume-wandb-id.txt').write_text(run_id + '\n')
name = os.environ.get('SLURM_JOB_ID', 'preflight')
(Path(os.environ['OUTPUT_DIR']) / f'leg-{leg}-preflight-{name}.json').write_text(json.dumps(receipt, indent=2) + '\n')
print(json.dumps(receipt), flush=True)
if receipt.get('already_complete'):
    (Path(os.environ['OUTPUT_DIR']) / 'training-complete').touch()
PREFLIGHT
if [[ "$mode" == preflight ]]; then
  exit 0
fi
if [[ -f "$OUTPUT_DIR/training-complete" ]]; then
  echo 'All configured optimizer updates are complete.'
  exit 0
fi
if (( leg > 1 )); then
  export WANDB_RUN_ID WANDB_RESUME=must
  WANDB_RUN_ID=$(cat "$OUTPUT_DIR/resume-wandb-id.txt")
fi
port_base=$((18000 + SLURM_JOB_ID % 1000 * 20))
export PORT=$port_base RAY_CLIENT_SERVER_PORT=$((port_base+1)) DASHBOARD_PORT=$((port_base+2))
export NODE_MANAGER_PORT=$((port_base+3)) OBJECT_MANAGER_PORT=$((port_base+5))
export RUNTIME_ENV_AGENT_PORT=$((port_base+7)) DASHBOARD_AGENT_GRPC_PORT=$((port_base+9))
export METRICS_EXPORT_PORT=$((port_base+11)) DASHBOARD_AGENT_LISTEN_PORT=$((port_base+13))
git -C "$REPO_DIR" rev-parse HEAD > "$OUTPUT_DIR/source-commit-${SLURM_JOB_ID}.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$OUTPUT_DIR/job-id.txt"
exec bash "$REPO_DIR/research/just_grpo/tools/llada_distributed.sbatch"
