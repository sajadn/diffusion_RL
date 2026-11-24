#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --mem=0
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=128
#SBATCH --time=02:00:00
set -euo pipefail
source /lustre/fsw/portfolios/coreai/users/snorouzi/RL-Rebase/RL-research/research/just_grpo/tools/math_code_vllm_20261028/env.sh
stage=${1:?smoke or long}
task=${2:?math, math7500, code, or gsm8k}
variant=${3:?plain, diffaux, diffaux015, diffaux02, diffaux03, diffaux05, diffaux_all, diffaux015_all, diffaux02_all, or diffaux03_all}
leg=${4:-0}
run_tag=${5:-}
# Optional target override for fresh runs and checkpoint continuations.
max_steps=${6:-300}
[[ "$max_steps" =~ ^[1-9][0-9]*$ ]]
if [[ "$max_steps" != 300 ]]; then
  [[ "$stage" == long ]]
fi
if [[ -n "$run_tag" ]]; then
  [[ "$run_tag" =~ ^[A-Za-z0-9_-]+$ ]]
fi
case "$stage" in
  smoke) nodes=2; size=2n8g ;;
  long) nodes=16; size=16n8g ;;
  *) exit 2 ;;
esac
[[ "$SLURM_NNODES" == "$nodes" ]]
case "$task" in
  math) recipe="just_grpo-math-llada8b-canvas256-${size}-vllm-${stage}" ;;
  math7500)
    [[ "$stage" == long ]]
    [[ "$variant" == plain || "$variant" == diffaux ]]
    export LLADA_MATH7500_DATA_DIR="${LLADA_MATH7500_DATA_DIR:-/lustre/fsw/portfolios/coreai/users/snorouzi/datasets/llada_math7500_20261030}"
    test -s "$LLADA_MATH7500_DATA_DIR/manifest.json"
    recipe="just_grpo-math7500-llada8b-canvas256-${size}-vllm-${stage}"
    ;;
  code) recipe="just_grpo-acecode-llada8b-${size}-vllm-humaneval-${stage}" ;;
  gsm8k)
    [[ "$stage" == long ]]
    recipe="just_grpo-gsm8k-llada8b-canvas256-${size}-vllm-${stage}"
    ;;
  *) exit 2 ;;
esac
case "$variant" in
  plain) ;;
  diffaux) recipe+=-diffaux ;;
  diffaux_all|diffaux015_all|diffaux02_all|diffaux03_all)
    [[ "$stage" == long && "$task" == code ]]
    recipe+="-${variant%_all}-allsamples"
    ;;
  diffaux015)
    [[ "$stage" == long && "$task" == code ]]
    recipe+="-$variant"
    ;;
  diffaux02)
    [[ "$task" == gsm8k || ( "$task" == code && "$stage" == long ) ]]
    recipe+="-$variant"
    ;;
  diffaux03|diffaux05)
    [[ "$stage" == long ]]
    [[ "$variant" != diffaux05 || "$task" != gsm8k ]]
    recipe+="-$variant"
    ;;
  *) exit 2 ;;
esac
export OUTPUT_DIR="$RUN_ROOT/${task}_${variant}/$stage${run_tag:+_$run_tag}"
if [[ "$stage" == smoke ]]; then
  export OUTPUT_DIR="${OUTPUT_DIR}_${SLURM_JOB_ID}"
fi
mkdir -p "$OUTPUT_DIR"
export LOG_DIR="$OUTPUT_DIR" CHECKPOINT_ROOT="$OUTPUT_DIR/checkpoints"
export CONFIG="$REPO_DIR/research/just_grpo/configs/recipes/$recipe.yaml"
if [[ "$max_steps" != 300 ]]; then
  # Retain the checkpoint scheduler when extending the training horizon.
  printf 'defaults: %s\n\ngrpo:\n  max_num_steps: %s\npolicy:\n  megatron_cfg:\n    scheduler:\n      use_checkpoint_opt_param_scheduler: true\n' "$CONFIG" "$max_steps" > "$OUTPUT_DIR/continuation-config-${SLURM_JOB_ID}.yaml"
  export CONFIG="$OUTPUT_DIR/continuation-config-${SLURM_JOB_ID}.yaml"
fi
if [[ "$stage" == smoke ]]; then
  printf 'defaults: %s\n\njust_grpo:\n  max_generation_kl: 0.001\n' "$CONFIG" > "$OUTPUT_DIR/smoke-config.yaml"
  export CONFIG="$OUTPUT_DIR/smoke-config.yaml"
elif [[ "$leg" != 0 ]]; then
  step=$("$POLICY_PYTHON" -I - <<'CHECKPOINT'
import json, os
from pathlib import Path
root = Path(os.environ["CHECKPOINT_ROOT"])
complete = [p for p in root.glob("step_*") if p.name[5:].isdigit() and (p / "training_info.json").is_file()]
if not complete:
    raise SystemExit("Continuation requires a finalized checkpoint")
p = max(complete, key=lambda x: int(x.name[5:]))
step = json.loads((p / "training_info.json").read_text())["total_steps"]
if step < 1:
    raise SystemExit("Continuation requires a completed optimizer update")
print(step)
CHECKPOINT
  )
  if (( step >= max_steps )); then
    echo "All $max_steps updates are complete."
    exit 0
  fi
  test -s "$OUTPUT_DIR/wandb_url.txt"
  export WANDB_RUN_ID WANDB_RESUME=must
  WANDB_RUN_ID=$(awk -F/ '{print $NF}' "$OUTPUT_DIR/wandb_url.txt")
elif compgen -G "$CHECKPOINT_ROOT/step_*" >/dev/null; then
  echo "Fresh run requires an unused checkpoint directory" >&2
  exit 1
fi
if [[ "$task" == code ]]; then
  label=acecode_humaneval_mbpp
elif [[ "$task" == gsm8k ]]; then
  label=gsm8k_canvas256
else
  label=math12k_math500
fi
export WANDB_RUN_NAME="llada_${label}_${variant}_vllm_greedy_20261028${run_tag:+_$run_tag}"
if [[ "$task" == math7500 ]]; then
  export WANDB_RUN_NAME="llada_math7500train_h4math500eval_${variant}_vllm_greedy_20261030${run_tag:+_$run_tag}"
fi
port_base=$((18000 + SLURM_JOB_ID % 1000 * 20))
export PORT=$port_base RAY_CLIENT_SERVER_PORT=$((port_base+1)) DASHBOARD_PORT=$((port_base+2))
export NODE_MANAGER_PORT=$((port_base+3)) OBJECT_MANAGER_PORT=$((port_base+5))
export RUNTIME_ENV_AGENT_PORT=$((port_base+7)) DASHBOARD_AGENT_GRPC_PORT=$((port_base+9))
export METRICS_EXPORT_PORT=$((port_base+11)) DASHBOARD_AGENT_LISTEN_PORT=$((port_base+13))
git -C "$REPO_DIR" rev-parse HEAD > "$OUTPUT_DIR/source-commit-${SLURM_JOB_ID}.txt"
printf '%s\n' "$SLURM_JOB_ID" > "$OUTPUT_DIR/job-id.txt"
exec bash "$REPO_DIR/research/just_grpo/tools/llada_distributed.sbatch"
