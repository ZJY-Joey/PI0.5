#!/usr/bin/env bash
# Individual offline steps. No default action starts training or talks to a robot.
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)"
export PYTHONPATH="$repo/src:$repo/packages/openpi-client/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_MODE=disabled PYTHONDONTWRITEBYTECODE=1
usage() {
    cat <<'HELP'
run.sh infer --checkpoint DIR --observation IN.npz [--output OUT.npy]  predict one chunk offline
run.sh list                           list reviewed sessions and model hashes
run.sh prepare [--session-id ID ...]  import reviewed recordings with matching PARENT
run.sh features [--batch 32]          freeze and cache SigLIP from PI05_BASE/model.safetensors
run.sh value [--epochs 8 --folds 5]   train Value heads only, grouped by placement
run.sh label [--quantile 0.6]         label observations and action windows
run.sh check                          validate PARENT and load one labeled batch
run.sh train | resume                 fine-tune the policy, or resume its latest numeric step
Use absolute RECORDINGS, RUN and PARENT paths. See examples/ur10e_recap/REAL.md.
HELP
}
step="${1:-help}"
shift || true
case "$step" in
    infer) exec python -m openpi.training.recap.real.infer "$@" ;;
    list) exec python -m openpi.training.recap.real.prepare "${RECORDINGS:?set RECORDINGS}" --list-sessions ;;
    prepare|features|value|label|check|train|resume) ;;
    help|-h|--help) usage; exit 0 ;;
    *) usage >&2; exit 2 ;;
esac
: "${RUN:?set RUN to a new experiment directory}"
export RECAP_REAL="$RUN/real" RECAP_LABELS="$RUN/labels"
case "$step" in
    prepare)
        exec python -m openpi.training.recap.real.prepare "${RECORDINGS:?set RECORDINGS}" "$RECAP_REAL" \
            --parent "${PARENT:?set PARENT to the exact collection checkpoint}" "$@"
        ;;
    features)
        exec python -m openpi.training.recap.real.vision "$RECAP_REAL" \
            "${PI05_BASE:?set PI05_BASE to dense pi05_base_torch}/model.safetensors" "$RUN/features" "$@"
        ;;
    value)
        exec python -m openpi.training.recap.real.siglip_value "$RECAP_REAL" "$RUN/features" "$RUN/value" "$@"
        ;;
    label)
        exec python -m openpi.training.recap.real.label "$RECAP_REAL" "$RUN/value" "$RECAP_LABELS" \
            --features "$RUN/features" "$@"
        ;;
    check)
        exec python -m openpi.training.recap.real.preflight "${PARENT:?set PARENT}" --batch-size "${BATCH_SIZE:-16}" "$@"
        ;;
    train|resume)
        launcher=(python)
        if (( ${NPROC_PER_NODE:-1} > 1 )); then
            launcher=(torchrun --master-addr 127.0.0.1 --master-port "${MASTER_PORT:-29642}" --nproc-per-node "$NPROC_PER_NODE")
        fi
        extra=()
        if [[ "$step" == resume ]]; then extra+=(--resume); fi
        exec "${launcher[@]}" "$repo/scripts/train_pytorch.py" pi05_ur10e_yellow_real_recap \
            --pytorch-weight-path "${PARENT:?set PARENT}" --checkpoint-base-dir "$RUN/checkpoints" \
            --exp-name "${EXP_NAME:-round1}" --batch-size "${BATCH_SIZE:-16}" --num-train-steps "${STEPS:-1500}" \
            --lr-schedule.decay-steps "${STEPS:-1500}" "${extra[@]}" "$@"
        ;;
esac
