#!/usr/bin/env bash
# Sourced by train/test/demo. Public scripts default to GateMOT.
# USE_QATTN=0 selects the Conv baseline. Explicit decoder flags take precedence.
USE_QATTN=${USE_QATTN:-1}
for arg in "$@"; do
  if [[ "$arg" == --use_qattn ]]; then
    USE_QATTN=1
  elif [[ "$arg" == --use_conv ]]; then
    USE_QATTN=0
  fi
done
DECODER_ARGS=(--head_kernel 3)
case "$USE_QATTN" in
  1) DECODER=qattn; DECODER_ARGS+=(--use_qattn) ;;
  0) DECODER=conv; DECODER_ARGS+=(--use_conv) ;;
  *) echo "USE_QATTN must be 1 (GateMOT) or 0 (Conv)" >&2; exit 2 ;;
esac

DECODER="tip_${DECODER}"
MOTION_COST=0.70
APP_COST=0.40
WARMUP=3
case "${DATASET:-mot17}" in
  bee24) MOTION_COST=0.80; APP_COST=0.50; WARMUP=2 ;;
  dancetrack) APP_COST=0.30 ;;
esac
DECODER_ARGS+=(--motion_cost_limit "$MOTION_COST" --app_cost_limit "$APP_COST"
               --weight_decay 1e-4 --warmup_epochs "$WARMUP"
               --shift 0.10 --scale 0.40)
