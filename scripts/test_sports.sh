#!/usr/bin/env bash
# DATA_ROOT=/path/to/SportsMOT/dataset LOAD_MODEL=/path/to/model.pth bash scripts/test_sports.sh
# Defaults to the test set. Use SPLIT=val for local validation.
set -euo pipefail
DATASET=sportsmot
source "$(dirname "${BASH_SOURCE[0]}")/lib/test_env.sh"

python src/test.py \
  "${DECODER_ARGS[@]}" \
  --load_model "$LOAD_MODEL" \
  --track_thresh 0.4 --new_thresh 0.4 --max_age 30 \
  --num_classes 1 --input_h 608 --input_w 1088 \
  --K 100 --num_head_conv 1 \
  --pre_hm --hungarian --wh --arch dla60 \
  --custom_dataset_img_path "${DATA_ROOT}/${IMG_SPLIT}" \
  --custom_dataset_ann_path "${DATA_ROOT}/annotations/${SPLIT}.json" \
  "$@"
