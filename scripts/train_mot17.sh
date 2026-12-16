#!/usr/bin/env bash
# DATA_ROOT=/path/to/MOT17 NUM_GPUS=2 bash scripts/train_mot17.sh
set -euo pipefail
DATASET=mot17
source "$(dirname "${BASH_SOURCE[0]}")/lib/train_env.sh"

python -m torch.distributed.run --standalone --nproc_per_node="$NUM_GPUS" src/main.py \
  "${DECODER_ARGS[@]}" \
  --exp_id "$EXP_ID" \
  --hm_disturb 0.05 --lost_disturb 0.4 --fp_disturb 0.1 \
  --num_epochs "${NUM_EPOCHS:-70}" --num_workers 4 \
  --batch_size "${GLOBAL_BATCH:-16}" \
  --input_h 608 --input_w 1088 --num_classes 1 \
  --K 256 --lr 1.25e-4 \
  --pre_hm --optim adam --num_head_conv 1 --seed "$SEED" --wh \
  --lr_step 60 --arch dla34 \
  --flip 0.5 --aug_rot 0 --rotate 0 \
  --reid_weight 1.0 \
  --hm_weight 1 --off_weight 1 --wh_weight 0.1 \
  --tracking_weight 1 --ltrb_amodal_weight 0.1 \
  --custom_dataset_img_path "${DATA_ROOT}/train" \
  --custom_dataset_ann_path "${DATA_ROOT}/annotations/${ANN_NAME:-train}.json" \
  "$@"
