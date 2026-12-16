# GateMOT

Implementation of **GateMOT: Q-Gated Attention for Dense Multi-Object Tracking**.

## Installation

Use Linux, Python 3.8 and CUDA 12.1. Run from the repository root.

```bash
pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
pip install numpy==1.24.4 Cython==3.1.3 setuptools wheel
pip install --no-build-isolation -r requirements.txt
```

## Train and test on MOT17

Weights are not included. For training, place the ImageNet weights from [DLA](https://github.com/ucbdrive/dla) in `pretrain/`. Use `dla34-ba72cf86.pth` for MOT17, MOT20, BEE24 and DanceTrack, or `dla60-24839fc4.pth` for SportsMOT.

```bash
export DATA_ROOT=/path/to/MOT17
bash scripts/prepare_data.sh mot17
NUM_GPUS=2 bash scripts/train.sh mot17
export LOAD_MODEL=exp/tracking.ctdet/mot17_train_tip_qattn_s317/model_last.pth
bash scripts/test.sh mot17 --output_dir results/mot17_test
```

See the [dataset and evaluation guide](docs/DATA_AND_TRAINING.md). For local scoring, install [TrackEval](https://github.com/JonathonLuiten/TrackEval/tree/12c8791b303e0a0b50f753af204249e622d0281a) in `third_party/TrackEval/`.
