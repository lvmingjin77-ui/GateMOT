<div align="center">

# GateMOT: Q-Gated Attention <br>for Dense Multi-Object Tracking

Mingjin Lv<sup>1</sup>, Zelin Liu<sup>1</sup>, Feifei Shao<sup>2</sup>, Yi-Ping Phoebe Chen<sup>3</sup>, Junqing Yu<sup>1</sup>, Wei Yang<sup>1</sup>, Zikai Song<sup>1,✉</sup>

<sup>1</sup>Huazhong University of Science and Technology &nbsp; <sup>2</sup>Zhejiang University &nbsp; <sup>3</sup>La Trobe University

<a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-2f80ed?style=flat-square" alt="License"></a>
<img src="https://img.shields.io/badge/PyTorch-2.4-ee4c2c?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
<img src="https://img.shields.io/badge/Python-3.8-3776ab?style=flat-square&logo=python&logoColor=white" alt="Python 3.8">

<a href="#tldr">TL;DR</a> ·
<a href="#results">Results</a> ·
<a href="#quick-start">Quick start</a> ·
<a href="#datasets">Run by dataset</a> ·
<a href="#evaluation">Evaluation</a> ·
<a href="#faq">FAQ</a> ·
<a href="#documentation">Docs</a>

</div>

---

<a id="tldr"></a>

## 💡 TL;DR

> 🐝 *Hundreds of tiny, look-alike bees in one frame. Which cues should each head look at?*

In full self-attention, each query asks **“Who looks like me?”** At 608 × 1088 and stride 4, answering that question takes 1.71 billion pairwise scores per attention map. In GateMOT, each query asks **“What should I let through?”**

**Q-Gated Attention (Q-Attention)** turns the query into a gate on key features. Detection, motion estimation and re-identification each learn their own gate on a shared feature map. Nearby locations can share a motion cue while keeping their own appearance details through an ungated value path.

<p align="center">
  <img src="assets/attention-comparison.png" width="900" alt="Q-Attention gates keys locally and fuses them with center values. Self-attention scores every query–key pair.">
</p>

| Idea | What it does |
|:---|:---|
| 🎯 **Task-specific gates** | Each prediction head selects cues independently at every location and channel. |
| 🧵 **Center details** | Even when two windows pick the same maximum, each center keeps its own value. |
| 🗺️ **Linear cost** | Overlapping windows reuse gated keys. At fixed channel width, the cost grows linearly with the number of locations. |

<details>
<summary><b>🔬 A closer look at Q-Attention</b></summary>

<p align="center">
  <img src="assets/q-attention.png" width="800" alt="A sigmoid gate scales each key before max pooling. The value bypasses both operations and joins the pooled key before fusion.">
</p>

```text
V = Wv(X)      K = Wk(X)      G = sigmoid(Wq(X))
Y = BN( Conv1x1( concat( V, MaxPool3x3(G ⊙ K) ) ) )
```

The gate acts before pooling, so it can change which location wins in a 3 × 3 neighborhood. The value bypasses both operations. See the [PyTorch block](src/lib/model/networks/base_model.py#L15-L54) and [implementation notes](docs/IMPLEMENTATION.md#q-attention).

</details>

<details>
<summary><strong>🎬 Follow a track from one frame to the next</strong></summary>

<p align="center">
  <img src="assets/gatemot.png" width="900" alt="GateMOT encodes two frames and the previous center heatmap. Parallel prediction heads supply detections, motion and appearance to the online tracker.">
</p>

The [tracker](src/lib/tracker_zoo/dctrack.py#L111) projects each detection back one frame and matches it to active tracks by overlap. For remaining detections, it uses appearance similarity and a geometric check to recover lost tracks. Updated centers form the heatmap for the next frame.

</details>

<a id="results"></a>

## 📊 Results

### From hives to dance floors

Our latest manuscript reports the following test results. We trained one model per dataset using only its training split. On MOT17 and MOT20, GateMOT uses its own detections (the private detection protocol).

| Dataset | Encoder | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | DetA ↑ | IDs ↓ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 🐝 BEE24 | DLA-34 | **48.4** | 67.8 | 64.5 | 44.7 | — | 1,058 |
| 🚶 MOT17 | DLA-34 | **66.8** | 80.8 | 82.7 | 68.4 | 65.6 | — |
| 👥 MOT20 | DLA-34 | **66.7** | 77.8 | 82.7 | 69.3 | 64.4 | — |
| 🏀 SportsMOT | DLA-60 | **87.0** | 98.1 | 94.4 | 84.0 | 90.2 | — |
| 💃 DanceTrack | DLA-34 | **69.7** | 91.8 | 74.4 | 59.1 | 82.2 | — |

The `IDs` column counts identity switches. A dash marks a metric we did not report for that dataset.

### ⚖️ Swap the head, keep the encoder

For this **MOT17 validation** experiment, we trained on the first half of each training sequence and scored the second half. All runs used DLA-34, one block per prediction head and 608 × 1088 inputs. FPS covers the entire network, including the encoder. We measured it on a server with two NVIDIA V100 GPUs.

| Prediction head | MOT17-val HOTA ↑ | FPS ↑ |
|:---|---:|---:|
| Convolution | 60.2 | **14.8** |
| Self-attention | 63.0 | 4.6 |
| Deformable attention | 63.8 | 11.8 |
| Linear attention | 63.5 | 12.5 |
| **Q-Gated Attention** | **64.4** | 13.3 |

On **MOT17-val**, Q-Attention delivers **2.89× the throughput** of self-attention and gains **1.4 HOTA points**. Compared with convolution, it gains **4.2 HOTA points** at a cost of **1.5 FPS**.

<a id="quick-start"></a>

## 🚀 Quick start

### Installation

Run the commands from a Linux shell with Conda and a C/C++ compiler. The training setup uses Python 3.8, PyTorch 2.4.1 and CUDA 12.1.

```bash
git clone https://github.com/lvmingjin77-ui/GateMOT.git
cd GateMOT
conda create -n gatemot python=3.8 -y
conda activate gatemot
python -m pip install torch==2.4.1 torchvision==0.19.1 --index-url https://download.pytorch.org/whl/cu121
python -m pip install numpy==1.24.4 Cython==3.1.3 setuptools wheel
python -m pip install --no-build-isolation -r requirements.txt
```

<a id="trackeval-setup"></a>

#### TrackEval for local scoring (optional)

```bash
python -m pip install tabulate==0.9.0
git clone https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval
git -C third_party/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
```

You can skip this step if you only need to generate tracks.

<details>
<summary><b>🧪 Try Q-Attention on the CPU without a dataset</b></summary>

From the repository root, try a random feature map. The block changes the channel count and keeps the spatial grid intact.

```bash
python - <<'PY'
import torch
from src.lib.model.networks.base_model import QAttention

head = QAttention(64, 256).eval()
with torch.no_grad():
    y = head(torch.randn(1, 64, 32, 48))
print(tuple(y.shape))  # (1, 256, 32, 48)
PY
```

Run `python tests/test_tip.py -v` to check the prediction heads, loss and tracker on synthetic data. The tests include a two-frame training step and a track that disappears and comes back.

</details>

<a id="datasets"></a>

## 🗂️ Prepare the data

Click a dataset name to get the data, or use **Commands** to jump to its scripts and examples.

| Dataset | Commands | Training script | Test script | Local validation |
|:---|:---|:---|:---|:---|
| [BEE24](https://holmescao.github.io/datasets/BEE24) | [Run BEE24](#run-bee24) | [`train_bee.sh`](scripts/train_bee.sh) | [`test_bee.sh`](scripts/test_bee.sh) | [Temporal split](#temporal-split) |
| [MOT17](https://motchallenge.net/data/MOT17/) | [Run MOT17](#run-mot17) | [`train_mot17.sh`](scripts/train_mot17.sh) | [`test_mot17.sh`](scripts/test_mot17.sh) | [Temporal split](#temporal-split) |
| [MOT20](https://motchallenge.net/data/MOT20/) | [Run MOT20](#run-mot20) | [`train_mot20.sh`](scripts/train_mot20.sh) | [`test_mot20.sh`](scripts/test_mot20.sh) | [Temporal split](#temporal-split) |
| [SportsMOT](https://github.com/MCG-NJU/SportsMOT) | [Run SportsMOT](#run-sportsmot) | [`train_sports.sh`](scripts/train_sports.sh) | [`test_sports.sh`](scripts/test_sports.sh) | [Official split](#official-split) |
| [DanceTrack](https://github.com/DanceTrack/DanceTrack) | [Run DanceTrack](#run-dancetrack) | [`train_dance.sh`](scripts/train_dance.sh) | [`test_dance.sh`](scripts/test_dance.sh) | [Official split](#official-split) |

Set `DATA_ROOT` to the absolute path of the folder containing the splits. Each sequence needs numbered `.jpg` frames in `img1/`. For labeled splits, keep the original comma-separated MOT annotations in `gt/gt.txt`.

```text
$DATA_ROOT/
├── train/<sequence>/
│   ├── img1/000001.jpg
│   └── gt/gt.txt
├── val/<sequence>/...                 # SportsMOT and DanceTrack
├── test/<sequence>/img1/000001.jpg
└── annotations/                       # created by prepare_data.sh
    ├── train.json
    └── test.json
```

Each example runs [`prepare_data.sh`](scripts/prepare_data.sh). It writes one JSON index per split under `annotations/` and leaves the images and labels in place. For details on label fields and sequence filtering, see the [data format guide](docs/DATA_AND_TRAINING.md#directory-layout).

**Check the conversion counts.** Every split should have images. Training should also have annotations and identities. The converter skips test labels, so `0 annotations` is expected.

## 🏃 Train and test

From the repository root, run the block for your dataset in one shell. Replace `/path/to/` with your local path. Each example trains on the full `train/` split and tracks `test/`. On one GPU, set `NUM_GPUS=1` and adjust [the global batch size](docs/DATA_AND_TRAINING.md#training-settings) if needed.

**Before training**, put the [DLA ImageNet initialization](pretrain/README.md) in `pretrain/`. Use `dla60-24839fc4.pth` for SportsMOT and `dla34-ba72cf86.pth` for the other four datasets.

<a id="run-bee24"></a>

### 🐝 BEE24 · DLA-34

Use `bee24` for conversion and the `bee` scripts for training and testing. Keep the original sequence names so the result files match the annotations.

```bash
# Prepare
export DATASET=bee24 DATA_ROOT="/path/to/BEE24"
bash scripts/prepare_data.sh bee24 --splits train test

# Train
ANN_NAME=train NUM_GPUS=2 bash scripts/train_bee.sh

# Test
export LOAD_MODEL=exp/tracking.ctdet/bee24_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/bee24_test
bash scripts/test_bee.sh --output_dir "$TRACKERS_FOLDER"
```

<a id="run-mot17"></a>

### 🚶 MOT17 · DLA-34

Keep the `*-FRCNN` folders in both splits. The converter skips the duplicate `DPM` and `SDP` videos. GateMOT predicts its own detections and ignores `det.txt`.

```bash
# Prepare
export DATASET=mot17 DATA_ROOT="/path/to/MOT17"
bash scripts/prepare_data.sh mot17 --splits train test

# Train
ANN_NAME=train NUM_GPUS=2 bash scripts/train_mot17.sh

# Test
export LOAD_MODEL=exp/tracking.ctdet/mot17_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/mot17_test
bash scripts/test_mot17.sh --output_dir "$TRACKERS_FOLDER"
```

<a id="run-mot20"></a>

### 👥 MOT20 · DLA-34

Keep the original sequence names, such as `MOT20-01`. For both MOT17 and MOT20, conversion keeps marked pedestrian boxes for training.

```bash
# Prepare
export DATASET=mot20 DATA_ROOT="/path/to/MOT20"
bash scripts/prepare_data.sh mot20 --splits train test

# Train
ANN_NAME=train NUM_GPUS=2 bash scripts/train_mot20.sh

# Test
export LOAD_MODEL=exp/tracking.ctdet/mot20_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/mot20_test
bash scripts/test_mot20.sh --output_dir "$TRACKERS_FOLDER"
```

<a id="run-sportsmot"></a>

### 🏀 SportsMOT · DLA-60

Point `DATA_ROOT` at the inner `dataset/` folder. SportsMOT uses DLA-60 and trains on `train/` only. Keep `val/` separate for local scoring.

```bash
# Prepare
export DATASET=sportsmot DATA_ROOT="/path/to/SportsMOT/dataset"
bash scripts/prepare_data.sh sportsmot --splits train test

# Train
ANN_NAME=train NUM_GPUS=2 bash scripts/train_sports.sh

# Test
export LOAD_MODEL=exp/tracking.ctdet/sportsmot_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/sportsmot_test
bash scripts/test_sports.sh --output_dir "$TRACKERS_FOLDER"
```

<a id="run-dancetrack"></a>

### 💃 DanceTrack · DLA-34

Keep the eight-digit frame names, such as `train/dancetrack0001/img1/00000001.jpg`. Use the official `val/` split for local scoring.

```bash
# Prepare
export DATASET=dancetrack DATA_ROOT="/path/to/DanceTrack"
bash scripts/prepare_data.sh dancetrack --splits train test

# Train
ANN_NAME=train NUM_GPUS=2 bash scripts/train_dance.sh

# Test
export LOAD_MODEL=exp/tracking.ctdet/dancetrack_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/dancetrack_test
bash scripts/test_dance.sh --output_dir "$TRACKERS_FOLDER"
```

### Where to find your results

Training writes `model_last.pth` and `run_config.json` under `exp/tracking.ctdet/<experiment>/`. The paths above assume the default seed of 317 and Q-Attention. If you change the experiment name, use the matching path for `LOAD_MODEL`.

Testing writes one `<sequence>.txt` file per video and an `evaluation_config.json` file in `$TRACKERS_FOLDER`. To repeat a run, choose a fresh output folder. To test an existing run, prepare the test split and set `LOAD_MODEL` to your trained model before running the test command.

<a id="evaluation"></a>

## 📏 Local evaluation

[Install TrackEval](#trackeval-setup) once to compute HOTA, MOTA and IDF1. Local scoring needs ground truth for every sequence. For a hidden test split, the test command produces tracks only. Use the validation protocol below for local comparisons.

<a id="temporal-split"></a>

### BEE24, MOT17 and MOT20

Set `DATASET` and `DATA_ROOT` using the first line of the matching example. This protocol only needs `train/`. Train a separate model on the first half of each video and evaluate it on the second half. A model trained on all frames has already seen the validation data.

```bash
bash scripts/prepare_data.sh "$DATASET" --splits halftrain halfval
ANN_NAME=halftrain NUM_GPUS=2 bash scripts/train.sh "$DATASET"

export LOAD_MODEL="exp/tracking.ctdet/${DATASET}_halftrain_tip_qattn_s317/model_last.pth"
export SPLIT=halfval TRACKERS_FOLDER="results/${DATASET}_halfval"
bash scripts/test.sh "$DATASET" --output_dir "$TRACKERS_FOLDER"
bash scripts/eval_hota.sh
```

<a id="official-split"></a>

### SportsMOT and DanceTrack

Use the model trained on `train/` above. Keep `DATASET`, `DATA_ROOT` and `LOAD_MODEL` set for the same dataset. If you only have labeled data, prepare `--splits train` above and skip test inference. The next command prepares `val/`.

```bash
bash scripts/prepare_data.sh "$DATASET" --splits val
export SPLIT=val TRACKERS_FOLDER="results/${DATASET}_val"
bash scripts/test.sh "$DATASET" --output_dir "$TRACKERS_FOLDER"
bash scripts/eval_hota.sh
```

TrackEval writes metrics to `${TRACKERS_FOLDER}_eval_${SPLIT}/trackers/`. If you have test labels, you can also run `bash scripts/eval_hota.sh` immediately after the test command with the same environment. See the [evaluation guide](docs/DATA_AND_TRAINING.md#evaluation) for details.

<a id="faq"></a>

## 🙋 FAQ

<details>
<summary><b>Can I still pass a dataset name to the shared scripts?</b></summary>

Yes. `bash scripts/train.sh dancetrack` runs [train_dance.sh](scripts/train_dance.sh), and `bash scripts/test.sh dancetrack` runs [test_dance.sh](scripts/test_dance.sh). Both forms accept the same environment variables and command-line options.

</details>

<details>
<summary><b>How do I run the Conv baseline?</b></summary>

Set `USE_QATTN=0` for both training and tracking. The [decoder settings](scripts/decoder_args.sh) select the convolutional head. Give the baseline its own results directory.

</details>

<details>
<summary><strong>Why does MOT17 use only the FRCNN folders?</strong></summary>

MOT17 ships three copies of each video, one per detector. GateMOT predicts its own detections, so the converter reads the images and annotations once and skips the duplicate sequences.

</details>

<a id="documentation"></a>

## 📚 Documentation

| Topic | Guide |
|:---|:---|
| Data preparation, training and tracking | [Dataset guide](docs/DATA_AND_TRAINING.md#main-experiments) |
| Local validation and HOTA scoring | [Validation splits](docs/DATA_AND_TRAINING.md#optional-validation) · [TrackEval](docs/DATA_AND_TRAINING.md#evaluation) |
| Q-Attention, losses and association | [Implementation](docs/IMPLEMENTATION.md) |
| Tracking videos | [Demo script](scripts/demo.sh) |

## 📜 License

GateMOT is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party credits. Each dataset has its own terms of use.

## 🙏 Acknowledgements

We thank the authors of [CenterTrack](https://github.com/xingyizhou/CenterTrack), [DLA](https://github.com/ucbdrive/dla), [FairMOT](https://github.com/ifzhang/FairMOT), [ByteTrack](https://github.com/FoundationVision/ByteTrack) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) for sharing their work.
