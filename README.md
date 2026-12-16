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

<details>
<summary><strong>📏 Set up TrackEval for local scoring</strong></summary>

```bash
git clone https://github.com/JonathonLuiten/TrackEval.git third_party/TrackEval
git -C third_party/TrackEval checkout 12c8791b303e0a0b50f753af204249e622d0281a
```

Local scoring requires ground truth for the chosen split. For hidden test labels, submit the tracking results to the benchmark's evaluation server.

</details>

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

### Data preparation, training, tracking and evaluation

Each dataset has a training script and a test script. Open either file to see its settings. The test scripts default to `SPLIT=test`.

| Dataset | Train | Test | Validation split |
|:---|:---|:---|:---|
| BEE24 | [`train_bee.sh`](scripts/train_bee.sh) | [`test_bee.sh`](scripts/test_bee.sh) | `halfval` |
| MOT17 | [`train_mot17.sh`](scripts/train_mot17.sh) | [`test_mot17.sh`](scripts/test_mot17.sh) | `halfval` |
| MOT20 | [`train_mot20.sh`](scripts/train_mot20.sh) | [`test_mot20.sh`](scripts/test_mot20.sh) | `halfval` |
| DanceTrack | [`train_dance.sh`](scripts/train_dance.sh) | [`test_dance.sh`](scripts/test_dance.sh) | `val` |
| SportsMOT | [`train_sports.sh`](scripts/train_sports.sh) | [`test_sports.sh`](scripts/test_sports.sh) | `val` |

Check the [directory layout](docs/DATA_AND_TRAINING.md#directory-layout) and [DLA setup](pretrain/README.md) first. Choose a dataset below, replace the example path and run the commands from the repository root.

<details>
<summary><b>🐝 BEE24 · DLA-34</b></summary>

For local development, you can also use the [temporal half-split](docs/DATA_AND_TRAINING.md#optional-validation).

```bash
export DATASET=bee24 DATA_ROOT=/path/to/BEE24
bash scripts/prepare_data.sh bee24 --splits train test
NUM_GPUS=2 bash scripts/train_bee.sh

export LOAD_MODEL=exp/tracking.ctdet/bee24_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/bee24_test
bash scripts/test_bee.sh --output_dir "$TRACKERS_FOLDER"
```

</details>

<details>
<summary><b>🚶 MOT17 · DLA-34</b></summary>

The converter reads the `*-FRCNN` folders once and skips duplicate copies of the same videos.

```bash
export DATASET=mot17 DATA_ROOT=/path/to/MOT17
bash scripts/prepare_data.sh mot17 --splits train test
NUM_GPUS=2 bash scripts/train_mot17.sh

export LOAD_MODEL=exp/tracking.ctdet/mot17_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/mot17_test
bash scripts/test_mot17.sh --output_dir "$TRACKERS_FOLDER"
```

</details>

<details>
<summary><b>👥 MOT20 · DLA-34</b></summary>

The default global batch size is 16, or eight images per GPU with this command.

```bash
export DATASET=mot20 DATA_ROOT=/path/to/MOT20
bash scripts/prepare_data.sh mot20 --splits train test
NUM_GPUS=2 bash scripts/train_mot20.sh

export LOAD_MODEL=exp/tracking.ctdet/mot20_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/mot20_test
bash scripts/test_mot20.sh --output_dir "$TRACKERS_FOLDER"
```

</details>

<details>
<summary><b>🏀 SportsMOT · DLA-60</b></summary>

Point `DATA_ROOT` to the `dataset/` folder. Training uses the official training split and keeps validation separate.

```bash
export DATASET=sportsmot DATA_ROOT=/path/to/SportsMOT/dataset
bash scripts/prepare_data.sh sportsmot --splits train val test
NUM_GPUS=2 bash scripts/train_sports.sh

export LOAD_MODEL=exp/tracking.ctdet/sportsmot_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/sportsmot_test
bash scripts/test_sports.sh --output_dir "$TRACKERS_FOLDER"
```

</details>

<details>
<summary><b>💃 DanceTrack · DLA-34</b></summary>

Use the official `train/`, `val/` and `test/` directories. To work with just the labeled splits, pass `--splits train val`.

```bash
export DATASET=dancetrack DATA_ROOT=/path/to/DanceTrack
bash scripts/prepare_data.sh dancetrack --splits train val test
NUM_GPUS=2 bash scripts/train_dance.sh

export LOAD_MODEL=exp/tracking.ctdet/dancetrack_train_tip_qattn_s317/model_last.pth
export SPLIT=test TRACKERS_FOLDER=results/dancetrack_test
bash scripts/test_dance.sh --output_dir "$TRACKERS_FOLDER"
```

</details>

#### Local evaluation

For a labeled split, use [TrackEval](scripts/eval_hota.sh) with the same `DATASET`, `DATA_ROOT`, `SPLIT` and `TRACKERS_FOLDER` as the tracking run. For example, after training on DanceTrack, keep the dataset and model paths above and run the following commands in the same shell.

```bash
export SPLIT=val TRACKERS_FOLDER=results/dancetrack_val
bash scripts/test_dance.sh --output_dir "$TRACKERS_FOLDER"
bash scripts/eval_hota.sh
```

Use a fresh results directory for each run. [Validation instructions](docs/DATA_AND_TRAINING.md#optional-validation) cover the official validation sets and temporal half-splits.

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
