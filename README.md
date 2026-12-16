<h1 align="center">GateMOT</h1>
<p align="center"><strong>Q-Gated Attention for Dense Multi-Object Tracking</strong></p>

<p align="center">
  Mingjin Lv<sup>1</sup>, Zelin Liu<sup>1</sup>, Feifei Shao<sup>2</sup>, Yi-Ping Phoebe Chen<sup>3</sup>, Junqing Yu<sup>1</sup>, Wei Yang<sup>1</sup>, Zikai Song<sup>1,✉</sup><br>
  <sup>1</sup>Huazhong University of Science and Technology &nbsp; <sup>2</sup>Zhejiang University &nbsp; <sup>3</sup>La Trobe University
</p>

<p align="center">
  <a href="#results">Results</a> ·
  <a href="#how-it-works">How it works</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="#training-and-evaluation">Training and evaluation</a> ·
  <a href="LICENSE">MIT License</a>
</p>

> 🐝 **If only bees wore jersey numbers.**

GateMOT tracks objects online in crowded, high-resolution video. In a hive, the detector asks *“Where are the bees?”* The motion head asks *“Where were they a frame ago?”* And the re-identification head gets the tricky one. *“Which bee is which?”*

All three work on the same dense feature map. At stride 4, a 608 × 1088 frame gives us **41,344 locations**. Full self-attention would score **1.71 billion query–key pairs** per attention map. **Q-Gated Attention** lets each head choose what to keep at each location, then share those cues with its neighbors. With channel width fixed, the cost grows linearly with the number of locations.

<p align="center">
  <img src="assets/attention-comparison.png" width="760" alt="Q-Attention gates keys locally and fuses them with center values. Self-attention scores every query–key pair.">
</p>

On **MOT17-val**, swapping self-attention for Q-Gated Attention gives **2.89× the throughput** and **+1.4 HOTA points** with the same DLA-34 encoder.

## Results

### Five test sets, from hives to dance floors

Our latest manuscript reports the following test results. We trained one model per dataset using only its training split. On MOT17 and MOT20, GateMOT uses its own detections (the private detection protocol).

| Dataset | Encoder | HOTA ↑ | MOTA ↑ | IDF1 ↑ | AssA ↑ | DetA ↑ | IDs ↓ |
|:---|:---|---:|---:|---:|---:|---:|---:|
| 🐝 BEE24 | DLA-34 | **48.4** | 67.8 | 64.5 | 44.7 | — | 1,058 |
| 🚶 MOT17 | DLA-34 | **66.8** | 80.8 | 82.7 | 68.4 | 65.6 | — |
| 👥 MOT20 | DLA-34 | **66.7** | 77.8 | 82.7 | 69.3 | 64.4 | — |
| 🏀 SportsMOT | DLA-60 | **87.0** | 98.1 | 94.4 | 84.0 | 90.2 | — |
| 💃 DanceTrack | DLA-34 | **69.7** | 91.8 | 74.4 | 59.1 | 82.2 | — |

The `IDs` column counts identity switches. A dash marks a metric we did not report for that dataset.

### What changes when we swap the head?

For this **MOT17 validation** experiment, we trained on the first half of each training sequence and scored the second half. All runs used DLA-34, one block per prediction head and 608 × 1088 inputs. FPS covers the entire network, including the encoder. We measured it on a server with two NVIDIA V100 GPUs.

| Prediction head | MOT17-val HOTA ↑ | FPS ↑ |
|:---|---:|---:|
| Convolution | 60.2 | **14.8** |
| Self-attention | 63.0 | 4.6 |
| Deformable attention | 63.8 | 11.8 |
| Linear attention | 63.5 | 12.5 |
| **Q-Gated Attention** | **64.4** | 13.3 |

Compared with convolution, Q-Gated Attention gains **4.2 HOTA points** at a cost of **1.5 FPS**.

## How it works

**Gate once, reuse locally.** Each head learns its own query, key and value projections. A sigmoid gate scales each key once per location and channel. Overlapping 3 × 3 windows reuse those gated keys during max pooling.

**Keep the center feature.** Two nearby windows can pick the same maximum. Each center still has its own ungated value, so the head can tell the locations apart even when they share a local cue.

<p align="center">
  <img src="assets/q-attention.png" width="740" alt="The query passes through a sigmoid and gates the key before max pooling. The value bypasses both operations and joins the pooled key before convolution and batch normalization.">
</p>

<details>
<summary><strong>🔬 Follow one feature map through the code</strong></summary>

The [QAttention block](src/lib/model/networks/base_model.py#L15-L54) uses four 1 × 1 convolutions. Here’s the forward pass with the gate and fusion steps together.

```python
def forward(self, x):
    value = self.conv1(x)
    key = self.conv2(x)
    query = self.conv3(x)
    pooled = self.pool(key * self.prob(query))
    fused = torch.cat([value, pooled], dim=1)
    return self.bn4(self.conv4(fused))
```

</details>

<details>
<summary><strong>🎬 Follow a track from one frame to the next</strong></summary>

<p align="center">
  <img src="assets/gatemot.png" width="900" alt="GateMOT encodes two frames and the previous center heatmap. Parallel prediction heads supply detections, motion and appearance to the online tracker.">
</p>

The [tracker](src/lib/tracker_zoo/dctrack.py#L111) projects each detection back one frame and matches it to active tracks by overlap. For remaining detections, it uses appearance similarity and a geometric check to recover lost tracks. Updated centers form the heatmap for the next frame.

</details>

## Quick start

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

### Try Q-Gated Attention on the CPU

From the repository root, try a random feature map. The block changes the channel count and keeps the spatial grid intact. No dataset required.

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

## Training and evaluation

Set up the [dataset folders](docs/DATA_AND_TRAINING.md#directory-layout) and [DLA backbone](pretrain/README.md) first. For MOT17, point `DATA_ROOT` to the directory containing `train/` and `test/`.

```bash
export DATASET=mot17
export DATA_ROOT=/path/to/MOT17
bash scripts/prepare_data.sh "$DATASET"
NUM_GPUS=2 bash scripts/train.sh "$DATASET"
```

The same scripts accept `bee24`, `mot17`, `mot20`, `sportsmot` and `dancetrack`. For the convolutional baseline, set `USE_QATTN=0` for both training and tracking.

<details>
<summary><strong>Why does MOT17 use only the FRCNN folders?</strong></summary>

MOT17 ships three copies of each video, one per detector. GateMOT predicts its own detections, so the converter reads the images and annotations once and skips the duplicate sequences.

</details>

[Training and tracking](docs/DATA_AND_TRAINING.md#main-experiments) · [Validation splits](docs/DATA_AND_TRAINING.md#optional-validation) · [Evaluation](docs/DATA_AND_TRAINING.md#evaluation) · [Implementation notes](docs/IMPLEMENTATION.md)

## Acknowledgements

We thank the authors of [CenterTrack](https://github.com/xingyizhou/CenterTrack), [DLA](https://github.com/ucbdrive/dla), [FairMOT](https://github.com/ifzhang/FairMOT), [ByteTrack](https://github.com/FoundationVision/ByteTrack) and [TrackEval](https://github.com/JonathonLuiten/TrackEval) for sharing their work.

GateMOT is released under the [MIT License](LICENSE). See [NOTICE](NOTICE) for third-party credits. Each dataset has its own terms of use.
